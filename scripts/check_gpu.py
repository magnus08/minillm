"""GPU sanity check and hardware baseline micro-benchmarks for MiniLLM (Step 1).

Measures the three hardware ceilings that govern LLM training and inference:
1. Matrix-multiply compute throughput (TFLOPS) across fp32, tf32, fp16, and bf16
2. GPU HBM/GDDR memory bandwidth (GB/s) — sets the ceiling for decode tok/s
3. FlashAttention / SDPA backend availability and torch.compile kernel-fusion speedup
"""

from __future__ import annotations

import platform
import time
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def time_cuda(fn: Callable[[], object], *, warmup: int = 10, iters: int = 50) -> float:
    """Return median GPU execution time in milliseconds using CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))

    times_ms.sort()
    return times_ms[len(times_ms) // 2]


def print_system_info() -> None:
    print("=" * 72)
    print("MiniLLM Step 1 — System & GPU Baseline")
    print("=" * 72)
    print(f"Python:            {platform.python_version()}")
    print(f"PyTorch:           {torch.__version__}")
    print(f"CUDA (PyTorch):    {torch.version.cuda}")
    print(f"cuDNN:             {torch.backends.cudnn.version()}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Verify driver and PyTorch CUDA installation.")

    props = torch.cuda.get_device_properties(0)
    arch_list = torch.cuda.get_arch_list()
    sm_tag = f"sm_{props.major}{props.minor}"
    print(f"GPU:               {props.name}")
    print(f"Compute Cap:       {props.major}.{props.minor} ({sm_tag})")
    print(f"SM Count:          {props.multi_processor_count}")
    print(f"VRAM:              {props.total_memory / (1024**3):.2f} GiB")
    print(f"BF16 Supported:    {torch.cuda.is_bf16_supported()}")
    print(f"Native {sm_tag} build: {sm_tag in arch_list} (compiled archs: {', '.join(arch_list)})")
    print()


def bench_matmul(n: int = 4096) -> dict[str, float]:
    """Benchmark NxN matrix multiplication across precision modes."""
    print(f"--- 1. GEMM Throughput ({n}x{n} @ {n}x{n}) ---")
    flops = 2.0 * (n**3)
    results: dict[str, float] = {}

    modes: list[tuple[str, torch.dtype, str]] = [
        ("fp32 (strict)", torch.float32, "highest"),
        ("tf32 (matmul)", torch.float32, "high"),
        ("fp16", torch.float16, "high"),
        ("bf16", torch.bfloat16, "high"),
    ]

    for label, dtype, precision in modes:
        torch.set_float32_matmul_precision(precision)
        a = torch.randn((n, n), device="cuda", dtype=dtype)
        b = torch.randn((n, n), device="cuda", dtype=dtype)
        ms = time_cuda(lambda a=a, b=b: torch.mm(a, b), warmup=10, iters=50)
        tflops = flops / (ms * 1e-3) / 1e12
        results[label] = tflops
        print(f"  {label:<16} {ms:7.3f} ms  |  {tflops:6.2f} TFLOPS")

    # Restore recommended default for modern training
    torch.set_float32_matmul_precision("high")
    print()
    return results


def bench_memory_bandwidth(size_mb: int = 256) -> float:
    """Benchmark effective device-to-device memory bandwidth via tensor copy."""
    print(f"--- 2. Memory Bandwidth ({size_mb} MiB copy -> {2 * size_mb} MiB moved) ---")
    num_elements = (size_mb * 1024 * 1024) // 2  # bfloat16 = 2 bytes/element
    src = torch.empty(num_elements, device="cuda", dtype=torch.bfloat16)
    dst = torch.empty_like(src)

    ms = time_cuda(lambda: dst.copy_(src), warmup=10, iters=50)
    bytes_moved = 2.0 * src.numel() * src.element_size()
    gb_per_s = bytes_moved / (ms * 1e-3) / 1e9
    print(f"  Device copy:     {ms:7.3f} ms  |  {gb_per_s:6.1f} GB/s")
    print()
    return gb_per_s


def bench_sdpa() -> None:
    """Verify causal SDPA backends (Flash / cuDNN / Efficient / Math) with GQA."""
    bsz, n_q_heads, n_kv_heads, seq_len, head_dim = 16, 8, 2, 512, 64
    print(
        f"--- 3. Scaled Dot-Product Attention (B={bsz}, Q={n_q_heads}, KV={n_kv_heads}, "
        f"T={seq_len}, D={head_dim}, bf16, causal) ---"
    )
    q = torch.randn((bsz, n_q_heads, seq_len, head_dim), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((bsz, n_kv_heads, seq_len, head_dim), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((bsz, n_kv_heads, seq_len, head_dim), device="cuda", dtype=torch.bfloat16)

    backends = [
        ("FLASH_ATTENTION", SDPBackend.FLASH_ATTENTION),
        ("CUDNN_ATTENTION", SDPBackend.CUDNN_ATTENTION),
        ("EFFICIENT_ATTN", SDPBackend.EFFICIENT_ATTENTION),
        ("MATH (fallback)", SDPBackend.MATH),
    ]

    for name, backend in backends:
        try:
            with sdpa_kernel(backend):
                ms = time_cuda(
                    lambda: F.scaled_dot_product_attention(
                        q, k, v, is_causal=True, enable_gqa=True
                    ),
                    warmup=10,
                    iters=50,
                )
            print(f"  {name:<18} OK      |  {ms:7.3f} ms")
        except RuntimeError as exc:
            first_line = str(exc).splitlines()[0]
            print(f"  {name:<18} UNAVAIL |  {first_line}")

    # Also measure PyTorch's default auto-dispatch
    ms_auto = time_cuda(
        lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True),
        warmup=10,
        iters=50,
    )
    print(f"  {'AUTO (default)':<18} OK      |  {ms_auto:7.3f} ms")
    print()


class _MiniSwiGLUBlock(nn.Module):
    """Representative RMSNorm + SwiGLU block to test torch.compile kernel fusion."""

    def __init__(self, dim: int = 512, hidden_dim: int = 1536) -> None:
        super().__init__()
        self.norm_weight = nn.Parameter(torch.ones(dim))
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # RMSNorm in float32 for numerical stability, then cast back
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        h = (x.float() * rms).to(x.dtype) * self.norm_weight
        return x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))


def bench_torch_compile() -> None:
    """Compare eager vs torch.compile on a modern RMSNorm + SwiGLU block."""
    bsz, seq_len, dim = 32, 512, 512
    print(
        f"--- 4. torch.compile Fusion Check (RMSNorm + SwiGLU, "
        f"B={bsz}, T={seq_len}, D={dim}, bf16) ---"
    )

    block = _MiniSwiGLUBlock(dim=dim, hidden_dim=1536).to(device="cuda", dtype=torch.bfloat16)
    x = torch.randn((bsz, seq_len, dim), device="cuda", dtype=torch.bfloat16)

    with torch.no_grad():
        eager_ms = time_cuda(lambda: block(x), warmup=10, iters=50)

        compiled = torch.compile(block)
        t0 = time.perf_counter()
        out_compiled = compiled(x)
        torch.cuda.synchronize()
        compile_s = time.perf_counter() - t0

        out_eager = block(x)
        max_diff = (out_eager - out_compiled).abs().max().item()
        compiled_ms = time_cuda(lambda: compiled(x), warmup=10, iters=50)

    speedup = eager_ms / compiled_ms
    print(f"  Eager:           {eager_ms:7.3f} ms")
    print(
        f"  Compiled:        {compiled_ms:7.3f} ms  "
        f"({speedup:.2f}x speedup, compile time {compile_s:.2f}s)"
    )
    print(f"  Max abs diff:    {max_diff:.6f}")
    print()


def main() -> None:
    print_system_info()
    gemm_tflops = bench_matmul(n=4096)
    bw_gb_s = bench_memory_bandwidth(size_mb=256)
    bench_sdpa()
    bench_torch_compile()

    bf16_tflops = gemm_tflops["bf16"]
    ridge_point = (bf16_tflops * 1e12) / (bw_gb_s * 1e9)
    print("--- Summary Roofline Intuition ---")
    print(f"  Peak measured BF16 compute: {bf16_tflops:.2f} TFLOPS")
    print(f"  Effective memory bandwidth: {bw_gb_s:.1f} GB/s")
    print(
        f"  Compute/Bandwidth ridge:    ~{ridge_point:.0f} FLOPs/byte "
        "(ops below this are memory-bound, e.g. batch-1 decoding)"
    )


if __name__ == "__main__":
    main()
