"""Environment and hardware sanity tests for MiniLLM (Step 1)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

import minillm


def test_package_imports() -> None:
    assert isinstance(minillm.__version__, str)


def test_cuda_and_bf16_available() -> None:
    assert torch.cuda.is_available(), "Expected an NVIDIA CUDA GPU"
    assert torch.cuda.is_bf16_supported(), "Expected native bfloat16 support"
    props = torch.cuda.get_device_properties(0)
    assert props.total_memory >= 12 * 1024**3, "Expected >= 12 GiB VRAM"


def test_bf16_matmul_forward_and_backward() -> None:
    torch.manual_seed(0)
    a = torch.randn((128, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn((256, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)

    c = a @ b
    loss = c.float().pow(2).mean()
    loss.backward()

    assert torch.isfinite(c).all()
    assert a.grad is not None and torch.isfinite(a.grad).all()
    assert b.grad is not None and torch.isfinite(b.grad).all()


def test_causal_gqa_sdpa_matches_reference() -> None:
    """Ensure PyTorch causal SDPA with enable_gqa=True matches naive math attention."""
    torch.manual_seed(42)
    bsz, n_q, n_kv, seq_len, dim = 2, 8, 2, 64, 32

    q = torch.randn((bsz, n_q, seq_len, dim), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((bsz, n_kv, seq_len, dim), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((bsz, n_kv, seq_len, dim), device="cuda", dtype=torch.bfloat16)

    out_sdpa = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

    # Naive reference in float32
    repeat_factor = n_q // n_kv
    k_rep = k.float().repeat_interleave(repeat_factor, dim=1)
    v_rep = v.float().repeat_interleave(repeat_factor, dim=1)
    scores = (q.float() @ k_rep.transpose(-2, -1)) / math.sqrt(dim)
    mask = torch.triu(torch.ones((seq_len, seq_len), device="cuda", dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    out_ref = (weights @ v_rep).to(torch.bfloat16)

    assert torch.allclose(out_sdpa, out_ref, atol=2e-2, rtol=2e-2)


def test_torch_compile_gpu_parity() -> None:
    torch.manual_seed(7)

    def fn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        return F.silu((x.float() * rms).to(x.dtype) * w)

    x = torch.randn((4, 32, 128), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((128,), device="cuda", dtype=torch.bfloat16)

    compiled_fn = torch.compile(fn)
    out_eager = fn(x, w)
    out_compiled = compiled_fn(x, w)

    assert torch.allclose(out_compiled, out_eager, atol=1e-2, rtol=1e-2)
