# Step 1: Environment Setup & GPU Hardware Baseline

> **Date:** 2026-11-29  
> **Code added:** `pyproject.toml`, `.python-version`, `.gitignore`, `minillm/` package layout, `scripts/check_gpu.py`, `tests/test_environment.py`

---

## 1. What We Built

Before writing a tokenizer or Transformer, we established a minimal, reproducible Python/PyTorch foundation and empirically measured our GPU's actual performance ceilings:

1. **Minimal Dependency Footprint (`pyproject.toml` + `uv`):**
   - Pinned Python `3.13` (`.python-version`) to pair modern Python syntax with mature PyTorch + Triton CUDA wheel support.
   - Kept runtime dependencies strictly to four foundational packages:
     - `torch` (`2.15.0+cu132`, bundling CUDA `13.2`, cuDNN `9.26`, and Triton `3.9.0`)
     - `numpy` (`2.5.5`) — for memory-mapped binary token shards in Step 3
     - `regex` (`2026.11.25`) — for Unicode-category pre-tokenization (`\p{L}`, `\p{N}`) in Step 2
     - `tqdm` (`4.70.1`) — progress reporting
   - Added `pytest` and `ruff` in the `dev` dependency group so every upcoming component is unit-tested and cleanly linted.
2. **Modular Package Layout (`minillm/`):**
   - Separated the pipeline cleanly into `tokenizer/`, `data/`, `model/`, `train/`, and `inference/`, keeping configs (`configs/`), CLI entrypoints (`scripts/`), tests (`tests/`), and step documentation (`docs/steps/`) decoupled.
3. **Automated Sanity Tests (`tests/test_environment.py`):**
   - Verified CUDA & native `bfloat16` availability, `bf16` forward/backward autograd stability, causal GQA `F.scaled_dot_product_attention` numerical parity against a float32 reference implementation, and `torch.compile` GPU parity. All **5/5 tests pass**.
4. **Hardware Micro-Benchmark Suite (`scripts/check_gpu.py`):**
   - Measured real GEMM compute throughput across precisions (`fp32`, `tf32`, `fp16`, `bf16`), effective GDDR7 memory bandwidth, SDPA backend dispatch speed, and `torch.compile` fusion speedup.

---

## 2. Architectural Overview: Where Our Code Meets the Hardware

A key goal of MiniLLM is knowing exactly *where our code stops* and *what PyTorch and the GPU do underneath*. When we write a Transformer layer in Python, execution flows through four distinct layers:

```mermaid
flowchart TD
    A["Our Python Code (minillm/)<br/>Tokenizer, DataLoader, RMSNorm, RoPE, GQA, SwiGLU, Loops"] --> B["PyTorch Frontend & Autograd<br/>Tensor shapes, dynamic graph, backward differentiation"]
    B --> C1["torch.compile (Dynamo + Inductor)<br/>Traces graph and fuses elementwise/norm ops"]
    B --> C2["Eager Kernel Dispatch<br/>Direct calls to optimized vendor kernels"]
    C1 --> D1["Triton 3.9 Compiler<br/>Generates fused custom CUDA PTX for norms/SwiGLU/RoPE"]
    C2 --> D2["cuBLAS / FlashAttention / cuDNN<br/>Hand-tuned GEMM & IO-aware attention kernels"]
    D1 --> E["NVIDIA RTX 5060 Ti (Blackwell sm_120)<br/>36 SMs • Tensor Cores (49 TFLOPS BF16) • 16 GiB GDDR7 (376.5 GB/s)"]
    D2 --> E
```

### Why This Boundary Matters
- **Matrix multiplications (`nn.Linear`) and Attention (`F.scaled_dot_product_attention`)** account for >90% of FLOPs in an LLM. Hand-tuning those in raw CUDA/PTX takes specialist engineering, so delegating them to PyTorch's `cuBLAS` and `FlashAttention` kernels gives us near-hardware-limit efficiency while still writing all the architectural logic ourselves.
- **Everything else** (RMSNorm, RoPE rotations, SwiGLU gating, residual additions) is lightweight mathematically, *but* expensive in eager PyTorch because each operation launches a separate CUDA kernel and reads/writes tensors back to GPU VRAM. `torch.compile` bridges that gap automatically by generating fused Triton kernels.

---

## 3. Measured Hardware Baseline (RTX 5060 Ti 16GB)

### System Profile
| Property | Measured Value |
| --- | --- |
| **CPU / RAM** | AMD Ryzen 5 5600X (6c / 12t), 62 GiB DDR4 |
| **GPU** | NVIDIA GeForce RTX 5060 Ti (Blackwell, `sm_120`, 36 SMs) |
| **Usable VRAM** | 15.50 GiB (16,311 MiB physical) |
| **Driver / Stack** | Driver `620.73.04`, PyTorch `2.15.0+cu132`, CUDA `13.2`, cuDNN `9.26`, Triton `3.9.0` |
| **Native `sm_120` kernels** | `True` (`sm_75`, `sm_80`, `sm_86`, `sm_90`, `sm_100`, `sm_120`) |

### Benchmark 1: Matrix Multiply Compute Throughput (`4096 × 4096`)
| Precision Mode | Median Time | Throughput | Speedup vs Strict FP32 |
| --- | ---: | ---: | ---: |
| `fp32` (strict IEEE) | 8.665 ms | 15.86 TFLOPS | 1.00× |
| `tf32` (`fp32` on Tensor Cores) | 5.658 ms | 24.29 TFLOPS | 1.53× |
| `fp16` | 2.838 ms | 48.43 TFLOPS | 3.05× |
| **`bf16` (our training format)** | **2.803 ms** | **49.04 TFLOPS** | **3.09×** |

### Benchmark 2: GPU Memory Bandwidth (256 MiB Device Copy → 512 MiB Moved)
- **Measured effective bandwidth:** **376.5 GB/s** (1.426 ms) — ~84% of the RTX 5060 Ti's 448 GB/s theoretical GDDR7 peak, which is typical for real-world streaming kernels.

### Benchmark 3: Causal GQA Attention (`B=16, Q=8, KV=2, T=512, D=64, bf16`)
| SDPA Backend | Status | Median Time | Speedup vs Math |
| --- | --- | ---: | ---: |
| **`FLASH_ATTENTION`** | OK | **0.144 ms** | **30.5×** |
| `CUDNN_ATTENTION` | OK | 0.194 ms | 22.6× |
| `EFFICIENT_ATTN` | OK | 0.261 ms | 16.8× |
| `MATH` (naive fallback) | OK | 4.391 ms | 1.0× |
| **`AUTO` (PyTorch default)** | OK | **0.145 ms** | **30.3×** |

PyTorch's default dispatcher automatically selects FlashAttention even with `enable_gqa=True` (8 query heads sharing 2 KV heads), meaning we will not need to duplicate K/V tensors in VRAM in Step 4.

### Benchmark 4: `torch.compile` Kernel Fusion (RMSNorm + SwiGLU, `B=32, T=512, D=512, bf16`)
| Mode | Median Time | Notes |
| --- | ---: | --- |
| Eager | 3.112 ms | Multiple kernel launches + VRAM round-trips for norm & activation |
| **Compiled (`torch.compile`)** | **2.096 ms** | **1.48× speedup**, 1.92 s one-time compile, max abs diff `0.03125` (~1 ULP in `bf16`) |

---

## 4. Core Concepts & First-Principles Predictions

### 4.1 Precision Formats: Why `bfloat16` Wins for LLM Training
| Format | Bits | Exponent | Mantissa | Dynamic Range | Role in Modern LLMs |
| --- | :---: | :---: | :---: | --- | --- |
| `fp32` | 32 | 8 | 23 | $\pm 3.4 \times 10^{38}$ | Master weights, optimizer states, RMSNorm reductions |
| `tf32` | 19 (stored as 32) | 8 | 10 | Same as `fp32` | Accelerated `fp32` matmuls on Tensor Cores |
| `fp16` | 16 | 5 | 10 | $\pm 65{,}504$ | Prone to overflow/underflow; requires `GradScaler` |
| **`bf16`** | **16** | **8** | **7** | **Same as `fp32`** | **Modern training standard: 3× speed, half VRAM, no `GradScaler`** |

Notice our `torch.compile` parity check showed a max absolute difference of `0.03125` ($= 2^{-5}$). Because `bf16` has only 7 mantissa bits ($1/128$ relative step), for an output value around $4.0$, a single unit in the last place (1 ULP) is literally $4 / 128 = 0.03125$. Reordered fused arithmetic naturally differs by 1 ULP—not a bug, just finite-precision physics.

### 4.2 Why FlashAttention Was 30.5× Faster
Naive attention (`MATH`) computes $S = QK^\top / \sqrt{d}$ as an explicit $(B, H, T, T)$ tensor, writes it to VRAM, reads it back for `softmax`, writes `softmax` back to VRAM, and reads it again to multiply by $V$. Memory traffic scales as $O(T^2)$. **FlashAttention** tiles $Q, K, V$ into fast on-chip SRAM, computes online softmax block-by-block without ever writing the $T \times T$ matrix to GDDR7, and only writes the final output—turning an IO-starved operation into a fast Tensor Core kernel.

### 4.3 The Roofline Model & Predicting Steps 5 and 6 Today
From our measurements, the RTX 5060 Ti's **arithmetic intensity ridge point** is:

$$\text{Ridge Point} = \frac{49.04 \times 10^{12}\ \text{FLOP/s}}{376.5 \times 10^{9}\ \text{bytes/s}} \approx \mathbf{130\ \text{FLOPs/byte}}$$

This single number explains the fundamental split between LLM **training** and **inference**:
- **Pre-training & Prompt Prefill (Compute-Bound):** Processing thousands of tokens in parallel gives matrix multiplies an arithmetic intensity well above 130 FLOPs/byte, so Tensor Core TFLOPS govern speed.
  - *Step 5 prediction:* Standard dense Transformer training takes roughly $6ND$ FLOPs ($N \approx 50\text{M}$ params, $D \approx 500\text{M}$ tokens for 1 epoch of TinyStories) $\approx 1.5 \times 10^{17}$ FLOPs. At ~50–60% utilization of our measured 49 TFLOPS (~25–30 effective TFLOPS), 1 full epoch will take **~1.4–1.7 hours**—fast enough to iterate comfortably on a home GPU!
- **Batch-1 Autoregressive Decoding (Memory-Bandwidth-Bound):** Generating 1 token at a time multiplies a weight matrix by a single vector (`2 FLOPs` per `2-byte bf16` weight = **1 FLOP/byte** $\ll 130$). Tensor Cores sit >99% idle waiting for weights to stream from GDDR7!
  - *Step 6 prediction:* A 50M-param `bf16` model occupies ~100 MB of weights. At `376.5 GB/s`, the hardware ceiling for batch-1 decoding is roughly $376.5 / 0.10 \approx \mathbf{3{,}765\ \text{tokens/sec}}$ (in practice, Python dispatch and small-kernel overhead will make actual speed lower—say several hundred to 1,000+ tok/s—which is why CUDA graphs, `torch.compile`, and KV caching matter so much).

---

## 5. Design Choices & Alternative Solutions

| Area | Our Choice | Common Alternatives & When to Use Them |
| --- | --- | --- |
| **Deep Learning Framework** | **PyTorch (`2.15`)** | **JAX** (functional, XLA whole-program compilation, dominant on Google TPUs and great for pure research); **MLX** (built specifically for Apple Silicon unified memory); **Tinygrad** (tiny, minimalist compiler great for studying IR/kernel codegen); **Pure C/CUDA (`llm.c`)** (maximum low-level systems control, much higher code verbosity). PyTorch is the clear industry standard for NVIDIA GPUs and gives the best balance of readability and performance. |
| **Attention Kernels** | **PyTorch `F.scaled_dot_product_attention`** | **Standalone `flash-attn` (Dao-AILab)** (often first with bleeding-edge Hopper/Blackwell features like FA3/FA4, but painful to compile from source); **PyTorch `FlexAttention`** (customizable score masks via Triton, useful for packed document-boundary masks or sliding windows); **Hand-written Triton FlashAttention** (great future exercise to understand online softmax tiling). Built-in SDPA gives us zero-compile FlashAttention + native GQA out of the box. |
| **Environment & Packaging** | **`uv` + `pyproject.toml`** | **`conda`/`mamba`** (useful when non-Python system C/CUDA libraries are needed, heavier/slower); **Docker / NGC containers** (best for multi-node cluster reproducibility, overkill for a single local workstation); **plain `pip` + `venv`** (slower resolution, no lockfile by default). `uv` gives deterministic locking (`uv.lock`) and clean Python version pinning in seconds. |
| **Compiler / Fusion** | **`torch.compile` (Inductor + Triton)** | **Eager PyTorch** (easier step-by-step debugging, ~30–50% slower); **Custom Triton/CUDA kernels** (used in libraries like Liger-Kernel or Unsloth for fused cross-entropy/RMSNorm to save VRAM as well as speed); **TensorRT-LLM / vLLM / llama.cpp** (specialized C++/CUDA inference runtimes used in production serving—we skip them so we learn inference by building our own engine). |

---

## 6. Gotchas & Lessons Learned

1. **System Python 3.14 vs. Pinned Python 3.13:** The host system shipped with `Python 3.14.10`, while `uv` already had `3.13.13` locally. Pinning `3.13` via `.python-version` ensured instant prebuilt wheels for PyTorch `2.15`, CUDA `13.2`, and Triton `3.9` with zero source builds.
2. **Native Blackwell (`sm_120`) Support Matters:** Older PyTorch CUDA 12.4/12.6 builds lacked `sm_120` binaries and either failed or suffered slow JIT PTX compilation on RTX 50-series cards. Verifying `sm_120 in torch.cuda.get_arch_list()` explicitly in `check_gpu.py` confirmed we have first-class native kernels.
3. **Why Measured BF16 TFLOPS (~49) Is Lower Than Paper Peak:** Consumer RTX cards report marketing TFLOPS often using sparsity (2:4 structured sparsity = 2×) or `fp16` accumulation, whereas real dense LLM training uses `bf16` inputs with `fp32` accumulation under a 180W power cap. Measuring our own empirical ceiling (~49 TFLOPS) gives us an honest denominator for Model FLOPs Utilization (MFU) in Step 5.
4. **Triton Cache Directory & Fusion Warning:** Triton writes compiled kernel caches under `$HOME/.triton` by default (can be redirected via `TRITON_HOME` / `TRITON_CACHE_DIR` in restricted environments). Triton 3.9 also warns that `TRITON_DEFAULT_FP_FUSION` will change default in 3.10; setting it explicitly is worth keeping in mind if we ever want bit-reproducible compiled runs.
