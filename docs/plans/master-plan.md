# MiniLLM Master Plan

> **Goal:** Build a modern Large Language Model end-to-end from scratch—tokenizer, data pipeline, model architecture, pre-training, supervised fine-tuning (SFT), and KV-cached inference—to build deep practical intuition for how modern AI systems work.

---

## 1. Guiding Principles

1. **Modern by Default:** Follow contemporary LLM architecture and training practices (Byte-Level BPE, RMSNorm + QK-Norm, RoPE, GQA, SwiGLU, FlashAttention via PyTorch SDPA, `bfloat16`, `torch.compile`, KV-cached inference, and assistant-masked SFT) rather than legacy 2019 GPT-2 patterns.
2. **Build Everything Above PyTorch:** Rely on **PyTorch** for tensors, autograd, CUDA kernels (`F.scaled_dot_product_attention`, `torch.compile`), and low-level optimizers. Write everything else ourselves—no HuggingFace `transformers`, `Trainer`, or high-level inference wrappers.
3. **Test & Verify Every Stage:** Every component gets fast unit/parity tests (e.g., lossless BPE round-trips, gradient flow checks, overfit-one-batch tests, KV-cache vs. full-forward numerical parity) before spending GPU hours.
4. **Document Every Step for Learning:** At the completion of each step, write a dedicated markdown document in `docs/steps/` capturing:
   - **What we built:** Components, key interfaces, tensor shapes, and measured results/benchmarks.
   - **Architectural overview:** How the pieces fit together and interact with neighboring stages.
   - **Design choices & trade-offs:** Why we picked this approach over older or more complex ones.
   - **Alternative solutions:** How production labs and other open-source models solve the same problem differently (e.g., SentencePiece/Unigram vs. BPE, MLA vs. GQA, Muon vs. AdamW, PagedAttention vs. static KV cache).
   - **Gotchas & lessons learned:** Real bugs, numerical subtleties, or hardware bottlenecks encountered along the way.

---

## 2. Target Hardware & v1 Proof-of-Concept Scope

### Hardware
- **GPU:** NVIDIA GeForce RTX 5060 Ti 16GB (Blackwell / `sm_120`, driver `620.73`)
- **Environment Management:** `uv` (pinning a PyTorch + CUDA build with native Blackwell `sm_120` support)

### v1 Proof-of-Concept Spec ("TinyStories + Story-Chat SFT")
| Dimension | v1 Target | Notes |
| --- | --- | --- |
| **Parameters** | ~45M–50M | Fast iteration (~1–2 hrs full run), plenty of 16GB VRAM headroom |
| **Vocab Size** | 4,096–8,192 | Compact vocab prevents embeddings from dominating a 50M param budget; configurable for larger v2 runs |
| **Architecture** | 12 layers, `d_model=512`, GQA (8Q / 2KV), SwiGLU, RMSNorm (+ QK-Norm), RoPE | Exact structural blueprint of modern dense LLMs (Llama 3 / Qwen / Gemma family) |
| **Context Length** | 512 (expandable to 1,024) | Fits stories cleanly; RoPE allows easy extension |
| **Precision** | `bfloat16` mixed precision | Native on Blackwell; avoids `fp16` loss-scaling complexity |
| **Pre-training Data** | **TinyStories** (~2.1M stories, ~450M–500M tokens) | Rapid feedback loop with genuinely coherent English output |
| **SFT Data** | **Story-instruction chat** (e.g., TinyStories-Instruct / formatted prompt→story conversations) | Exercises 100% of real modern SFT (chat template, role tokens, assistant-only loss masking) within the base model's knowledge domain |

> **Dataset-Agnostic Design:** Nothing in the tokenizer, data pipeline, model, or training code will be hard-coded to TinyStories. Scaling up to **FineWeb-Edu** + general chat SFT (e.g., SmolTalk) for a future **v2** should require only config and dataset changes.

---

## 3. Planned Repository Layout

```text
minillm/
├── pyproject.toml           # uv-managed minimal dependencies (torch, numpy, regex, etc.)
├── docs/
│   ├── plans/               # High-level plans and design specs
│   │   └── master-plan.md
│   └── steps/               # Deep-dive engineering docs written after each step
│       ├── 01-environment-and-baseline.md
│       ├── 02-tokenizer.md
│       ├── 03-data-pipeline.md
│       ├── 04-model-architecture.md
│       ├── 05-pretraining.md
│       ├── 06-inference-engine.md
│       └── 07-sft-and-evaluation.md
├── minillm/
│   ├── tokenizer/           # Custom Byte-Level BPE trainer & encoder/decoder
│   ├── data/                # Dataset download, binary shard packer (.bin), packed DataLoader
│   ├── model/               # RMSNorm, RoPE, GQA, SwiGLU, Transformer blocks, KV cache
│   ├── train/               # Pre-training loop, SFT loop, LR schedules, checkpointing
│   └── inference/           # Prefill/decode engine, sampling strategies, streaming CLI
├── configs/                 # Configs (tiny debug, v1 50M TinyStories, future v2 runs)
├── scripts/                 # CLI entrypoints for each pipeline stage
└── tests/                   # Unit, numerical parity, and sanity tests
```

---

## 4. Step-by-Step Roadmap

### Step 1: Project Setup & GPU Baseline
- **Goal:** Establish a clean reproducible Python/PyTorch environment verified on the RTX 5060 Ti 16GB.
- **What we'll build:**
  - `pyproject.toml` via `uv` with minimal dependencies (`torch`, `numpy`, `regex`, `pytest`, etc.).
  - Package scaffolding (`minillm/`, `configs/`, `scripts/`, `tests/`).
  - Hardware sanity & micro-benchmark script verifying CUDA `sm_120`, `bfloat16` matmul TFLOPS, FlashAttention via `F.scaled_dot_product_attention`, and `torch.compile`.
- **Done when:** Benchmarks run cleanly on GPU and `pytest` passes.
- **Step doc:** `docs/steps/01-environment-and-baseline.md` (covering precision formats `fp32`/`fp16`/`bf16`, `torch.compile` vs eager, and consumer GPU memory/compute bottlenecks).

### Step 2: Custom Byte-Level BPE Tokenizer
- **Goal:** Train and serialize our own modern subword tokenizer from scratch.
- **What we'll build:**
  - Regex pre-tokenizer (GPT-4 / Llama-3 style splitting of contractions, numbers, punctuation, whitespace).
  - Byte-level BPE merge trainer producing a custom vocabulary (4k–8k tokens for v1).
  - Encoder/decoder with byte fallback (zero `<unk>` tokens) and explicit special/control tokens (`<|bos|>`, `<|eos|>`, `<|im_start|>`, `<|im_end|>`).
  - Clean serialization format (JSON/binary) + compression-ratio stats.
- **Done when:** Lossless round-trip tests pass on English, Unicode/emojis, code, and special tokens, and tokenizer trains cleanly on a TinyStories sample.
- **Step doc:** `docs/steps/02-tokenizer.md` (covering BPE mechanics, pre-tokenization importance, vocabulary size trade-offs, and alternatives like WordPiece, Unigram/SentencePiece, byte-level/token-free models, and Rust/C++ speedups).

### Step 3: Dataset & Binary Data Pipeline
- **Goal:** Turn raw text corpora into high-throughput, GPU-ready token streams with minimal overhead.
- **What we'll build:**
  - Script to download TinyStories (train + validation splits).
  - Parallel offline tokenization writing flat binary shards (`.bin`, `uint16`) readable via `numpy.memmap`.
  - Custom packed dataset & dataloader (packing documents separated by `<|eos|>` to avoid padding waste, with deterministic shuffling/resumability).
- **Done when:** Shards are generated, verified via spot-decoding random slices, and dataloader feeds batches far faster than GPU step time.
- **Step doc:** `docs/steps/03-data-pipeline.md` (covering sequence packing, document-boundary attention masking vs EOS separation, memmap sharding, and alternatives like streaming datasets, WebDataset, and MosaicML StreamingDataset).

### Step 4: Modern Transformer Architecture
- **Goal:** Implement a clean, readable, modern decoder-only Transformer from scratch in PyTorch.
- **What we'll build:**
  - **RMSNorm** (and optional **QK-Norm** for attention logit stability).
  - **RoPE** (Rotary Positional Embeddings with precomputed cos/sin caches).
  - **GQA** (Grouped-Query Attention) backed by `F.scaled_dot_product_attention` (FlashAttention kernel dispatch).
  - **SwiGLU** feed-forward network.
  - Full `Transformer` module with careful weight initialization, parameter count breakdown, optional tied embeddings, and hooks for KV caching.
- **Done when:** Forward/backward pass tests, causal masking invariance tests, parameter-count checks, and an "overfit 1 batch to near-zero loss" test all pass on GPU.
- **Step doc:** `docs/steps/04-model-architecture.md` (covering every block's math and tensor shapes, why modern models moved away from GPT-2's LayerNorm/GELU/learned-pos/MHA, and alternatives like Multi-Head Latent Attention [MLA], MoE, Sliding Window Attention, and state-space hybrids like Mamba).

### Step 5: Pre-Training Engine & First Full Training Run
- **Goal:** Write a production-style training loop and train the MiniLLM v1 base model on TinyStories.
- **What we'll build:**
  - Custom training loop with `bfloat16` autocast, `torch.compile`, gradient accumulation, and gradient norm clipping.
  - `AdamW` with proper parameter grouping (no weight decay on 1D norms/biases) + modern LR schedule (Warmup + Cosine or Warmup-Stable-Decay).
  - Resumable checkpointing (model, optimizer, step, RNG state, data position).
  - Logging & telemetry: train/val loss, perplexity, bits-per-byte, tokens/sec, estimated MFU, and periodic sample generations.
  - Full v1 training run on TinyStories.
- **Done when:** Loss converges smoothly, validation perplexity drops substantially, and unconditional/prompted base generations read as coherent short stories.
- **Step doc:** `docs/steps/05-pretraining.md` (covering scaling laws / Chinchilla intuition, batch size & LR schedules, mixed-precision stability, actual training curves/metrics from our run, and alternatives like Muon/Lion/Shampoo optimizers, WSD vs Cosine, activation checkpointing, and distributed FSDP/DDP).

### Step 6: Inference Engine
- **Goal:** Build a fast, from-scratch inference engine that reflects how real LLM serving works.
- **What we'll build:**
  - Pre-allocated **KV Cache** separating the **prefill** phase (compute-bound) from the **decode** phase (memory-bandwidth-bound).
  - Numerical parity test proving cached token-by-token decoding matches full uncached forward passes.
  - Modern sampling pipeline: greedy, temperature, top-k, top-p (nucleus), min-p, and repetition penalty.
  - Safe streaming UTF-8 token decoder (buffering incomplete multi-byte sequences) + interactive CLI.
- **Done when:** KV-cache parity passes within numerical tolerance, streaming CLI feels responsive, and prefill/decode tokens-per-second + VRAM footprint are measured.
- **Step doc:** `docs/steps/06-inference-engine.md` (covering prefill vs. decode roofline/bandwidth physics, KV-cache memory math & why GQA matters here, sampling trade-offs, and alternatives like continuous batching, PagedAttention/vLLM, speculative decoding, FlashDecoding, and INT8/INT4 quantization).

### Step 7: Supervised Fine-Tuning (SFT) & Evaluation
- **Goal:** Turn the base story-completion model into an instruction-following chat model and evaluate it honestly.
- **What we'll build:**
  - Chat template formatter (`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n...<|im_end|>`).
  - Story-instruction SFT dataset preparation (prompt → story / interactive follow-ups).
  - Custom SFT training loop with **assistant-only loss masking** (labels set to `-100` on prompt/system/user tokens), lower learning rate, and early-stopping / validation checks to avoid catastrophic forgetting.
  - Interactive chat mode in the inference CLI + lightweight evaluation suite (base vs. SFT prompt comparisons, perplexity, throughput benchmarks).
- **Done when:** The SFT model reliably follows story prompts, respects stop tokens (`<|im_end|>`), and clearly improves instruction adherence over the base checkpoint.
- **Step doc:** `docs/steps/07-sft-and-evaluation.md` (covering how SFT shifts output distribution without adding much new knowledge, loss masking mechanics, overfitting/catastrophic forgetting, and alternatives like LoRA/QLoRA, preference optimization [DPO/ORPO], and RL post-training [PPO/GRPO]).

---

## 5. Possible v2 Extensions (After Proof of Concept)

Once the entire pipeline is verified end-to-end on TinyStories:
- **Scale Up Data & Model:** Train a ~100M–150M model with a 32k vocab on **FineWeb-Edu**, followed by general-purpose chat SFT (e.g., SmolTalk).
- **Post-Training Alignment:** Implement **DPO** or **GRPO** from scratch.
- **Inference Optimization:** Add batched generation, INT8/INT4 weight quantization, speculative decoding (using our smaller v1 checkpoint as a draft model!), or an OpenAI-compatible HTTP server.
- **Architecture Experiments:** Swap GQA for Multi-Head Latent Attention (MLA), add a small Mixture-of-Experts (MoE) layer, or test the **Muon** optimizer against `AdamW`.
