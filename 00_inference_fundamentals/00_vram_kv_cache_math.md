# 00 — LLM Inference Fundamentals: Roofline, VRAM Budget & KV-Cache Math

Before spinning up a single GPU or launching `vllm serve`, a production ML infrastructure engineer answers **three math questions on paper**:

1. **Will the model even fit in VRAM — and how much memory is left for the KV Cache?**
2. **How many concurrent users can one GPU serve before the KV Cache fills up (causing queuing or preemptions)?**
3. **What is the physical speed limit (tok/s) of this GPU for single-user decode?**

This module derives the exact first-principles equations behind all three, verified against **vLLM V1** architecture and modern **2026 models**: **`Qwen/Qwen3.5-9B`** (Hybrid DeltaNet + Full Attention), **`Qwen/Qwen3.5-4B`**, and **`Qwen/Qwen3-8B`** (classic Dense GQA Transformer).

---

## 1. The Two Regimes of LLM Inference

Generating a single LLM response consists of two completely different hardware workloads:

| Property | **Prefill Phase** (Prompt Processing) | **Decode Phase** (Token Generation) |
| :--- | :--- | :--- |
| **What happens** | Processes all $N$ input tokens in parallel in 1 forward pass | Generates 1 new token per forward pass, sequentially (autoregressive) |
| **Core operation** | Matrix × Matrix (`GEMM`) | Matrix × Vector (`GEMV`) at batch size 1 |
| **Hardware bottleneck** | **Compute-bound** (Tensor Core TFLOPS) | **Memory-Bandwidth-bound** (VRAM / HBM GB/s) |
| **Primary user metric** | **TTFT** (Time to First Token) | **TPOT** & **ITL** (Streaming speed) |

### Why is Decode Memory-Bandwidth Bound? (Roofline Intuition)

Imagine serving `Qwen/Qwen3.5-9B` in BF16 (~16.7 GiB text weights with `--language-model-only`) to **1 user**:
- To generate **just 1 output token**, the GPU must stream **all ~16.7 GiB of model weights** (plus active cache/state) from VRAM into the GPU's compute cores.
- Doing matrix-vector multiplication on 1 token takes very few FLOPs compared to the massive time spent reading ~18 GB from VRAM.
- So the Tensor Cores sit **~95%+ idle** waiting for memory!

This gives us a remarkably accurate **physical speed limit** for single-user decode:

$$\text{Max Decode Speed (tok/s)} \approx \frac{\text{GPU Memory Bandwidth (GB/s)}}{\text{Model Weight Size (GB)}}$$

$$\text{Minimum Possible TPOT (ms/tok)} \approx \frac{1000}{\text{Max Decode Speed (tok/s)}}$$

Look at what this equation immediately reveals:
- **`Qwen3.5-9B` (BF16, ~17.9 GB)** on **A100 40GB (1,555 GB/s)** → `1555 / 17.9 ≈ 86.9 tok/s` (min TPOT `~11.5 ms/tok`).
- **`Qwen3.5-9B` (FP8, ~9.4 GB)** on **L4 (300 GB/s)** → `300 / 9.4 ≈ 31.9 tok/s` (almost **2× faster** than BF16 on L4, AND fits with huge KV headroom!).
- **`Qwen3.5-4B` (BF16, ~8.4 GB)** on **L4 (300 GB/s)** → `300 / 8.4 ≈ 35.7 tok/s`, and on **A100 40GB** → **`185 tok/s`**!

> **Enterprise Takeaway #1:** Quantization (BF16 → FP8 / AWQ 4-bit) doesn't just save VRAM — it **directly multiplies single-user decode speed** because fewer bytes travel across the VRAM bus per token.
>
> **Enterprise Takeaway #2:** **Continuous Batching** is the superpower of LLM serving! When you decode 32 users together in one step, the GPU still reads the model weights **only once**, reusing them across all 32 users. That shifts decode from starved `GEMV` toward dense `GEMM` — multiplying **total system throughput (tok/s)** far beyond the single-user ceiling!

---

## 2. Where Does Your GPU VRAM Actually Go in vLLM?

When vLLM boots a model on a GPU, VRAM is split into **three buckets**:

$$\text{Usable VRAM} = \text{Model Weights} + \text{Runtime Overhead (Activations + CUDA Graphs + PyTorch)} + \text{Cache Pool (KV + Hybrid State)}$$

1. **Model Weights:** Static memory occupied by parameters (`num_params × bytes_per_param`).
   - *Pro Tip for Qwen3.5:* `Qwen3.5` models are natively multimodal (Vision + Text). For pure text serving, pass **`--language-model-only`** to `vllm serve` (from the official vLLM Qwen3.5 recipe) to skip loading the vision encoder and hand that VRAM straight to the KV cache!
2. **Runtime Overhead (~1.5 – 2.5 GiB):** Temporary forward-pass activation tensors, PyTorch CUDA allocator workspace, and captured CUDA Graphs.
3. **KV Cache Pool (Everything Left Over):** vLLM grabs the remaining memory budget and divides it into fixed-size **PagedAttention blocks** (default: **16 tokens per block**).

### Latest vLLM V1 Behavior (`gpu_memory_utilization`)
Per the official vLLM stable docs:
- On CUDA/ROCm, vLLM V1 uses the **extensible KV cache** by default, measuring actual memory after warmup and sizing KV cache dynamically from free headroom (`gpu_memory_utilization` defaults to `None` → `1.0` with extensible KV cache, or `0.92` on estimate-based fallback).
- For predictable benchmarking or shared GPUs, explicitly setting `--gpu-memory-utilization 0.90` gives a clean, conservative safety margin.

---

## 3. Exact KV-Cache Formula: Dense GQA vs 2026 Hybrid Architecture!

The exact KV-cache memory for **1 token** across all full-attention layers is:

$$\text{KV Bytes per Token} = 2 \times n_{\text{kv\_layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times \text{bytes\_per\_elem}$$

Where:
- **`2`**: One tensor for **Key (`K`)** and one tensor for **Value (`V`)**.
- **`n_kv_layers`**: Number of layers that use **full softmax attention** (all layers in Dense Transformers; only **every 4th layer** in Qwen3.5's 3:1 Hybrid architecture!).
- **`n_kv_heads`**: Number of KV heads (`num_key_value_heads` in `config.json`) — **NOT** `num_attention_heads` (Grouped-Query Attention!).
- **`d_head`**: Exact `head_dim` from `config.json` (note: in Qwen3.5, `head_dim = 256` is set explicitly and is **not** always `hidden_size // num_attention_heads`!).
- **`bytes_per_elem`**: `2` for BF16/FP16 KV cache (or `1` if `--kv-cache-dtype fp8` is enabled).

### Mind-Blowing 2026 Architecture Comparison: `Qwen3.5-9B` vs `Qwen3-8B`

| Spec (`config.json`) | `Qwen/Qwen3.5-9B` (Hybrid) | `Qwen/Qwen3.5-4B` (Hybrid) | `Qwen/Qwen3-8B` (Dense) |
| :--- | :---: | :---: | :---: |
| Architecture Type | **3:1 Hybrid (Gated DeltaNet + Full Attn)** | **3:1 Hybrid (Gated DeltaNet + Full Attn)** | Classic Dense Transformer |
| Total `num_hidden_layers` | 32 | 32 | 36 |
| **Full-Attention Layers (`n_kv_layers`)** | **8** (`full_attention_interval = 4`) | **8** (`full_attention_interval = 4`) | **36** (all layers) |
| Linear-Attention Layers (O(1) state) | 24 (Gated DeltaNet) | 24 (Gated DeltaNet) | 0 |
| `num_key_value_heads` / `head_dim` | `4` / `256` | `4` / `256` | `8` / `128` |
| **KV Cache / Token (BF16)** | **32 KiB** (`32,768 B`) | **32 KiB** (`32,768 B`) | **144 KiB** (`147,456 B`) |
| **KV Cache for 4,096 tokens** | **128 MiB** (+ ~24 MiB fixed state) | **128 MiB** (+ ~18 MiB fixed state) | **576 MiB** |

> **Why Hybrid Architectures Changed Production Inference in 2026:**
> Even though **`Qwen3.5-9B`** has *more* parameters than **`Qwen3-8B`**, it uses **4.5× LESS KV-cache memory per token** (`32 KiB` vs `144 KiB`)! Why? Because 75% of its layers use **Gated DeltaNet** linear attention, which compresses past context into a tiny **constant-size O(1) recurrent state** instead of growing a KV cache with every token.

---

## 4. PagedAttention Block Math & Max Concurrency

In vLLM, the KV Cache Pool is partitioned into uniform blocks of `block_size = 16` tokens:

1. **Bytes per KV Block:**
   $$\text{Block Size (Bytes)} = \text{KV Bytes per Token} \times 16$$
   - For Qwen3.5-9B / 4B (BF16): `32 KiB × 16 = 512 KiB` (`0.5 MiB`) per block!
2. **Blocks Needed per Sequence** (for average length $L = \text{prompt} + \text{output}$):
   $$\text{Blocks per Request} = \left\lceil \frac{L}{16} \right\rceil$$
   Why ceiling (`ceil`)? Because PagedAttention allocates **whole blocks** on demand. The final partial block wastes at most `15` tokens (`< 1%` at 2K context) — eliminating the `60%–80%` memory waste of older static-allocation engines.
3. **Max Concurrent Sequences** (accounting for both KV blocks and Hybrid recurrent state):
   $$\text{Max Concurrency} = \left\lfloor \frac{\text{Cache Budget (Bytes)}}{\text{Blocks per Request} \times \text{Block Bytes} + \text{Recurrent State Bytes}} \right\rfloor$$

---

## 5. Run the Capacity Planner

Run [`00_vram_kv_cache_math.py`](./00_vram_kv_cache_math.py) to compute exact capacity tables across Colab Pro GPUs (`T4`, `L4`, `A100 40GB`, `A100 80GB`):

```powershell
python 00_inference_fundamentals/00_vram_kv_cache_math.py
```

### Which Model Should You Serve on Colab Pro?
- **On Colab A100 (40 GB / 80 GB):** **`Qwen/Qwen3.5-9B` (BF16, `--language-model-only`)** — flagship 2026 hybrid model, ~17 GiB KV headroom, ~190+ concurrent 2K-context requests, ~87 tok/s roofline!
- **On Colab L4 (24 GB):**
  - **`Qwen/Qwen3.5-4B` (BF16, `--language-model-only`)** for massive concurrency (~130+ requests) and smooth stress testing!
  - Or **`Qwen/Qwen3.5-9B` (FP8 / quantized)** on L4 (Ada Lovelace natively supports FP8!) for 9B quality + high concurrency!
  - *(Note: BF16 `Qwen3.5-9B` fits tightly on L4 with ~1.7 GiB cache — okay for low-concurrency tests, tight for heavy load testing.)*
