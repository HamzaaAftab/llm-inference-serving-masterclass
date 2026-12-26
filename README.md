# Production LLM Inference Engineering with vLLM

> **An end-to-end, hands-on system design guide to serving, benchmarking, observing, and tuning Large Language Models in production using vLLM V1.**

Instead of toy hello-world examples, this repository walks through the real engineering workflow used by production AI infrastructure teams:

```
┌───────────────────────────┐       HTTPS (SSE)       ┌──────────────────────────────────────┐
│  Local Benchmark & App    │ ──────────────────────► │  Cloudflare Tunnel (Public Edge)     │
│  - Async Load Generator   │ ◄────────────────────── │  - Zero open ports, TLS termination  │
│  - SLO / Goodput Tracker  │    Streaming Tokens     └──────────────────┬───────────────────┘
│  - Prometheus Scraper     │                                            │ localhost:8000
└───────────────────────────┘                                            ▼
                                                      ┌──────────────────────────────────────┐
                                                      │  Colab Pro GPU (L4 / A100)           │
                                                      │  - vLLM V1 OpenAI-Compatible Server  │
                                                      │  - PagedAttention + Continuous Batch │
                                                      │  - Chunked Prefill + Prefix Caching  │
                                                      │  - /v1/chat/completions + /metrics   │
                                                      └──────────────────────────────────────┘
```

---

## Roadmap & Modules

Every module pairs a **deep-dive system design guide (`.md`)** with **clean, runnable, production-style code (`.py` / `.ipynb`)**:

| Module | Topic | Status |
| :--- | :--- | :---: |
| **[`00_inference_fundamentals/`](./00_inference_fundamentals/)** | First Principles: Prefill vs Decode, Roofline Intuition, Exact VRAM & KV-Cache Math (Dense GQA vs 2026 Hybrid DeltaNet), PagedAttention Capacity Planner | ✅ Ready |
| `01_vllm_colab_serving/` | Serving `Qwen/Qwen3.5-9B` & `Qwen/Qwen3.5-4B` on Colab Pro (L4/A100) with vLLM V1 (`>= 0.17`) + Cloudflare Tunnel + Health & Streaming Verification | ⏳ Next |
| `02_vllm_engine_internals/` | Inside vLLM V1: PagedAttention, Continuous Batching, Chunked Prefill (`max_num_batched_tokens`), Automatic Prefix Caching | ⏳ Planned |
| `03_load_testing_harness/` | Async Python (`asyncio` + `httpx`) Load Generator: TTFT, TPOT, ITL (P50/P95/P99), Throughput (tok/s & RPS), and SLO Goodput | ⏳ Planned |
| `04_observability_and_profiling/` | Scraping vLLM V1 Prometheus `/metrics` (`vllm:kv_cache_usage_perc`, queue depth, preemptions) + Latency-vs-Throughput Knee Curves | ⏳ Planned |
| `05_production_tuning_experiments/` | Controlled A/B Benchmarks: Prefix Caching, Chunked Prefill tuning, BF16 vs Quantization (AWQ/FP8), and L4 vs A100 | ⏳ Planned |
| `06_enterprise_client_patterns/` | Production App Resilience: Streaming Clients, Timeouts/Retries, Concurrency Caps, and Load Shedding to Protect SLOs | ⏳ Planned |

---

## Core Metrics Reference

| Metric | Full Name | Unit | Primary Bottleneck | What It Tells You |
| :--- | :--- | :--- | :--- | :--- |
| **TTFT** | Time to First Token | `ms` | Queue Wait + Prefill (Compute) | How fast the user sees the response start |
| **TPOT** | Time Per Output Token | `ms/tok` | Decode (VRAM Bandwidth) | Average time per generated token (`1000 / TPOT` = tok/s per user) |
| **ITL** | Inter-Token Latency | `ms` | Decode + Preemption/Prefill Interference | Exact pause between consecutive tokens; P99 spikes reveal stuttering |
| **Throughput** | System Token Throughput | `tok/s` | Total GPU Utilization & Batch Size | Total output tokens/sec generated across **all** concurrent users |
| **Goodput** | SLO-Compliant Throughput | `%` or `req/s` | Entire Serving Pipeline | Requests/sec that met **both** TTFT and TPOT/ITL SLO targets |

---

## Quick Start (Module 00)

```powershell
python 00_inference_fundamentals/00_vram_kv_cache_math.py
```
