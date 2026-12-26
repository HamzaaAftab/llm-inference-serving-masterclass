"""
00 — Production LLM Inference Capacity Planner (VRAM, KV Cache & Roofline Math)

Why this script exists:
    Before provisioning a GPU or running `vllm serve`, ML infrastructure teams
    calculate memory and bandwidth limits from first principles. This tool takes
    exact HuggingFace `config.json` values (supporting both classic Dense GQA
    Transformers like Qwen3-8B and modern 2026 Hybrid Linear+Full Attention
    models like Qwen3.5-9B / Qwen3.5-4B) to answer:
      1. Does the model fit in VRAM?
      2. How many GiB remain for vLLM's PagedAttention KV-cache pool?
      3. How many concurrent requests fit before queuing/preemption occurs?
      4. What is the hardware ceiling for single-user decode speed (tok/s & TPOT)?

Usage:
    python 00_inference_fundamentals/00_vram_kv_cache_math.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Unit Conversion Constants
# ---------------------------------------------------------------------------
# Why separate GiB (binary, 1024^3) from GB (decimal, 10^9)?
#   - PyTorch, CUDA, and `nvidia-smi` measure VRAM in binary units (MiB / GiB).
#   - GPU datasheets quote Memory Bandwidth in decimal units (GB/s = 10^9 B/s).
# Mixing the two introduces a ~7.4% error; keeping them explicit is good hygiene.
BYTES_PER_KIB: int = 1024
BYTES_PER_MIB: int = 1024**2
BYTES_PER_GIB: int = 1024**3
BYTES_PER_GB_DECIMAL: int = 10**9

# vLLM's default PagedAttention block size is 16 tokens per block.
DEFAULT_BLOCK_SIZE_TOKENS: int = 16


# ---------------------------------------------------------------------------
# Data Models (Immutable Specs using frozen dataclasses)
# ---------------------------------------------------------------------------
# Why `@dataclass(frozen=True)`?
#   - Hardware and model configs should never be accidentally mutated mid-run.
#   - Frozen dataclasses are clean, self-documenting, and zero-dependency.
@dataclass(frozen=True)
class ModelSpec:
    """Architecture parameters taken directly from a HuggingFace `config.json`."""

    name: str
    params_billions: float          # Total parameter count (text backbone when --language-model-only)
    num_hidden_layers: int          # Total Transformer/hybrid layers in backbone
    hidden_size: int                # Model hidden dimension (d_model)
    num_attention_heads: int        # Query heads in full-attention layers
    num_key_value_heads: int        # KV heads in full-attention layers (GQA!)
    weight_bytes_per_param: float   # 2.0 for BF16/FP16, 1.0 for FP8, ~0.58 for AWQ 4-bit
    kv_cache_bytes: int = 2         # 2 bytes for BF16/FP16 KV cache (1 byte for FP8 KV)
    # Modern architectures (e.g., Qwen3.5) decouple `head_dim` from `hidden_size // n_heads`
    # and use hybrid attention where only a subset of layers maintain a growing KV cache.
    explicit_head_dim: int | None = None
    full_attention_layers: int | None = None
    # Hybrid linear-attention (Gated DeltaNet) models keep a fixed O(1) recurrent state per
    # active sequence (does NOT grow with prompt length). 0.0 for pure Transformers.
    recurrent_state_mib_per_seq: float = 0.0

    @property
    def head_dim(self) -> int:
        """Exact attention head dimension (`head_dim` in config.json if explicitly set)."""
        if self.explicit_head_dim is not None:
            return self.explicit_head_dim
        return self.hidden_size // self.num_attention_heads

    @property
    def kv_layers(self) -> int:
        """Number of layers that actually allocate token-by-token KV cache."""
        if self.full_attention_layers is not None:
            return self.full_attention_layers
        return self.num_hidden_layers

    @property
    def arch_label(self) -> str:
        """Short label showing Dense vs Hybrid attention layout."""
        if self.kv_layers < self.num_hidden_layers:
            return f"Hybrid ({self.kv_layers}/{self.num_hidden_layers} full)"
        return f"Dense ({self.num_hidden_layers}/{self.num_hidden_layers} full)"


@dataclass(frozen=True)
class GPUSpec:
    """Hardware specifications for a single GPU (Colab Pro tiers)."""

    name: str
    vram_gib: float                 # Total usable VRAM in GiB
    memory_bandwidth_gb_s: float    # Peak VRAM bandwidth in decimal GB/s
    bf16_supported: bool = True     # T4 (Turing) supports FP16, not native BF16


@dataclass(frozen=True)
class CapacityReport:
    """Computed memory, concurrency, and roofline speed numbers for one setup."""

    model_name: str
    gpu_name: str
    fits_in_vram: bool
    weights_gib: float
    runtime_overhead_gib: float
    kv_cache_budget_gib: float
    kv_kib_per_token: float
    total_kv_blocks: int
    total_kv_token_capacity: int
    max_concurrent_requests: int
    theoretical_max_decode_tok_s: float
    theoretical_min_tpot_ms: float


# ---------------------------------------------------------------------------
# Core First-Principles Calculations
# ---------------------------------------------------------------------------
def compute_model_weights_bytes(model: ModelSpec) -> int:
    """
    Calculate static VRAM needed to hold the model's parameters.

    Formula:
        weights_bytes = (params_billions * 1e9) * weight_bytes_per_param

    Note on 4-bit quantization (AWQ / GPTQ):
        Even though weights are 4-bit (0.5 bytes/param), quantization scales,
        zero-points, and unquantized layers (embeddings, lm_head, layernorms)
        add ~10-15% overhead, so ~0.58 bytes/param is realistic in practice.
    """
    total_params = model.params_billions * 1e9
    return int(total_params * model.weight_bytes_per_param)


def compute_kv_bytes_per_token(model: ModelSpec) -> int:
    """
    Calculate exact KV-cache memory consumed by ONE token across full-attention layers.

    Formula:
        kv_bytes_per_token = 2 * kv_layers * num_kv_heads * head_dim * kv_bytes

    Why multiply by 2?
        Every token stores TWO tensors at each full-attention layer: Key (K) & Value (V).
    Why `kv_layers` instead of `num_hidden_layers`?
        In 2026 Hybrid models like Qwen3.5 (3:1 Gated DeltaNet + Full Attention),
        only every 4th layer (8 of 32 layers) allocates a growing KV cache! The other
        24 linear-attention layers use a fixed O(1) recurrent state per sequence.
    """
    return (
        2
        * model.kv_layers
        * model.num_key_value_heads
        * model.head_dim
        * model.kv_cache_bytes
    )


def plan_capacity(
    model: ModelSpec,
    gpu: GPUSpec,
    avg_seq_len: int = 2048,
    gpu_memory_utilization: float = 0.90,
    runtime_overhead_gib: float = 1.8,
    block_size: int = DEFAULT_BLOCK_SIZE_TOKENS,
) -> CapacityReport:
    """
    Estimate vLLM serving capacity and roofline decode speed for a (Model, GPU) pair.

    Args:
        model: Architecture & precision spec of the LLM.
        gpu: Target GPU VRAM and bandwidth spec.
        avg_seq_len: Expected average total tokens per request (prompt + output).
        gpu_memory_utilization: Fraction of VRAM allocated to vLLM (e.g., 0.90).
            In vLLM V1 with extensible KV cache, vLLM auto-sizes from measured
            headroom; 0.90 is a conservative planning assumption.
        runtime_overhead_gib: Reserved GiB for activations, PyTorch allocator, and
            CUDA graphs (typically ~1.5-2.5 GiB for 4B-9B models).
        block_size: Tokens per PagedAttention block (vLLM default = 16).
    """
    weights_bytes = compute_model_weights_bytes(model)
    weights_gib = weights_bytes / BYTES_PER_GIB

    # Step 1: Total VRAM vLLM is allowed to manage on this GPU.
    usable_vram_gib = gpu.vram_gib * gpu_memory_utilization

    # Step 2: Whatever remains after model weights + runtime overhead becomes
    #         the PagedAttention KV-cache (and hybrid state) pool.
    kv_cache_budget_gib = usable_vram_gib - weights_gib - runtime_overhead_gib
    fits_in_vram = kv_cache_budget_gib > 0.25  # Need at least ~256 MiB for cache

    # Step 3: Calculate per-token and per-block KV-cache memory.
    kv_bytes_per_token = compute_kv_bytes_per_token(model)
    kv_kib_per_token = kv_bytes_per_token / BYTES_PER_KIB
    bytes_per_block = kv_bytes_per_token * block_size

    if fits_in_vram:
        kv_budget_bytes = int(kv_cache_budget_gib * BYTES_PER_GIB)

        # Floor division: vLLM can only allocate whole PagedAttention blocks.
        total_kv_blocks = kv_budget_bytes // bytes_per_block
        total_kv_token_capacity = total_kv_blocks * block_size

        # Ceiling division: a sequence of length L consumes ceil(L / block_size) blocks.
        # Add fixed recurrent-state memory for Hybrid models (DeltaNet state per sequence).
        blocks_per_request = math.ceil(avg_seq_len / block_size)
        kv_bytes_per_request = blocks_per_request * bytes_per_block
        recurrent_bytes_per_request = int(model.recurrent_state_mib_per_seq * BYTES_PER_MIB)
        total_cache_bytes_per_request = kv_bytes_per_request + recurrent_bytes_per_request

        max_concurrent_requests = kv_budget_bytes // total_cache_bytes_per_request
    else:
        kv_cache_budget_gib = max(kv_cache_budget_gib, 0.0)
        total_kv_blocks = 0
        total_kv_token_capacity = 0
        max_concurrent_requests = 0

    # Step 4: Roofline physical ceiling for single-user decode (batch size = 1).
    # At batch size 1, generating 1 token requires reading ALL model weights once
    # from VRAM. Convert weights to decimal GB to match NVIDIA's GB/s bandwidth spec.
    weights_gb_decimal = weights_bytes / BYTES_PER_GB_DECIMAL
    theoretical_max_decode_tok_s = gpu.memory_bandwidth_gb_s / weights_gb_decimal
    theoretical_min_tpot_ms = 1000.0 / theoretical_max_decode_tok_s

    return CapacityReport(
        model_name=model.name,
        gpu_name=gpu.name,
        fits_in_vram=fits_in_vram,
        weights_gib=weights_gib,
        runtime_overhead_gib=runtime_overhead_gib,
        kv_cache_budget_gib=kv_cache_budget_gib,
        kv_kib_per_token=kv_kib_per_token,
        total_kv_blocks=total_kv_blocks,
        total_kv_token_capacity=total_kv_token_capacity,
        max_concurrent_requests=max_concurrent_requests,
        theoretical_max_decode_tok_s=theoretical_max_decode_tok_s,
        theoretical_min_tpot_ms=theoretical_min_tpot_ms,
    )


# ---------------------------------------------------------------------------
# Catalog of Modern 2026 Models & Colab Pro GPUs (Verified Specs)
# ---------------------------------------------------------------------------
MODELS: list[ModelSpec] = [
    ModelSpec(
        name="Qwen3.5-9B (BF16, text-only)",
        params_billions=8.95,           # ~9B text backbone with `--language-model-only`
        num_hidden_layers=32,
        hidden_size=4096,
        num_attention_heads=16,
        num_key_value_heads=4,
        weight_bytes_per_param=2.0,
        explicit_head_dim=256,
        full_attention_layers=8,        # 3:1 Hybrid DeltaNet -> only 8/32 layers use KV cache!
        recurrent_state_mib_per_seq=24.0,  # ~24 MiB fixed O(1) DeltaNet state across 24 layers
    ),
    ModelSpec(
        name="Qwen3.5-9B (FP8, text-only)",
        params_billions=8.95,
        num_hidden_layers=32,
        hidden_size=4096,
        num_attention_heads=16,
        num_key_value_heads=4,
        weight_bytes_per_param=1.05,    # FP8 weights + small unquantized layers/scales
        explicit_head_dim=256,
        full_attention_layers=8,
        recurrent_state_mib_per_seq=24.0,
    ),
    ModelSpec(
        name="Qwen3.5-4B (BF16, text-only)",
        params_billions=4.20,           # ~4.2B text backbone with `--language-model-only`
        num_hidden_layers=32,
        hidden_size=2560,
        num_attention_heads=16,
        num_key_value_heads=4,
        weight_bytes_per_param=2.0,
        explicit_head_dim=256,
        full_attention_layers=8,        # Same ultra-lean 32 KiB/token full-attn KV cache!
        recurrent_state_mib_per_seq=18.0,
    ),
    ModelSpec(
        name="Qwen3-8B (BF16, Dense GQA)",
        params_billions=8.19,
        num_hidden_layers=36,
        hidden_size=4096,
        num_attention_heads=32,
        num_key_value_heads=8,          # Classic dense Transformer: all 36 layers cache KV!
        weight_bytes_per_param=2.0,
    ),
]

COLAB_GPUS: list[GPUSpec] = [
    GPUSpec(name="T4 (16 GB)", vram_gib=15.0, memory_bandwidth_gb_s=300.0, bf16_supported=False),
    GPUSpec(name="L4 (24 GB)", vram_gib=22.5, memory_bandwidth_gb_s=300.0, bf16_supported=True),
    GPUSpec(name="A100 (40 GB)", vram_gib=39.5, memory_bandwidth_gb_s=1555.0, bf16_supported=True),
    GPUSpec(name="A100 (80 GB)", vram_gib=79.2, memory_bandwidth_gb_s=2039.0, bf16_supported=True),
]


# ---------------------------------------------------------------------------
# Pretty Report Printer
# ---------------------------------------------------------------------------
def print_architecture_summary(models: list[ModelSpec]) -> None:
    """Show exact per-token KV cache math comparing Hybrid (Qwen3.5) vs Dense (Qwen3)."""
    header = (
        f"{'Model':<30} | {'Architecture':<19} | {'Weights':>8} | "
        f"{'KV/Tok':>10} | {'KV @ 4K ctx':>12}"
    )
    print("=" * len(header))
    print("1. MODEL ARCHITECTURE & KV-CACHE FOOTPRINT (HYBRID DELTANET vs DENSE GQA)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for m in models:
        weights_gib = compute_model_weights_bytes(m) / BYTES_PER_GIB
        kv_bytes = compute_kv_bytes_per_token(m)
        kv_kib = kv_bytes / BYTES_PER_KIB
        kv_4k_mib = (kv_bytes * 4096) / BYTES_PER_MIB
        print(
            f"{m.name:<30} | {m.arch_label:<19} | {weights_gib:>6.2f} G | "
            f"{kv_kib:>6.1f} KiB | {kv_4k_mib:>8.1f} MiB"
        )
    print()


def print_capacity_matrix(
    models: list[ModelSpec],
    gpus: list[GPUSpec],
    avg_seq_len: int = 2048,
) -> None:
    """Print side-by-side capacity & roofline decode speed across all (Model, GPU) pairs."""
    header = (
        f"{'Model':<30} | {'GPU':<12} | {'Status':<7} | {'Cache Pool':>10} | "
        f"{'KV Tokens':>10} | {'Max Conc.':>9} | {'Peak Decode':>12} | {'Min TPOT':>9}"
    )
    print("=" * len(header))
    print(
        f"2. PRODUCTION CAPACITY & ROOFLINE PLANNER "
        f"(avg_seq_len={avg_seq_len} tokens, gpu_mem_util=0.90, block_size=16)"
    )
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for model in models:
        for gpu in gpus:
            report = plan_capacity(model=model, gpu=gpu, avg_seq_len=avg_seq_len)

            if not report.fits_in_vram:
                print(
                    f"{report.model_name:<30} | {report.gpu_name:<12} | {'OOM':<7} | "
                    f"{'--':>10} | {'--':>10} | {'0':>9} | {'--':>12} | {'--':>9}"
                )
            else:
                print(
                    f"{report.model_name:<30} | {report.gpu_name:<12} | {'FITS':<7} | "
                    f"{report.kv_cache_budget_gib:>8.2f} G | "
                    f"{report.total_kv_token_capacity:>10,} | "
                    f"{report.max_concurrent_requests:>9,} | "
                    f"{report.theoretical_max_decode_tok_s:>8.1f} t/s | "
                    f"{report.theoretical_min_tpot_ms:>6.1f} ms"
                )
        print("-" * len(header))

    print("\nNotes:")
    print("  * Qwen3.5 models are natively multimodal; passing `--language-model-only` to vLLM")
    print("    skips loading the vision encoder and frees extra VRAM for KV cache.")
    print("  * 'Max Conc.' for Qwen3.5 includes both PagedAttention KV blocks AND fixed O(1)")
    print("    Gated DeltaNet recurrent state per active sequence.")
    print("  * 'Peak Decode' & 'Min TPOT' are theoretical batch-size-1 ceilings (BW / Weights).")
    print("    Under continuous batching, TOTAL system throughput scales far beyond Peak Decode!")


def main() -> None:
    print_architecture_summary(MODELS)
    print_capacity_matrix(MODELS, COLAB_GPUS, avg_seq_len=2048)


if __name__ == "__main__":
    main()
