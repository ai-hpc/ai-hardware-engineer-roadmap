"""Analytical cost model for looped (recurrent-depth) transformers. Standard library only.

A looped model stores a block of ``layers`` once and applies it ``loops`` times
per token (optionally between a non-looped prelude and coda). That changes three
budgets differently:

* capacity (bytes resident): weights shrink by up to ``loops``x; the KV cache may
  grow by ``loops``x if every loop keeps its own keys and values;
* traffic (bytes moved per decoded token): each sequential loop re-reads the
  block's weights and attends over a KV cache again, unless the block stays
  on-chip or several loops are served from one read;
* compute (FLOPs per token): grows with the effective depth.

Every function returns a lower bound or an exact count under stated assumptions.
None of them is a latency prediction; measure on the device.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

KV_POLICIES = ("per_loop", "shared_first", "last_step")


@dataclass(frozen=True)
class LoopedConfig:
    hidden: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    layers: int                 # unique layers in the looped block
    loops: int = 1              # times the block runs per token (R)
    prelude: int = 0            # unique layers before the loop (Huginn-style)
    coda: int = 0               # unique layers after the loop
    tied_embeddings: bool = False
    gated_mlp: bool = True
    norms_per_layer: int = 2    # pre-norm blocks have 2; Ouro's sandwich norm has 4
    extra_params: int = 0       # e.g. an exit gate

    def __post_init__(self):
        for name in ("hidden", "intermediate", "heads", "kv_heads", "head_dim", "vocab", "layers", "loops"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.prelude < 0 or self.coda < 0 or self.heads % self.kv_heads:
            raise ValueError("invalid prelude/coda or head grouping")

    @classmethod
    def from_hf_config(cls, cfg: dict, loops_key: str = "total_ut_steps", **architecture) -> "LoopedConfig":
        """Read a Hugging Face config.json. Facts a config does not state (norm count, extra
        modules) must be read from the modeling code and passed explicitly."""
        heads = cfg["num_attention_heads"]
        return cls(hidden=cfg["hidden_size"], intermediate=cfg["intermediate_size"], heads=heads,
                   kv_heads=cfg.get("num_key_value_heads", heads),
                   head_dim=cfg.get("head_dim", cfg["hidden_size"] // heads), vocab=cfg["vocab_size"],
                   layers=cfg["num_hidden_layers"], loops=cfg.get(loops_key, 1),
                   tied_embeddings=cfg.get("tie_word_embeddings", False), **architecture)

    def with_loops(self, loops: int) -> "LoopedConfig":
        return replace(self, loops=loops)

    @property
    def effective_depth(self) -> int:
        return self.prelude + self.loops * self.layers + self.coda

    @property
    def stored_layers(self) -> int:
        return self.prelude + self.layers + self.coda


def layer_params(c: LoopedConfig) -> int:
    attention = c.hidden * c.heads * c.head_dim * 2 + c.hidden * c.kv_heads * c.head_dim * 2   # q, o, k, v
    mlp = (3 if c.gated_mlp else 2) * c.hidden * c.intermediate
    return attention + mlp + c.norms_per_layer * c.hidden                                     # RMSNorm gains


def param_count(c: LoopedConfig) -> dict:
    per_layer = layer_params(c)
    counts = {"embedding": c.vocab * c.hidden, "lm_head": 0 if c.tied_embeddings else c.vocab * c.hidden,
              "block": c.layers * per_layer, "prelude": c.prelude * per_layer, "coda": c.coda * per_layer,
              "final_norm": c.hidden, "extra": c.extra_params}
    counts["total"] = sum(counts.values())
    return counts


def kv_entries_per_token(c: LoopedConfig, policy: str) -> int:
    """How many (layer-application) K/V pairs one token leaves in the cache."""
    if policy not in KV_POLICIES:
        raise ValueError(f"policy must be one of {KV_POLICIES}")
    looped = c.loops * c.layers if policy == "per_loop" else c.layers
    return c.prelude + looped + c.coda


def kv_bytes_per_entry(c: LoopedConfig, bytes_per_element: float = 2.0) -> float:
    return 2 * c.kv_heads * c.head_dim * bytes_per_element          # K and V


def kv_cache_bytes(c: LoopedConfig, tokens: int, policy: str, bytes_per_element: float = 2.0) -> float:
    """Capacity: bytes resident for ``tokens`` cached tokens (batch 1)."""
    if tokens < 0:
        raise ValueError("tokens must be >= 0")
    return tokens * kv_entries_per_token(c, policy) * kv_bytes_per_entry(c, bytes_per_element)


def kv_read_bytes(c: LoopedConfig, context: int, policy: str, bytes_per_element: float = 2.0,
                  fused_loops: bool = False) -> float:
    """Traffic: K/V bytes read to decode one token with ``context`` cached tokens.

    Every loop attends over the context. Sharing one loop's cache across loops
    ("shared_first", "last_step") saves capacity but each loop still reads it,
    unless a fused kernel serves all loops from a single read (``fused_loops``),
    which cross-loop-parallel decoding makes possible.
    """
    reads_of_looped = c.layers * (1 if (fused_loops and policy != "per_loop") else c.loops)
    return context * (c.prelude + reads_of_looped + c.coda) * kv_bytes_per_entry(c, bytes_per_element)


def decode_bytes_per_token(c: LoopedConfig, context: int, policy: str = "per_loop",
                           bytes_per_param: float = 2.0, kv_bytes_per_element: float = 2.0,
                           block_resident: bool = False, cross_loop_parallel: bool = False) -> dict:
    """Minimum DRAM traffic to decode one token at batch 1.

    ``block_resident``: the looped block's weights stay in on-chip memory (SRAM,
    L2) across loops, so they are not re-read: realistic for kilobyte models on a
    microcontroller, not for a billion-parameter model on a GPU.
    ``cross_loop_parallel``: loops of consecutive tokens run in one pass (Parallel
    Loop Transformer), so the block's weights are read once per step, not once
    per loop. Embedding lookup reads one row; the LM head reads the full matrix.
    """
    counts = param_count(c)
    block_reads = 0 if block_resident else (1 if cross_loop_parallel else c.loops)
    weights = (counts["prelude"] + counts["coda"] + counts["final_norm"] + c.hidden
               + (counts["lm_head"] or counts["embedding"]) + block_reads * counts["block"]) * bytes_per_param
    kv_read = kv_read_bytes(c, context, policy, kv_bytes_per_element, fused_loops=cross_loop_parallel)
    kv_write = kv_entries_per_token(c, policy) * kv_bytes_per_entry(c, kv_bytes_per_element)
    return {"weights": weights, "kv_read": kv_read, "kv_write": kv_write, "total": weights + kv_read + kv_write}


def decode_flops_per_token(c: LoopedConfig, context: int) -> float:
    """About 2 FLOPs per weight touched plus attention (QKᵀ and AV) per layer application."""
    counts = param_count(c)
    matmul = 2 * (c.prelude * layer_params(c) + c.loops * counts["block"] + c.coda * layer_params(c)
                  + (counts["lm_head"] or counts["embedding"]))
    attention = 4 * context * c.heads * c.head_dim * c.effective_depth
    return matmul + attention


@dataclass(frozen=True)
class Device:
    name: str
    memory_bytes: float           # capacity usable by the model process (state the reserve separately)
    bandwidth: float              # bytes/s you assume is sustainable (state where the number came from)
    peak_flops: float | None = None


# NVIDIA lists 8 GB shared LPDDR5 and 102 GB/s for the Orin Nano 8GB in its Super configuration
# (68 GB/s before). Peak bandwidth is a ceiling; measure the sustained value before trusting a bound.
ORIN_NANO_8GB_SUPER = Device("Jetson Orin Nano 8GB (Super), peak", 8e9, 102e9)


def lower_bound_seconds(bytes_moved: float, device: Device, flops: float = 0.0) -> float:
    """max(bytes / bandwidth, flops / peak) for one step: a floor, not a prediction."""
    t = bytes_moved / device.bandwidth
    if device.peak_flops:
        t = max(t, flops / device.peak_flops)
    return t


def fits(device: Device, reserve_bytes: float, weights: float, kv: float, workspace: float = 0.0) -> tuple[bool, float]:
    """Capacity check: returns (fits, margin_bytes). The reserve covers the OS, desktop and runtime."""
    margin = device.memory_bytes - reserve_bytes - weights - kv - workspace
    return margin >= 0, margin


OURO_1_4B_CONFIG = {  # config.json of ByteDance/Ouro-1.4B, revision 574fa66cb8bf5abdc979642d01cf2b79b16bfab1
    "hidden_size": 2048, "intermediate_size": 5632, "num_attention_heads": 16, "num_key_value_heads": 16,
    "head_dim": 128, "vocab_size": 49152, "num_hidden_layers": 24, "total_ut_steps": 4,
    "tie_word_embeddings": False}
# From modeling_ouro.py at the same revision: four RMSNorms per decoder layer (sandwich norm) and an
# exit gate nn.Linear(hidden, 1). With these, param_count matches the safetensors metadata exactly.
OURO_1_4B = LoopedConfig.from_hf_config(OURO_1_4B_CONFIG, norms_per_layer=4, extra_params=2048 + 1)
OURO_1_4B_PUBLISHED_PARAMS = 1_434_652_673   # Hugging Face safetensors metadata, BF16
