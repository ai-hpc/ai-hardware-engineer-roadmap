"""A tiny looped transformer block in pure Python (standard library only).

One pre-norm block (multi-head causal self-attention + MLP, residual), applied
``loops`` times with optional input injection (add the embedded input to the
state before every loop) and optional normalization at the loop boundary (as the
released Ouro models do). Small enough to read in one sitting and to check
against the float32 C version in firmware/looped_block.c.

What the tests establish:
* looping a block R times is exactly an R-layer stack with tied weights;
* a per-loop KV cache gives exactly the full-sequence result when decoding
  token by token; sharing the first loop's cache does not (it is an approximation);
* a contractive block converges to a fixed point, so a residual threshold can
  stop early.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

Vector = list[float]


@dataclass
class BlockParams:
    d: int
    heads: int
    ff: int
    wq: list[Vector]
    wk: list[Vector]
    wv: list[Vector]
    wo: list[Vector]
    w1: list[Vector]       # ff x d
    w2: list[Vector]       # d x ff
    g_attn: Vector
    g_mlp: Vector
    g_loop: Vector         # loop-boundary RMSNorm gain

    @property
    def head_dim(self) -> int:
        return self.d // self.heads

    def count(self) -> int:
        return 4 * self.d * self.d + 2 * self.d * self.ff + 3 * self.d


def random_block(d: int = 16, heads: int = 2, ff: int = 32, seed: int = 0, scale: float = 1.0) -> BlockParams:
    """Random weights with variance scale/fan_in. Smaller ``scale`` makes the block more contractive."""
    if d % heads:
        raise ValueError("d must be divisible by heads")
    rng = random.Random(seed)

    def mat(rows, cols):
        s = math.sqrt(scale / cols)
        return [[rng.gauss(0.0, s) for _ in range(cols)] for _ in range(rows)]
    return BlockParams(d, heads, ff, mat(d, d), mat(d, d), mat(d, d), mat(d, d), mat(ff, d), mat(d, ff),
                       [1.0] * d, [1.0] * d, [1.0] * d)


def matvec(w: list[Vector], x: Vector) -> Vector:
    return [sum(wi * xi for wi, xi in zip(row, x)) for row in w]


def rmsnorm(x: Vector, gain: Vector, eps: float = 1e-6) -> Vector:
    inv = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [v * inv * g for v, g in zip(x, gain)]


def silu(v: float) -> float:
    return v / (1.0 + math.exp(-v))


def attend(q: Vector, keys: list[Vector], values: list[Vector], heads: int) -> Vector:
    """Multi-head softmax attention of one query over the given keys/values (all already projected)."""
    hd = len(q) // heads
    out = [0.0] * len(q)
    for h in range(heads):
        sl = slice(h * hd, (h + 1) * hd)
        scores = [sum(a * b for a, b in zip(q[sl], k[sl])) / math.sqrt(hd) for k in keys]
        m = max(scores)
        weights = [math.exp(s - m) for s in scores]
        total = sum(weights)
        for w, v in zip(weights, values):
            for i, vi in enumerate(v[sl]):
                out[h * hd + i] += w * vi / total
    return out


def block_forward(p: BlockParams, xs: list[Vector], cache=None) -> list[Vector]:
    """Apply the block causally to positions xs. ``cache`` (keys, values) holds earlier positions."""
    keys, values = (list(cache[0]), list(cache[1])) if cache else ([], [])
    out = []
    for x in xs:
        h = rmsnorm(x, p.g_attn)
        q, k, v = matvec(p.wq, h), matvec(p.wk, h), matvec(p.wv, h)
        keys.append(k)
        values.append(v)
        a = matvec(p.wo, attend(q, keys, values, p.heads))
        x = [xi + ai for xi, ai in zip(x, a)]
        hidden = [silu(t) for t in matvec(p.w1, rmsnorm(x, p.g_mlp))]
        out.append([xi + mi for xi, mi in zip(x, matvec(p.w2, hidden))])
    if cache is not None:
        cache[0][:] = keys
        cache[1][:] = values
    return out


def _loop_input(p: BlockParams, state: list[Vector], embedded: list[Vector], inject: bool, loop_norm: bool):
    if inject:
        state = [[s + e for s, e in zip(sv, ev)] for sv, ev in zip(state, embedded)]
    if loop_norm:
        state = [rmsnorm(s, p.g_loop) for s in state]
    return state


def looped_forward(p: BlockParams, embedded: list[Vector], loops: int, inject: bool = True,
                   loop_norm: bool = False, tol: float | None = None) -> tuple[list[Vector], list[float]]:
    """Run the block ``loops`` times over a whole sequence.

    Returns the final states and the relative change per loop
    ||h_k - h_{k-1}|| / ||h_{k-1}||. With ``tol``, stops early once the change
    falls below it (the simplest adaptive-depth rule).
    """
    if loops < 1:
        raise ValueError("loops must be >= 1")
    state = [list(e) for e in embedded]
    residuals = []
    for _ in range(loops):
        new = block_forward(p, _loop_input(p, state, embedded, inject, loop_norm))
        num = math.sqrt(sum((a - b) ** 2 for nv, ov in zip(new, state) for a, b in zip(nv, ov)))
        den = math.sqrt(sum(b * b for ov in state for b in ov)) or 1.0
        residuals.append(num / den)
        state = new
        if tol is not None and residuals[-1] < tol:
            break
    return state, residuals


def unrolled_forward(stack: list[BlockParams], embedded: list[Vector], inject: bool = True,
                     loop_norm: bool = False) -> list[Vector]:
    """A plain stack of layers; with ``stack = [p] * R`` it must equal looped_forward(p, ..., R)."""
    state = [list(e) for e in embedded]
    for p in stack:
        state = block_forward(p, _loop_input(p, state, embedded, inject, loop_norm))
    return state


class LoopedDecoder:
    """Token-by-token decoding with a KV cache.

    ``per_loop``: each loop keeps its own keys/values (as Ouro's reference code
    does: cache index = loop * layers + layer). Exactly matches looped_forward.
    ``shared_first``: every loop attends to the *first* loop's cache for earlier
    tokens (MoR's recursive KV sharing; PLT shares first-loop KV). Saves memory,
    changes the function.
    """

    def __init__(self, p: BlockParams, loops: int, policy: str = "per_loop", inject: bool = True,
                 loop_norm: bool = False):
        if policy not in ("per_loop", "shared_first"):
            raise ValueError(policy)
        self.p, self.loops, self.policy, self.inject, self.loop_norm = p, loops, policy, inject, loop_norm
        self.caches = [([], []) for _ in range(loops if policy == "per_loop" else 1)]

    def step(self, embedded: Vector) -> Vector:
        state = list(embedded)
        for k in range(self.loops):
            x = _loop_input(self.p, [state], [embedded], self.inject, self.loop_norm)
            if self.policy == "per_loop" or k == 0:
                cache = self.caches[k if self.policy == "per_loop" else 0]
                state = block_forward(self.p, x, cache)[0]
            else:                                      # read the shared cache, do not extend it
                shared = self.caches[0]
                scratch = (list(shared[0][:-1]), list(shared[1][:-1]))   # earlier tokens, loop-1 K/V
                state = block_forward(self.p, x, scratch)[0]
        return state

    def cached_vectors(self) -> int:
        return sum(len(keys) for keys, _ in self.caches) * 2


def export_c_header(p: BlockParams, path, name: str = "looped_weights") -> None:
    """Write the weights as float32 C arrays for firmware/looped_block.c."""
    def arr(label, rows):
        flat = [v for row in rows for v in (row if isinstance(row, list) else [row])]
        body = ",\n    ".join(", ".join(f"{v:.9e}f" for v in flat[i:i + 6]) for i in range(0, len(flat), 6))
        return f"static const float {label}[{len(flat)}] = {{\n    {body}\n}};\n"
    text = [f"/* Generated by tiny_looped.export_c_header: d={p.d} heads={p.heads} ff={p.ff}. */\n",
            f"#define LB_D {p.d}\n#define LB_HEADS {p.heads}\n#define LB_FF {p.ff}\n"]
    for label in ("wq", "wk", "wv", "wo", "w1", "w2", "g_attn", "g_mlp", "g_loop"):
        text.append(arr(f"{name}_{label}", getattr(p, label)))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("".join(text))
