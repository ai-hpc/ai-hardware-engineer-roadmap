"""A looped layer that *is* an iterative algorithm: one linear self-attention step = one GD step.

In-context least squares: N training tokens (x_i, y_i) and one query x_q. Gradient
descent on L(w) = 1/(2N) Σ (wᵀx_i - y_i)² from w_0 = 0 with step η:

    w_{k+1} = w_k + (η/N) Σ_i r_i^(k) x_i,     r_i^(k) = y_i - w_kᵀ x_i

Keep the residual r_j in each training token's y-channel and s = -w_kᵀ x_q in the
query's y-channel. Then *one* linear self-attention layer (keys and queries are
the x-parts, values are the y-channel, keys restricted to training tokens, scaled
by -η/N, added residually) performs exactly

    y_j ← y_j - (η/N) Σ_i y_i (x_iᵀ x_j)      for every token j,

which is one GD step for all tokens at once (von Oswald et al., arXiv:2212.07677).
Applying the same layer K times (a looped transformer with tied weights) is K
steps of GD; a stack of K *different* layers can implement a step-size schedule.
Standard library only.
"""
from __future__ import annotations

import math
import random


def make_regression(n: int = 16, d: int = 4, seed: int = 0, noise: float = 0.1):
    rng = random.Random(seed)
    w = [rng.gauss(0, 1) for _ in range(d)]
    xs = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)]
    ys = [sum(a * b for a, b in zip(w, x)) + rng.gauss(0, noise) for x in xs]
    xq = [rng.gauss(0, 1) for _ in range(d)]
    return xs, ys, xq, w


def dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


def gd_predictions(xs, ys, xq, steps) -> list[float]:
    """Prediction w_kᵀ x_q after each step; ``steps`` is a list of step sizes (one per iteration)."""
    n, d = len(xs), len(xs[0])
    w, out = [0.0] * d, []
    for eta in steps:
        residual = [y - dot(w, x) for x, y in zip(xs, ys)]
        w = [w[j] + eta / n * sum(r * x[j] for r, x in zip(residual, xs)) for j in range(d)]
        out.append(dot(w, xq))
    return out


def lsa_layer(xs, y_channel, xq, s, eta):
    """One linear self-attention layer on tokens [(x_i, y_i)] + [(x_q, s)] (query excluded from keys)."""
    n = len(xs)
    new_y = [yj - eta / n * sum(yi * dot(xi, xj) for xi, yi in zip(xs, y_channel)) for xj, yj in zip(xs, y_channel)]
    new_s = s - eta / n * sum(yi * dot(xi, xq) for xi, yi in zip(xs, y_channel))
    return new_y, new_s


def looped_lsa_predictions(xs, ys, xq, steps) -> list[float]:
    """Apply LSA layers with the given step sizes; prediction after each layer is -s."""
    y_channel, s, out = list(ys), 0.0, []
    for eta in steps:
        y_channel, s = lsa_layer(xs, y_channel, xq, s, eta)
        out.append(-s)
    return out


def solve(a, b):
    """Gaussian elimination with partial pivoting (small dense systems)."""
    n = len(b)
    m = [list(map(float, row)) + [float(v)] for row, v in zip(a, b)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-15:
            raise ValueError("singular system")
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            m[r] = [x - f * y for x, y in zip(m[r], m[col])]
    x = [0.0] * n
    for r in reversed(range(n)):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x


def least_squares_prediction(xs, ys, xq) -> float:
    d = len(xs[0])
    gram = [[sum(x[i] * x[j] for x in xs) for j in range(d)] for i in range(d)]
    rhs = [sum(x[i] * y for x, y in zip(xs, ys)) for i in range(d)]
    return dot(solve(gram, rhs), xq)


def max_stable_step(xs, iterations: int = 200) -> float:
    """2 / λ_max(XᵀX / N) by power iteration: larger steps make GD (and the loop) diverge."""
    n, d = len(xs), len(xs[0])
    v = [1.0] * d
    lam = 0.0
    for _ in range(iterations):
        u = [sum(x[i] * dot(x, v) for x in xs) / n for i in range(d)]
        lam = math.sqrt(dot(u, u))
        v = [ui / lam for ui in u]
    return 2.0 / lam
