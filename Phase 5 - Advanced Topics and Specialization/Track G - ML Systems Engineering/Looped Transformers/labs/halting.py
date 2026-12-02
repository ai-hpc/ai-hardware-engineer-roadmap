"""Exit (halting) distributions for adaptive-depth looped models. Standard library only.

A per-loop gate gives λ_t = P(exit at t | not exited before). The exit
distribution is p_t = λ_t Π_{j<t} (1 - λ_j), with the last loop taking whatever
probability remains, so Σ p_t = 1. This is the computation in Ouro's reference
code (modeling_ouro.py) and in PonderNet.

Training objectives weight per-loop losses L_t by p_t. Ouro adds an entropy
bonus: minimize Σ p_t L_t - β H(p). Its minimizer has a closed form, the
Boltzmann distribution p* ∝ exp(-L_t / β): β → 0 puts all mass on the best loop,
β → ∞ spreads it uniformly (equivalently, a KL penalty to a uniform prior).
PonderNet instead penalizes KL(p ‖ truncated geometric prior).
"""
from __future__ import annotations

import math


def exit_distribution(lambdas: list[float]) -> list[float]:
    if not lambdas or not all(0.0 <= lam <= 1.0 for lam in lambdas):
        raise ValueError("lambdas must be probabilities")
    remaining, out = 1.0, []
    for i, lam in enumerate(lambdas):
        if i == len(lambdas) - 1:
            out.append(remaining)
        else:
            out.append(lam * remaining)
            remaining *= 1.0 - lam
    return out


def expected_loops(p: list[float]) -> float:
    return sum((i + 1) * pi for i, pi in enumerate(p))


def threshold_exit(p: list[float], q: float) -> int:
    """Index of the first loop whose cumulative exit probability reaches q (Ouro's inference rule).

    With q = 1.0 (Ouro's default config value) this is usually the last loop. Note
    that the reference implementation *computes every loop* and then selects one;
    saving compute requires actually stopping, which batched serving makes hard.
    """
    cdf = 0.0
    for i, pi in enumerate(p):
        cdf += pi
        if cdf >= q:
            return i
    return len(p) - 1


def entropy(p: list[float]) -> float:
    return -sum(pi * math.log(pi) for pi in p if pi > 0.0)


def kl(p: list[float], prior: list[float]) -> float:
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, prior) if pi > 0.0)


def uniform(n: int) -> list[float]:
    return [1.0 / n] * n


def truncated_geometric(n: int, lam: float) -> list[float]:
    """PonderNet's prior p_k ∝ λ (1-λ)^(k-1), normalized over n loops."""
    raw = [lam * (1.0 - lam) ** k for k in range(n)]
    total = sum(raw)
    return [r / total for r in raw]


def regularized_objective(p: list[float], losses: list[float], beta: float) -> float:
    return sum(pi * li for pi, li in zip(p, losses)) - beta * entropy(p)


def optimal_exit_distribution(losses: list[float], beta: float) -> list[float]:
    """argmin_p Σ p_t L_t - β H(p) over the simplex: p* ∝ exp(-L_t / β)."""
    if beta <= 0:
        raise ValueError("beta must be positive")
    m = min(losses)
    w = [math.exp(-(loss - m) / beta) for loss in losses]
    total = sum(w)
    return [x / total for x in w]


def lambdas_from_distribution(p: list[float]) -> list[float]:
    """Inverse of exit_distribution: the per-loop gate values that produce p."""
    remaining, out = 1.0, []
    for i, pi in enumerate(p):
        if i == len(p) - 1:
            out.append(1.0)
        else:
            out.append(pi / remaining if remaining > 0 else 1.0)
            remaining -= pi
    return out
