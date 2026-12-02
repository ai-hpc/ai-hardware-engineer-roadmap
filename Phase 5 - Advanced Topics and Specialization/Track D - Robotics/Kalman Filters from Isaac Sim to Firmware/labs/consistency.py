"""Filter consistency statistics: NEES, NIS and chi-square bounds (standard library only).

A consistent filter's errors match its own covariance. For an n-dimensional
Gaussian error e with covariance P, NEES = eᵀ P⁻¹ e is chi-square with n degrees
of freedom. Averaging NEES over M independent Monte Carlo runs at one time step
gives M·mean ~ chi2(M·n), so the two-sided band for the average is
[chi2_ppf(α/2, Mn)/M, chi2_ppf(1-α/2, Mn)/M].
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from kfmath import Matrix, Vector, quad_inv


def nees(error: Vector, cov: Matrix) -> float:
    return quad_inv(error, cov)


def nis(innovation: Vector, s: Matrix) -> float:
    return quad_inv(innovation, s)


def _gamma_series(a: float, x: float) -> float:
    term = total = 1.0 / a
    ap = a
    for _ in range(10_000):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) < abs(total) * 1e-16:
            break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gamma_continued_fraction(a: float, x: float) -> float:
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10_000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def regularized_gamma_p(a: float, x: float) -> float:
    """P(a, x), the regularized lower incomplete gamma function."""
    if a <= 0.0:
        raise ValueError("a must be positive")
    if x <= 0.0:
        return 0.0
    if x < a + 1.0:
        return _gamma_series(a, x)
    return 1.0 - _gamma_continued_fraction(a, x)


def chi2_cdf(x: float, dof: int) -> float:
    return regularized_gamma_p(dof / 2.0, x / 2.0)


def chi2_ppf(p: float, dof: int) -> float:
    """Inverse chi-square CDF by bisection (monotone, so it always converges)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    if dof < 1:
        raise ValueError("dof must be >= 1")
    lo, hi = 0.0, float(dof)
    while chi2_cdf(hi, dof) < p:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if chi2_cdf(mid, dof) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


def averaged_band(dof: int, runs: int, alpha: float = 0.01) -> tuple[float, float]:
    """Two-sided band for the M-run average of a chi-square(dof) statistic."""
    total = dof * runs
    return chi2_ppf(alpha / 2.0, total) / runs, chi2_ppf(1.0 - alpha / 2.0, total) / runs


def gate(dof: int, probability: float = 0.997) -> float:
    """Innovation gate: reject a measurement whose NIS exceeds this value."""
    return chi2_ppf(probability, dof)


class NisMonitor:
    """Run-time health check without ground truth: the mean NIS of the last ``window`` updates.

    For a consistent filter with white innovations, window * mean ~ chi2(window * dof),
    which gives the band. ``status`` is "warming_up", "ok", "high" (innovations larger
    than the filter expects: a fault or an overconfident model) or "low" (too
    conservative). Gated measurements still count: a sensor that is always
    rejected is a fault, not a quiet one.
    """

    def __init__(self, dof: int, window: int = 200, alpha: float = 1e-3):
        from collections import deque
        self.window, self.values = window, deque(maxlen=window)
        self.band = averaged_band(dof, window, alpha)   # same algebra as M-run averaging

    def add(self, nis: float) -> str:
        if math.isfinite(nis):
            self.values.append(nis)
        return self.status

    @property
    def mean(self) -> float:
        return sum(self.values) / len(self.values) if self.values else math.nan

    @property
    def status(self) -> str:
        if len(self.values) < self.window:
            return "warming_up"
        if self.mean > self.band[1]:
            return "high"
        return "low" if self.mean < self.band[0] else "ok"


def fraction_inside(values: list[float], band: tuple[float, float]) -> float:
    lo, hi = band
    return sum(lo <= v <= hi for v in values) / len(values)


@dataclass(frozen=True)
class ConstantVelocity1D:
    """x = [position, velocity]; white-noise acceleration, position measurements.

    The truth is simulated with exactly the filter's discrete model, so with the
    true q and r the filter is consistent by construction. This is the strict
    reference case for testing NEES/NIS machinery.
    """

    dt: float = 0.1
    q: float = 0.5          # continuous white-acceleration PSD, (m/s^2)^2/Hz
    r: float = 0.25         # position measurement variance, m^2

    def f(self) -> Matrix:
        return [[1.0, self.dt], [0.0, 1.0]]

    def q_matrix(self, q: float | None = None) -> Matrix:
        q = self.q if q is None else q
        dt = self.dt
        return [[q * dt ** 3 / 3.0, q * dt ** 2 / 2.0], [q * dt ** 2 / 2.0, q * dt]]


def run_cv_monte_carlo(model: ConstantVelocity1D, runs: int, steps: int, seed: int,
                       q_scale: float = 1.0) -> tuple[list[float], list[float]]:
    """Return per-step ensemble-averaged NEES (2 dof) and NIS (1 dof).

    ``q_scale`` multiplies the filter's process noise only, so values other than
    1.0 produce a deliberately mis-tuned filter.
    """
    from kf_linear import KalmanFilter  # local import keeps module import order simple

    rng = random.Random(seed)
    q_true = model.q_matrix()
    q_filter = model.q_matrix(model.q * q_scale)
    chol_q = _chol2(q_true)
    nees_sum = [0.0] * steps
    nis_sum = [0.0] * steps
    p0 = [[1.0, 0.0], [0.0, 1.0]]
    for _ in range(runs):
        truth = [rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)]
        kf = KalmanFilter([0.0, 0.0], p0)
        for k in range(steps):
            w = [rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)]
            noise = [chol_q[0][0] * w[0], chol_q[1][0] * w[0] + chol_q[1][1] * w[1]]
            truth = [truth[0] + model.dt * truth[1] + noise[0], truth[1] + noise[1]]
            kf.predict(model.f(), q_filter)
            z = [truth[0] + rng.gauss(0.0, math.sqrt(model.r))]
            result = kf.update(z, [[1.0, 0.0]], [[model.r]])
            nis_sum[k] += result.nis
            nees_sum[k] += nees([truth[0] - kf.x[0], truth[1] - kf.x[1]], kf.P)
    return [v / runs for v in nees_sum], [v / runs for v in nis_sum]


def _chol2(a: Matrix) -> Matrix:
    l00 = math.sqrt(a[0][0])
    l10 = a[1][0] / l00
    l11 = math.sqrt(a[1][1] - l10 * l10)
    return [[l00, 0.0], [l10, l11]]
