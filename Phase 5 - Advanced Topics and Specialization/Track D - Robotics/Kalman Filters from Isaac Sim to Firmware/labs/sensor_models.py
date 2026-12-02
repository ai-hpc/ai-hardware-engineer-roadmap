"""Sensor error models and Allan deviation (standard library only).

Units follow the Kalibr / IEEE convention. A white-noise *density* N has units
of (sensor unit)/sqrt(Hz); sampled at period dt, one sample has standard
deviation N / sqrt(dt). A bias random walk with density K changes the bias by a
zero-mean step with standard deviation K * sqrt(dt) each sample.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass


def discrete_sigma(density: float, dt: float) -> float:
    """Per-sample standard deviation of white noise with the given density."""
    if dt <= 0:
        raise ValueError("dt must be positive")
    return density / math.sqrt(dt)


def bias_step_sigma(random_walk: float, dt: float) -> float:
    """Per-sample standard deviation of the bias increment."""
    if dt <= 0:
        raise ValueError("dt must be positive")
    return random_walk * math.sqrt(dt)


@dataclass(frozen=True)
class AxisNoise:
    density: float          # white noise density, unit/sqrt(Hz)
    random_walk: float      # bias random walk density, unit/s/sqrt(Hz)
    initial_bias: float = 0.0


def simulate_axis(true_values: list[float], dt: float, noise: AxisNoise,
                  rng: random.Random) -> tuple[list[float], list[float]]:
    """Measured = true + bias + white noise; the bias performs a random walk."""
    sigma_w = discrete_sigma(noise.density, dt)
    sigma_b = bias_step_sigma(noise.random_walk, dt)
    bias = noise.initial_bias
    measured, biases = [], []
    for value in true_values:
        measured.append(value + bias + rng.gauss(0.0, sigma_w))
        biases.append(bias)
        bias += rng.gauss(0.0, sigma_b)
    return measured, biases


def allan_deviation(rates: list[float], dt: float, cluster_sizes: list[int]) -> list[tuple[float, float]]:
    """Overlapping Allan deviation of a rate signal (e.g. gyro rad/s).

    θ_k is the integrated signal (θ_0 = 0). For cluster size m and τ = m dt:
    AVAR(τ) = Σ_k (θ_{k+2m} - 2θ_{k+m} + θ_k)² / (2 τ² (L - 2m + 1)).
    For white noise of density N, ADEV(τ) = N / sqrt(τ) (slope -1/2).
    For a bias random walk of density K, ADEV(τ) = K sqrt(τ / 3) (slope +1/2).
    """
    length = len(rates)
    theta = [0.0]
    for rate in rates:
        theta.append(theta[-1] + rate * dt)
    out = []
    for m in cluster_sizes:
        if m < 1 or 2 * m > length:
            raise ValueError(f"cluster size {m} invalid for {length} samples")
        tau = m * dt
        count = length - 2 * m + 1
        total = 0.0
        for k in range(count):
            d = theta[k + 2 * m] - 2.0 * theta[k + m] + theta[k]
            total += d * d
        out.append((tau, math.sqrt(total / (2.0 * tau * tau * count))))
    return out


def log_spaced_clusters(length: int, points: int = 20) -> list[int]:
    top = length // 2
    values = sorted({max(1, int(round(10 ** (i * math.log10(top) / (points - 1))))) for i in range(points)})
    return [m for m in values if 2 * m <= length]


def white_noise_density_from_adev(adev: list[tuple[float, float]], tau: float = 1.0) -> float:
    """Read N off the -1/2 slope region: N = ADEV(τ) * sqrt(τ) at the τ closest to the given one."""
    best = min(adev, key=lambda item: abs(math.log(item[0] / tau)))
    return best[1] * math.sqrt(best[0])


def encoder_speeds(wheel_angles: list[float], ticks_per_rev: int, radius: float, dt: float) -> list[float]:
    """Wheel surface speed from quantized encoder counts (differences of floor(ticks)).

    Each speed has quantization error, but the errors telescope: summing the
    speeds recovers the distance to within one tick, which is why encoder
    odometry has bounded quantization error over distance and is not white noise.
    """
    counts = [math.floor(angle * ticks_per_rev / (2.0 * math.pi)) for angle in wheel_angles]
    metres_per_tick = 2.0 * math.pi * radius / ticks_per_rev
    return [(counts[i] - counts[i - 1]) * metres_per_tick / dt for i in range(1, len(counts))]
