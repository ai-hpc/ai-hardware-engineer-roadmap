"""Linear Kalman filter done carefully, plus the classic tilt filter (standard library only).

``KalmanFilter.update`` uses the Joseph form, symmetrizes P, gates on the
normalized innovation squared (NIS), and leaves the state untouched when a
measurement is rejected or not finite. ``TiltKF`` is the two-state
angle-plus-gyro-bias filter that fits in any microcontroller.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from kfmath import (Matrix, Vector, add, all_finite, eye, inv_spd, matmul, matvec, sub,
                    symmetrize, transpose, vadd, vsub)


@dataclass(frozen=True)
class UpdateResult:
    accepted: bool
    nis: float
    reason: str = "ok"
    innovation: tuple[float, ...] = ()


def joseph_update(p: Matrix, k: Matrix, h: Matrix, r: Matrix) -> Matrix:
    """P+ = (I - K H) P (I - K H)ᵀ + K R Kᵀ. Valid for any gain K, stays PSD."""
    i_kh = sub(eye(len(p)), matmul(k, h))
    return symmetrize(add(matmul(matmul(i_kh, p), transpose(i_kh)), matmul(matmul(k, r), transpose(k))))


def simple_update(p: Matrix, k: Matrix, h: Matrix) -> Matrix:
    """P+ = (I - K H) P. Correct only for the optimal gain, and not symmetric in floating point."""
    return matmul(sub(eye(len(p)), matmul(k, h)), p)


class KalmanFilter:
    def __init__(self, x0: Vector, p0: Matrix):
        self.x = [float(v) for v in x0]
        self.P = [list(map(float, row)) for row in p0]

    def predict(self, f: Matrix, q: Matrix, b: Matrix | None = None, u: Vector | None = None) -> None:
        x = matvec(f, self.x)
        if b is not None and u is not None:
            x = vadd(x, matvec(b, u))
        self.x = x
        self.P = symmetrize(add(matmul(matmul(f, self.P), transpose(f)), q))

    def innovation(self, z: Vector, h: Matrix, r: Matrix) -> tuple[Vector, Matrix]:
        y = vsub(z, matvec(h, self.x))
        s = add(matmul(matmul(h, self.P), transpose(h)), r)
        return y, s

    def update(self, z: Vector, h: Matrix, r: Matrix, gate: float | None = None,
               joseph: bool = True) -> UpdateResult:
        if not all_finite(z):
            return UpdateResult(False, math.nan, "non_finite")
        y, s = self.innovation(z, h, r)
        s_inv = inv_spd(s)
        nis = sum(y[i] * sum(s_inv[i][j] * y[j] for j in range(len(y))) for i in range(len(y)))
        if gate is not None and nis > gate:
            return UpdateResult(False, nis, "gated", tuple(y))
        k = matmul(matmul(self.P, transpose(h)), s_inv)
        self.x = vadd(self.x, matvec(k, y))
        self.P = joseph_update(self.P, k, h, r) if joseph else simple_update(self.P, k, h)
        return UpdateResult(True, nis, "ok", tuple(y))


def accel_pitch(ax: float, az: float) -> float:
    """Pitch from a static accelerometer reading of specific force.

    For a rotation by pitch θ about body y, the specific force at rest is
    R_y(θ)ᵀ [0, 0, g] = [-g sin θ, 0, g cos θ], so θ = atan2(-a_x, a_z).
    """
    return math.atan2(-ax, az)


@dataclass(frozen=True)
class TiltParams:
    """Defaults match the course's synthetic sensors (sim_log.NoiseSpec): datasheet-style values."""
    dt: float = 0.005                 # 200 Hz
    gyro_density: float = 1.7e-4      # rad/s/sqrt(Hz): angle random walk coefficient
    bias_rw: float = 2.0e-5           # rad/s^2/sqrt(Hz): gyro bias random walk
    accel_angle_sigma: float = 0.0029 # rad, per-sample std of atan2 tilt (0.028 m/s^2 / 9.81)
    trapezoid: bool = True            # integrate the average of consecutive gyro samples


class TiltKF:
    """State [θ, b]: θ_{k+1} = θ_k + (ω_m - b) dt, b_{k+1} = b_k + w_b.

    ω_m is the average of the previous and current gyro samples by default. With
    the current sample only (``trapezoid=False``) and datasheet Q, the filter is
    overconfident on fast motion: the integration error is model error that Q
    does not contain (Lecture 04).
    """

    def __init__(self, params: TiltParams, theta0: float = 0.0, p0: Matrix | None = None):
        self.params = params
        self.kf = KalmanFilter([theta0, 0.0], p0 or [[0.1, 0.0], [0.0, 0.01]])
        dt = params.dt
        self.f = [[1.0, -dt], [0.0, 1.0]]
        self.b = [[dt], [0.0]]
        self.q = [[params.gyro_density ** 2 * dt, 0.0], [0.0, params.bias_rw ** 2 * dt]]
        self.h = [[1.0, 0.0]]
        self.r = [[params.accel_angle_sigma ** 2]]
        self.last_rate = None

    def step(self, gyro_rate: float, ax: float, az: float, gate: float | None = None) -> UpdateResult:
        rate = gyro_rate
        if self.params.trapezoid and self.last_rate is not None:
            rate = 0.5 * (self.last_rate + gyro_rate)
        self.last_rate = gyro_rate
        self.kf.predict(self.f, self.q, self.b, [rate])
        return self.kf.update([accel_pitch(ax, az)], self.h, self.r, gate=gate)

    @property
    def angle(self) -> float:
        return self.kf.x[0]

    @property
    def bias(self) -> float:
        return self.kf.x[1]


class ComplementaryFilter:
    """θ ← α (θ + ω dt) + (1 - α) θ_acc with α = τ / (τ + dt). No bias estimate."""

    def __init__(self, tau: float, dt: float, theta0: float = 0.0):
        if tau <= 0 or dt <= 0:
            raise ValueError("tau and dt must be positive")
        self.alpha = tau / (tau + dt)
        self.dt = dt
        self.angle = theta0

    def step(self, gyro_rate: float, ax: float, az: float) -> float:
        self.angle = self.alpha * (self.angle + gyro_rate * self.dt) + (1.0 - self.alpha) * accel_pitch(ax, az)
        return self.angle
