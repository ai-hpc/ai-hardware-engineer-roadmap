"""Error-state (multiplicative) Kalman filter for attitude and gyro bias (standard library only).

Nominal state: q (unit quaternion, wxyz, body→world) and gyro bias b_g (rad/s).
Error state δx = [δθ, δb_g] with the *local* convention q_true = q ⊗ Exp(δθ);
P is 6×6 and never contains a quaternion, so it stays well conditioned.

Propagation with ω = ω_m - b_g over dt (Solà, arXiv:1711.02508, local error),
where ω_m is the average of the previous and current gyro samples (trapezoidal
rule; ``trapezoid=False`` uses the current sample only, which Lecture 06 shows
to be badly overconfident when the samples are instantaneous rates):
    q ← q ⊗ Exp(ω dt)
    F = [[Exp(ω dt)ᵀ, -I dt], [0, I]],   Q = diag(σ_g² dt I, σ_bw² dt I)

Accelerometer update for a z-up world, sensor reporting specific force
(+g along body z when level and still):
    h(q) = R(q)ᵀ [0, 0, g]
    R_true = R Exp(δθ) ≈ R (I + [δθ]×)  ⇒  h_true ≈ h + [h]× δθ,  so H = [[h]×, 0]
Injection q ← q ⊗ Exp(δθ̂), b_g ← b_g + δb̂, then reset P ← G P Gᵀ with
G = blockdiag(I - [δθ̂/2]×, I). Gravity carries no yaw information, so the yaw
variance grows without bound unless a heading sensor is added.

On a vehicle the accelerometer also measures the vehicle's own acceleration, and
a horizontal acceleration changes |a| only at second order, so the norm gate
cannot see it. Pass that part as ``linear`` (for a ground robot, WheelAcceleration
gives (dv/dt, v·ω, 0) from the wheels and gyro); Lecture 06 measures what
happens without it.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from consistency import gate
from kf_linear import UpdateResult, joseph_update
from kfmath import Matrix, add, all_finite, inv_spd, matmul, symmetrize, transpose
from quat import Quat, q_from_rotvec, q_mul, q_normalize, q_to_rotmat, rotvec_to_rotmat, skew


@dataclass(frozen=True)
class AttitudeParams:
    gyro_density: float = 1.7e-4     # rad/s/sqrt(Hz)
    bias_rw: float = 1.0e-4          # rad/s^2/sqrt(Hz), tuned above the 2e-5 truth
    accel_sigma: float = 0.03        # m/s^2 per sample (2e-3/sqrt(0.005) ≈ 0.028)
    gravity: float = 9.81
    accel_gate: float = 0.5          # reject when | |a| - g | exceeds this (m/s^2)
    gate_probability: float = 0.999
    trapezoid: bool = True           # integrate the average of consecutive gyro samples


def _block(a: Matrix, b: Matrix, c: Matrix, d: Matrix) -> Matrix:
    return [ra + rb for ra, rb in zip(a, b)] + [rc + rd for rc, rd in zip(c, d)]


I3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
Z3 = [[0.0] * 3 for _ in range(3)]


class AttitudeESKF:
    def __init__(self, params: AttitudeParams, q0: Quat = (1.0, 0.0, 0.0, 0.0),
                 b0=(0.0, 0.0, 0.0), p0: Matrix | None = None):
        self.params = params
        self.q = q_normalize(q0)
        self.b = list(b0)
        if p0 is None:
            p0 = [[0.0] * 6 for _ in range(6)]
            for i in range(3):
                p0[i][i] = 0.05 ** 2          # rad^2
                p0[i + 3][i + 3] = 0.02 ** 2  # (rad/s)^2
        self.P = [list(r) for r in p0]
        self.nis_gate = gate(3, params.gate_probability)
        self.last_gyro = None

    def predict(self, gyro, dt: float) -> None:
        if not (all_finite(gyro) and math.isfinite(dt) and dt > 0):
            raise ValueError("non-finite gyro or dt")
        rate = list(gyro)
        if self.params.trapezoid and self.last_gyro is not None:
            rate = [0.5 * (self.last_gyro[i] + gyro[i]) for i in range(3)]
        self.last_gyro = list(gyro)
        w = [rate[i] - self.b[i] for i in range(3)]
        phi = [w[i] * dt for i in range(3)]
        self.q = q_normalize(q_mul(self.q, q_from_rotvec(phi)))
        f = _block(transpose(rotvec_to_rotmat(phi)), [[-dt if i == j else 0.0 for j in range(3)] for i in range(3)], Z3, I3)
        p = self.params
        q = [[0.0] * 6 for _ in range(6)]
        for i in range(3):
            q[i][i] = p.gyro_density ** 2 * dt
            q[i + 3][i + 3] = p.bias_rw ** 2 * dt
        self.P = symmetrize(add(matmul(matmul(f, self.P), transpose(f)), q))

    def predicted_specific_force(self) -> list[float]:
        r = q_to_rotmat(self.q)
        g = self.params.gravity
        return [r[2][0] * g, r[2][1] * g, r[2][2] * g]      # Rᵀ [0, 0, g]

    def update_accel(self, acc, linear=(0.0, 0.0, 0.0)) -> UpdateResult:
        """``linear``: body-frame specific force from the vehicle's own acceleration, removed before the gates."""
        if not (all_finite(acc) and all_finite(linear)):
            return UpdateResult(False, math.nan, "non_finite")
        acc = [acc[i] - linear[i] for i in range(3)]
        norm = math.sqrt(sum(a * a for a in acc))
        if abs(norm - self.params.gravity) > self.params.accel_gate:
            return UpdateResult(False, math.nan, "dynamic")
        h = self.predicted_specific_force()
        y = [acc[i] - h[i] for i in range(3)]
        hm = [row + [0.0, 0.0, 0.0] for row in skew(h)]                   # H = [[h]x, 0]
        r = [[self.params.accel_sigma ** 2 if i == j else 0.0 for j in range(3)] for i in range(3)]
        s = add(matmul(matmul(hm, self.P), transpose(hm)), r)
        s_inv = inv_spd(s)
        nis = sum(y[i] * sum(s_inv[i][j] * y[j] for j in range(3)) for i in range(3))
        if nis > self.nis_gate:
            return UpdateResult(False, nis, "gated", tuple(y))
        k = matmul(matmul(self.P, transpose(hm)), s_inv)
        dx = [sum(k[i][j] * y[j] for j in range(3)) for i in range(6)]
        self.q = q_normalize(q_mul(self.q, q_from_rotvec(dx[:3])))
        self.b = [self.b[i] + dx[3 + i] for i in range(3)]
        p_new = joseph_update(self.P, k, hm, r)
        half = [[-v for v in row] for row in skew([0.5 * d for d in dx[:3]])]
        g_reset = _block([[I3[i][j] + half[i][j] for j in range(3)] for i in range(3)], Z3, Z3, I3)
        self.P = symmetrize(matmul(matmul(g_reset, p_new), transpose(g_reset)))
        return UpdateResult(True, nis, "ok", tuple(y))

    def world_axis_variance(self, axis: int) -> float:
        """Variance of the attitude error about a *world* axis (2 = yaw)."""
        r = q_to_rotmat(self.q)                     # local error δθ_world = R δθ
        row = r[axis]
        return sum(row[i] * sum(self.P[i][j] * row[j] for j in range(3)) for i in range(3))


class WheelAcceleration:
    """Body-frame specific force from a ground robot's own motion: (dv/dt, v·ω, 0).

    v comes from the wheel encoders and is differenced over ``window`` samples: a
    one-sample difference of encoder speeds at 200 Hz is mostly noise (about
    0.3 m/s² for the course's encoders). ω is the bias-corrected gyro z rate.
    Assumes level ground and an IMU near the axle centre.
    """

    def __init__(self, radius: float, window: int = 10):
        self.radius = radius
        self.speeds = deque(maxlen=window + 1)
        self.dts = deque(maxlen=window)

    def update(self, wheel_l: float, wheel_r: float, dt: float, yaw_rate: float) -> tuple[float, float, float]:
        v = self.radius * 0.5 * (wheel_l + wheel_r)
        self.speeds.append(v)
        self.dts.append(dt)
        span = sum(self.dts) if len(self.speeds) == self.speeds.maxlen else 0.0
        a_x = (self.speeds[-1] - self.speeds[0]) / span if span > 0 else 0.0
        return (a_x, v * yaw_rate, 0.0)
