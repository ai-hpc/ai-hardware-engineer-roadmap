"""15-state error-state Kalman filter for a drone: IMU + GNSS + barometer + compass (standard library only).

Nominal state: position p and velocity v in a z-up world (m, m/s), attitude q (unit quaternion, wxyz,
body→world), accelerometer bias b_a (m/s²) and gyro bias b_g (rad/s). The error state is
δx = [δp, δv, δθ, δb_a, δb_g] (15 values), with the local attitude error q_true = q ⊗ Exp(δθ), the convention
of eskf_attitude.py; P is 15×15 and never contains a quaternion.

The IMU is the filter's input, not a measurement. Each sample gives the average specific force f and angular rate
ω over the step dt (an integrating IMU: Δv/dt and Δθ/dt). With f̂ = f - b_a, ω̂ = ω - b_g:

    q ← q ⊗ Exp(ω̂ dt)          a = R(q_mid) f̂ + g          v ← v + a dt          p ← p + v dt + a dt²/2

where q_mid is the attitude half way through the step and g = (0, 0, -9.81). Because the samples are averages over
the step, the attitude turns by exactly the measured angle: no half-step lag (compare Lesson 10's planar filter,
which carried the rate as a state). The error state propagates with F = I + A dt (Solà, arXiv:1711.02508):

    δv ← δv - R [f̂]× δθ dt - R δb_a dt          δθ ← Exp(ω̂ dt)ᵀ δθ - δb_g dt          δp ← δp + δv dt

Updates (Joseph form, NIS gates at gate_probability):
    GNSS position  z = p                    GNSS velocity  z = v
    barometer      z = p_z                  magnetometer   z = R(q)ᵀ m, the known Earth field m seen in the body:
                                                           H = [h]× on δθ, as for gravity in eskf_attitude.py
A compass *heading* (tilt_compensated_heading) is also available: it is how the filter starts (drone_flight.align),
and update_heading fuses it. It levels the field with the filter's own roll and pitch, so with a steep field a tilt
error becomes a heading error about tan(inclination) times larger that the heading's R does not know about; in the
closed loop that makes the filter overconfident (Lesson 12), so the lessons fuse the field vector.

A correction is injected (q ← q ⊗ Exp(δθ̂), the rest added) and P is reset with G = blockdiag(I, I, I - [δθ̂/2]×,
I, I).
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consistency import gate  # noqa: E402
from kf_linear import UpdateResult  # noqa: E402
from kfmath import all_finite, inv_spd, symmetrize, wrap_angle  # noqa: E402
from quat import q_from_rotvec, q_mul, q_normalize, q_to_rotmat, rotvec_to_rotmat, skew  # noqa: E402

N = 15
P_, V_, TH, BA, BG = 0, 3, 6, 9, 12              # block offsets in the error state
GRAVITY = 9.81


@dataclass(frozen=True)
class InsParams:
    accel_density: float = 7.0e-4      # m/s²/√Hz, accelerometer white noise
    gyro_density: float = 5.0e-5       # rad/s/√Hz, gyro white noise
    accel_bias_walk: float = 1.0e-4    # m/s²/√s, accelerometer bias random walk
    gyro_bias_walk: float = 1.0e-5     # rad/s/√s, gyro bias random walk
    gnss_sigma_h: float = 0.5          # m, horizontal position
    gnss_sigma_v: float = 1.0          # m, vertical position
    gnss_sigma_vel: float = 0.05       # m/s, each axis
    baro_sigma: float = 0.2            # m
    heading_sigma: float = 0.03        # rad, compass heading after tilt compensation
    mag_sigma: float = 0.015           # unit field, each axis
    mag_field: tuple = (0.42261826174069944, 0.0, -0.9063077870366499)   # unit Earth field, world frame (65° dip)
    gate_probability: float = 0.999


def default_p0() -> list[list[float]]:
    """Doubt before the first measurement: 2 m, 0.5 m/s, 3° tilt and 10° heading, 0.2 m/s², 0.01 rad/s."""
    values = [4.0] * 3 + [0.25] * 3 + [math.radians(3) ** 2] * 2 + [math.radians(10) ** 2] + [0.04] * 3 + [1e-4] * 3
    return [[values[i] if i == j else 0.0 for j in range(N)] for i in range(N)]


def yaw_of_rotmat(r) -> float:
    return math.atan2(r[1][0], r[0][0])


def tilt_compensated_heading(mag_body, q, field_azimuth: float = 0.0) -> float:
    """Yaw (rad) from a magnetometer reading, levelled with the roll and pitch of attitude q.

    The field points at `field_azimuth` (rad, counterclockwise from +x) in the world's horizontal plane. Removing
    q's yaw from its rotation gives a level frame that turns with the body; the field's azimuth seen there is
    field_azimuth - yaw."""
    r = q_to_rotmat(q)
    psi = yaw_of_rotmat(r)
    c, s = math.cos(-psi), math.sin(-psi)
    m = [sum(r[i][k] * mag_body[k] for k in range(3)) for i in range(3)]       # world frame, with q's yaw
    level = (c * m[0] - s * m[1], s * m[0] + c * m[1])                           # q's yaw removed
    return wrap_angle(field_azimuth - math.atan2(level[1], level[0]))


def heading_jacobian(q) -> list[float]:
    """∂yaw/∂δθ for q_true = q ⊗ Exp(δθ): yaw = atan2(R10, R00) with R' = R (I + [δθ]×)."""
    r = q_to_rotmat(q)
    r00, r10 = r[0][0], r[1][0]
    d = r00 * r00 + r10 * r10
    # first column of R [δθ]×: R (δθ × e1) = R (0, δθz, -δθy)
    d_r00 = (0.0, -r[0][2], r[0][1])
    d_r10 = (0.0, -r[1][2], r[1][1])
    return [(r00 * d_r10[i] - r10 * d_r00[i]) / d for i in range(3)]


def magnetometer_model(q, field):
    """Predicted body-frame field h = R(q)ᵀ m and its Jacobian [h]× with respect to δθ (q_true = q ⊗ Exp(δθ))."""
    r = q_to_rotmat(q)
    h = [sum(r[k][i] * field[k] for k in range(3)) for i in range(3)]
    return h, skew(h)


def transition_rows(r, f, dtheta, dt):
    """The error-state transition F for one IMU step, by rows of (column, value): r = R(q) at the start of the step,
    f = bias-corrected specific force, dtheta = bias-corrected rotation over the step."""
    sf = skew(f)
    rf = [[sum(r[i][k] * sf[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    rot_t = rotvec_to_rotmat([-x for x in dtheta])                                  # Exp(ω dt)ᵀ
    rows = []
    for i in range(3):                                                               # δp
        rows.append([(P_ + i, 1.0), (V_ + i, dt)])
    for i in range(3):                                                               # δv
        rows.append([(V_ + i, 1.0)] + [(TH + j, -rf[i][j] * dt) for j in range(3)]
                    + [(BA + j, -r[i][j] * dt) for j in range(3)])
    for i in range(3):                                                               # δθ
        rows.append([(TH + j, rot_t[i][j]) for j in range(3)] + [(BG + i, -dt)])
    for i in range(6):                                                               # biases
        rows.append([(BA + i, 1.0)])
    return rows


class InsEskf:
    def __init__(self, params: InsParams | None = None, p=None, v=None, q=None, p0=None):
        self.params = params or InsParams()
        self.p = list(p) if p is not None else [0.0, 0.0, 0.0]
        self.v = list(v) if v is not None else [0.0, 0.0, 0.0]
        self.q = q_normalize(tuple(q)) if q is not None else (1.0, 0.0, 0.0, 0.0)
        self.ba = [0.0, 0.0, 0.0]
        self.bg = [0.0, 0.0, 0.0]
        self.P = [list(row) for row in (p0 if p0 is not None else default_p0())]
        self.gates = {m: gate(m, self.params.gate_probability) for m in (1, 3)}

    # ------------------------------------------------------------------ prediction
    def predict(self, f_meas, w_meas, dt: float) -> None:
        """Propagate with one IMU sample: average specific force f (m/s²) and rate ω (rad/s) over dt, body frame."""
        if not (math.isfinite(dt) and dt > 0 and all_finite(list(f_meas) + list(w_meas))):
            raise ValueError("invalid IMU sample")
        f = [f_meas[i] - self.ba[i] for i in range(3)]
        w = [w_meas[i] - self.bg[i] for i in range(3)]
        dtheta = [w[i] * dt for i in range(3)]
        r_old = q_to_rotmat(self.q)
        r_mid = q_to_rotmat(q_mul(self.q, q_from_rotvec([0.5 * x for x in dtheta])))
        a = [sum(r_mid[i][k] * f[k] for k in range(3)) for i in range(3)]
        a[2] -= GRAVITY
        self.p = [self.p[i] + self.v[i] * dt + 0.5 * a[i] * dt * dt for i in range(3)]
        self.v = [self.v[i] + a[i] * dt for i in range(3)]
        self.q = q_normalize(q_mul(self.q, q_from_rotvec(dtheta)))
        self.P = self._covariance(r_old, f, dtheta, dt)

    def _covariance(self, r, f, dtheta, dt):
        """P ← F P Fᵀ + Q with F stored by rows as (column, value) pairs: about 45 of its 225 entries are not 0."""
        rows = transition_rows(r, f, dtheta, dt)
        p = self.P
        fp = [[sum(val * p[k][c] for k, val in row) for c in range(N)] for row in rows]
        out = [[sum(val * fp[i][k] for k, val in rows[j]) for j in range(N)] for i in range(N)]
        ps = self.params
        qa, qg = ps.accel_density ** 2, ps.gyro_density ** 2
        for i in range(3):     # exact for the p–v chain (Van Loan), first-order for the rest
            out[P_ + i][P_ + i] += qa * dt ** 3 / 3.0
            out[P_ + i][V_ + i] += qa * dt ** 2 / 2.0
            out[V_ + i][P_ + i] += qa * dt ** 2 / 2.0
            out[V_ + i][V_ + i] += qa * dt
            out[TH + i][TH + i] += qg * dt
            out[BA + i][BA + i] += ps.accel_bias_walk ** 2 * dt
            out[BG + i][BG + i] += ps.gyro_bias_walk ** 2 * dt
        return symmetrize(out)

    # ------------------------------------------------------------------ updates
    def _update(self, y, h, r) -> UpdateResult:
        """Gated Joseph-form update with innovation y, H (m × 15) and R (m × m), then injection and reset."""
        m = len(y)
        if not (all_finite(list(y)) and all(all_finite(row) for row in h)):
            return UpdateResult(False, math.nan, "non_finite")
        p = self.P
        hp = [[sum(h[a][k] * p[k][c] for k in range(N) if h[a][k]) for c in range(N)] for a in range(m)]
        s = [[sum(hp[a][k] * h[b][k] for k in range(N) if h[b][k]) + r[a][b] for b in range(m)] for a in range(m)]
        s_inv = inv_spd(s)
        nis = sum(y[a] * s_inv[a][b] * y[b] for a in range(m) for b in range(m))
        if nis > self.gates[m if m in self.gates else 3]:
            return UpdateResult(False, nis, "gated", tuple(y))
        k = [[sum(hp[a][i] * s_inv[a][b] for a in range(m)) for b in range(m)] for i in range(N)]   # P Hᵀ S⁻¹
        dx = [sum(k[i][a] * y[a] for a in range(m)) for i in range(N)]
        # Joseph: A = P - K (H P); P+ = A - (A Hᵀ) Kᵀ + K R Kᵀ
        a_m = [[p[i][j] - sum(k[i][a] * hp[a][j] for a in range(m)) for j in range(N)] for i in range(N)]
        aht = [[sum(a_m[i][c] * h[b][c] for c in range(N) if h[b][c]) for b in range(m)] for i in range(N)]
        kr = [[sum(k[i][a] * r[a][b] for a in range(m)) for b in range(m)] for i in range(N)]
        new = [[a_m[i][j] - sum(aht[i][b] * k[j][b] for b in range(m)) + sum(kr[i][b] * k[j][b] for b in range(m))
                for j in range(N)] for i in range(N)]
        self._inject(dx, new)
        return UpdateResult(True, nis, "ok", tuple(y))

    def _inject(self, dx, p_new) -> None:
        self.p = [self.p[i] + dx[P_ + i] for i in range(3)]
        self.v = [self.v[i] + dx[V_ + i] for i in range(3)]
        self.q = q_normalize(q_mul(self.q, q_from_rotvec(dx[TH:TH + 3])))
        self.ba = [self.ba[i] + dx[BA + i] for i in range(3)]
        self.bg = [self.bg[i] + dx[BG + i] for i in range(3)]
        half = skew([0.5 * x for x in dx[TH:TH + 3]])
        for i in range(N):                       # P ← G P Gᵀ with G = I except the δθ block I - [δθ/2]×
            row = p_new[i]
            th = [row[TH + a] - sum(half[a][b] * row[TH + b] for b in range(3)) for a in range(3)]
            row[TH:TH + 3] = th
        for j in range(N):
            col = [p_new[TH + a][j] for a in range(3)]
            for a in range(3):
                p_new[TH + a][j] = col[a] - sum(half[a][b] * col[b] for b in range(3))
        self.P = symmetrize(p_new)

    def update_gnss_position(self, z) -> UpdateResult:
        ps = self.params
        h = [[1.0 if j == P_ + i else 0.0 for j in range(N)] for i in range(3)]
        r = [[(ps.gnss_sigma_h if i < 2 else ps.gnss_sigma_v) ** 2 if i == j else 0.0 for j in range(3)] for i in range(3)]
        return self._update([z[i] - self.p[i] for i in range(3)], h, r)

    def update_gnss_velocity(self, z) -> UpdateResult:
        s2 = self.params.gnss_sigma_vel ** 2
        h = [[1.0 if j == V_ + i else 0.0 for j in range(N)] for i in range(3)]
        return self._update([z[i] - self.v[i] for i in range(3)], h, [[s2 if i == j else 0.0 for j in range(3)] for i in range(3)])

    def update_baro(self, height: float) -> UpdateResult:
        h = [[1.0 if j == P_ + 2 else 0.0 for j in range(N)]]
        return self._update([height - self.p[2]], h, [[self.params.baro_sigma ** 2]])

    def update_magnetometer(self, mag_body) -> UpdateResult:
        """Magnetometer reading (unit field, body frame) against the field the filter expects to see."""
        h, hx = magnetometer_model(self.q, self.params.mag_field)
        hm = [[hx[i][j - TH] if TH <= j < TH + 3 else 0.0 for j in range(N)] for i in range(3)]
        s2 = self.params.mag_sigma ** 2
        return self._update([mag_body[i] - h[i] for i in range(3)], hm, [[s2 if i == j else 0.0 for j in range(3)] for i in range(3)])

    def update_heading(self, yaw: float) -> UpdateResult:
        """Compass yaw (rad), e.g. tilt_compensated_heading(mag, self.q)."""
        jac = heading_jacobian(self.q)
        h = [[jac[j - TH] if TH <= j < TH + 3 else 0.0 for j in range(N)]]
        y = wrap_angle(yaw - yaw_of_rotmat(q_to_rotmat(self.q)))
        return self._update([y], h, [[self.params.heading_sigma ** 2]])

    # ------------------------------------------------------------------ helpers
    def position_sigma(self) -> tuple[float, float, float]:
        return tuple(math.sqrt(max(self.P[P_ + i][P_ + i], 0.0)) for i in range(3))
