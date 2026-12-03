"""Planar EKF for a differential-drive robot (standard library only).

State x = [px, py, θ, v, ω, b_g]: position (m) and heading (rad) in a z-up world,
forward speed (m/s), yaw rate (rad/s) and gyro z bias (rad/s).

Process (Euler, step dt):  px += v cosθ dt, py += v sinθ dt, θ += ω dt;
v, ω and b_g are random walks.  Measurements are all linear in x:

  wheel odometry  z = [v, ω]      v = r(ω_r + ω_l)/2,  ω = r(ω_r - ω_l)/b
  gyro            z = ω + b_g
  position fix    z = [px, py]

Gyro and wheels both *measure* ω, so their noises are independent and the bias
is observable from their difference. Feeding the gyro in as a process input
while also using the wheel yaw rate as a measurement would correlate process
and measurement noise.
"""
from __future__ import annotations

import bisect
import math
import random
from dataclasses import dataclass, replace

from consistency import gate
from kf_linear import UpdateResult, joseph_update
from kfmath import (Matrix, add, all_finite, eye, inv_spd, matmul, matvec, symmetrize, transpose,
                    vadd, wrap_angle)

N = 6
H_WHEEL = [[0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 0]]
H_GYRO = [[0, 0, 0, 0, 1, 1]]
H_FIX = [[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]]


@dataclass(frozen=True)
class PlanarParams:
    sigma_a: float = 0.5           # m/s^2/sqrt(Hz): speed random walk (unmodelled acceleration)
    sigma_alpha: float = 1.0       # rad/s^2/sqrt(Hz): yaw-rate random walk
    sigma_bw: float = 1.0e-4       # rad/s^2/sqrt(Hz): gyro bias random walk (tuned above the 2e-5 truth)
    gyro_density: float = 1.7e-4   # rad/s/sqrt(Hz)
    imu_dt: float = 0.005          # s, sets the per-sample gyro variance
    sigma_wheel_v: float = 0.0012  # m/s per wheel-odometry sample
    sigma_wheel_w: float = 0.0146  # rad/s per wheel-odometry sample
    sigma_fix: float = 0.10        # m per position fix
    gate_probability: float = 0.999
    exact_q: bool = False          # True: process_noise's exact discretization (Part B) instead of first-order

    @property
    def gyro_sigma(self) -> float:
        return self.gyro_density / math.sqrt(self.imu_dt)

    def gates(self) -> dict[str, float]:
        return {"wheel": gate(2, self.gate_probability), "gyro": gate(1, self.gate_probability),
                "fix": gate(2, self.gate_probability)}


def wheel_odometry(wheel_l: float, wheel_r: float, radius: float, track: float) -> tuple[float, float]:
    """Wheel joint speeds (rad/s) to body speed (m/s) and yaw rate (rad/s)."""
    return radius * (wheel_r + wheel_l) / 2.0, radius * (wheel_r - wheel_l) / track


def wheel_sigmas(wheel_sigma: float, radius: float, track: float) -> tuple[float, float]:
    """Propagate independent per-wheel speed noise (rad/s) to (σ_v, σ_ω)."""
    return radius * wheel_sigma / math.sqrt(2.0), radius * wheel_sigma * math.sqrt(2.0) / track


def process(x: list[float], dt: float) -> list[float]:
    px, py, th, v, w, b = x
    return [px + v * math.cos(th) * dt, py + v * math.sin(th) * dt, wrap_angle(th + w * dt), v, w, b]


def jacobian(x: list[float], dt: float) -> Matrix:
    _, _, th, v, _, _ = x
    f = eye(N)
    f[0][2], f[0][3] = -v * math.sin(th) * dt, math.cos(th) * dt
    f[1][2], f[1][3] = v * math.cos(th) * dt, math.sin(th) * dt
    f[2][4] = dt
    return f


def process_noise(p: PlanarParams, dt: float, x: list[float] | None = None) -> Matrix:
    """Process noise for one step of length dt.

    Default (Lecture 05): the first-order discretization Q = diag(0, 0, 0, σ_a² dt, σ_α² dt, σ_bw² dt). The noise
    reaches position and heading only through F, one step later.

    p.exact_q: the exact discretization of the model linearized at the prior state x, Van Loan's integral
    Q = ∫ Φ(τ) G Qc Gᵀ Φ(τ)ᵀ dτ over the step, in closed form. A speed kick at time τ before the end of the step
    has moved the position by u τ (u the heading direction) by then; a yaw-rate kick has turned the heading by τ and
    moved the position sideways by v n τ²/2 (n the left normal). The heading-rate covariance σ_α² dt²/2 is what lets
    a gyro reading that reveals a rate change also correct the heading by half a step of it: the trapezoid rule.
    """
    q = [[0.0] * N for _ in range(N)]
    qa, qw, qb = p.sigma_a ** 2, p.sigma_alpha ** 2, p.sigma_bw ** 2
    q[3][3], q[4][4], q[5][5] = qa * dt, qw * dt, qb * dt
    if not p.exact_q:
        return q
    if x is None:
        raise ValueError("the exact process noise needs the state it is linearized at")
    th, v = x[2], x[3]
    u, n = (math.cos(th), math.sin(th)), (-math.sin(th), math.cos(th))
    for i in range(2):
        for j in range(2):
            q[i][j] = qa * dt ** 3 / 3 * u[i] * u[j] + qw * v * v * dt ** 5 / 20 * n[i] * n[j]
        q[i][3] = q[3][i] = qa * dt ** 2 / 2 * u[i]
        q[i][2] = q[2][i] = qw * v * dt ** 4 / 8 * n[i]
        q[i][4] = q[4][i] = qw * v * dt ** 3 / 6 * n[i]
    q[2][2] = qw * dt ** 3 / 3
    q[2][4] = q[4][2] = qw * dt ** 2 / 2
    return q


class PlanarEKF:
    def __init__(self, params: PlanarParams, x0=None, p0=None):
        self.params = params
        self.x = list(x0) if x0 is not None else [0.0] * N
        self.P = [list(r) for r in p0] if p0 is not None else default_p0()
        self.gates = params.gates()

    def copy_state(self):
        return list(self.x), [list(r) for r in self.P]

    def restore(self, state) -> None:
        self.x, self.P = list(state[0]), [list(r) for r in state[1]]

    def predict(self, dt: float) -> None:
        if not (math.isfinite(dt) and dt > 0):
            raise ValueError(f"invalid dt {dt!r}")
        f = jacobian(self.x, dt)          # Jacobian and process noise at the prior state
        q = process_noise(self.params, dt, self.x)
        self.x = process(self.x, dt)
        self.P = symmetrize(add(matmul(matmul(f, self.P), transpose(f)), q))

    def _update(self, z: list[float], h: Matrix, r: Matrix, gate_value: float) -> UpdateResult:
        if not all_finite(z):
            return UpdateResult(False, math.nan, "non_finite")
        y = [zi - hi for zi, hi in zip(z, matvec(h, self.x))]
        s = add(matmul(matmul(h, self.P), transpose(h)), r)
        s_inv = inv_spd(s)
        nis = sum(y[i] * sum(s_inv[i][j] * y[j] for j in range(len(y))) for i in range(len(y)))
        if nis > gate_value:
            return UpdateResult(False, nis, "gated", tuple(y))
        k = matmul(matmul(self.P, transpose(h)), s_inv)
        self.x = vadd(self.x, matvec(k, y))
        self.x[2] = wrap_angle(self.x[2])
        self.P = joseph_update(self.P, k, h, r)
        return UpdateResult(True, nis, "ok", tuple(y))

    def update_wheels(self, v: float, w: float) -> UpdateResult:
        p = self.params
        return self._update([v, w], H_WHEEL, [[p.sigma_wheel_v ** 2, 0.0], [0.0, p.sigma_wheel_w ** 2]], self.gates["wheel"])

    def update_gyro(self, gz: float) -> UpdateResult:
        return self._update([gz], H_GYRO, [[self.params.gyro_sigma ** 2]], self.gates["gyro"])

    def update_fix(self, x: float, y: float) -> UpdateResult:
        s2 = self.params.sigma_fix ** 2
        return self._update([x, y], H_FIX, [[s2, 0.0], [0.0, s2]], self.gates["fix"])


def default_p0() -> Matrix:
    p0 = [[0.0] * N for _ in range(N)]
    for i, value in enumerate((0.01, 0.01, 0.01, 0.01, 0.01, 0.02 ** 2)):
        p0[i][i] = value
    return p0


# ----------------------------------------------------------------------------- replay driver

@dataclass(frozen=True)
class Event:
    t: float
    kind: str            # "predict" | "gyro" | "wheels" | "fix"
    data: tuple[float, ...]


def events_from_log(rows: list[dict], radius: float, track: float, wheel_every: int = 4,
                    use_fix_time: bool = True) -> list[Event]:
    """Turn log rows into the time-ordered event stream the filters consume.

    A delayed fix appears in the row where it was *delivered*; with
    ``use_fix_time`` the event is stamped with ``fix_t`` (when it was taken).
    """
    events, prev_t = [], None
    for i, row in enumerate(rows):
        t = row["t"]
        if prev_t is not None:
            events.append(Event(t, "predict", (t - prev_t,)))
        events.append(Event(t, "gyro", (row["gyro_z"],)))
        if i % wheel_every == 0:
            events.append(Event(t, "wheels", wheel_odometry(row["wheel_l"], row["wheel_r"], radius, track)))
        if row["fix_valid"]:
            events.append(Event(row["fix_t"] if use_fix_time else t, "fix", (row["fix_x"], row["fix_y"])))
        prev_t = t
    return events


def apply(ekf: PlanarEKF, event: Event) -> UpdateResult | None:
    if event.kind == "predict":
        ekf.predict(event.data[0])
        return None
    if event.kind == "gyro":
        return ekf.update_gyro(*event.data)
    if event.kind == "wheels":
        return ekf.update_wheels(*event.data)
    if event.kind == "fix":
        return ekf.update_fix(*event.data)
    raise ValueError(event.kind)


class ReplayEKF:
    """EKF with a bounded history that re-processes events after a late measurement.

    Each processed event stores the filter state *before* it. A measurement
    stamped earlier than the newest event is inserted after the last event with
    an equal or earlier time, the state is restored there, and the rest of the
    history is replayed. Measurements older than ``horizon`` seconds are rejected.
    Processing order is identical to on-time processing, so the result is the
    same floating-point numbers, not just approximately equal.
    """

    def __init__(self, ekf: PlanarEKF, horizon: float = 1.0):
        self.ekf, self.horizon = ekf, horizon
        self.history: list[tuple[Event, tuple]] = []   # (event, state before event)
        self.replays = 0

    def _times(self) -> list[float]:
        return [e.t for e, _ in self.history]

    def process(self, event: Event) -> UpdateResult | None:
        newest = self.history[-1][0].t if self.history else -math.inf
        if event.t >= newest:
            result = self._run(event)
        else:
            if newest - event.t > self.horizon:
                return UpdateResult(False, math.nan, "too_old")
            index = bisect.bisect_right(self._times(), event.t)
            later = [e for e, _ in self.history[index:]]
            self.ekf.restore(self.history[index][1])
            del self.history[index:]
            result = self._run(event)
            for e in later:
                self._run(e)
            self.replays += 1
        cutoff = self.history[-1][0].t - self.horizon - 1e-9
        while self.history and self.history[0][0].t < cutoff:
            self.history.pop(0)
        return result

    def _run(self, event: Event):
        self.history.append((event, self.ekf.copy_state()))
        return apply(self.ekf, event)


# ----------------------------------------------------------------------------- model-matched simulation

def simulate_model(params: PlanarParams, steps: int, dt: float, rng: random.Random,
                   x0=None, p0=None, fix_every: int = 50, wheel_every: int = 4):
    """Simulate the filter's own discrete model (for strict NEES checks).

    Yields (truth, measurements) per step where measurements is a list of
    (kind, values). Truth is drawn from x0 + N(0, P0) and driven by the same Q
    (the first-order one: its diagonal is sampled, so exact_q is refused).
    """
    if params.exact_q:
        raise ValueError("simulate_model samples the diagonal first-order Q; use exact_q=False")
    p0 = p0 or default_p0()
    mean = list(x0) if x0 is not None else [0.0] * N   # give the filter the same mean
    x = [mean[i] + rng.gauss(0.0, math.sqrt(p0[i][i])) for i in range(N)]
    sv, sw = params.sigma_wheel_v, params.sigma_wheel_w
    for k in range(steps):
        q = process_noise(params, dt)
        x = process(x, dt)
        x = [x[i] + (rng.gauss(0.0, math.sqrt(q[i][i])) if q[i][i] > 0 else 0.0) for i in range(N)]
        meas = [("gyro", (x[4] + x[5] + rng.gauss(0.0, params.gyro_sigma),))]
        if k % wheel_every == 0:
            meas.append(("wheels", (x[3] + rng.gauss(0.0, sv), x[4] + rng.gauss(0.0, sw))))
        if k % fix_every == fix_every - 1:
            meas.append(("fix", (x[0] + rng.gauss(0.0, params.sigma_fix), x[1] + rng.gauss(0.0, params.sigma_fix))))
        yield list(x), meas


def tuned(params: PlanarParams, **changes) -> PlanarParams:
    return replace(params, **changes)


def drive_nees(seeds, params: PlanarParams | None = None, **drive_kwargs) -> list[float]:
    """Per-step NEES on [px, py, θ], averaged over synthetic_drive seeds (truth NOT from the filter model).

    Compare with consistency.averaged_band(3, len(seeds)): values below the band
    mean the filter is conservative on this motion, values above mean overconfident.
    """
    from consistency import nees
    from sim_log import gt_yaw, synthetic_drive

    params = params or PlanarParams()
    total = None
    for seed in seeds:
        log = synthetic_drive(seed=seed, **drive_kwargs)
        robot = log.manifest["robot"]
        ekf, rows, values = PlanarEKF(params), {r["t"]: r for r in log.rows}, []
        for event in events_from_log(log.rows, robot["wheel_radius"], robot["track_width"]):
            apply(ekf, event)
            if event.kind == "gyro":
                row = rows[event.t]
                err = [ekf.x[0] - row["gt_x"], ekf.x[1] - row["gt_y"], wrap_angle(ekf.x[2] - gt_yaw(row))]
                values.append(nees(err, [r[:3] for r in ekf.P[:3]]))
        total = values if total is None else [a + b for a, b in zip(total, values)]
    return [v / len(seeds) for v in total]
