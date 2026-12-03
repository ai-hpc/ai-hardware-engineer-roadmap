"""Quadrotor and its navigation sensors, for the drone lessons when Isaac Sim is not at hand (standard library only).

The body is a rigid body in a z-up world, driven by a collective thrust along body z and three body torques, each
reaching the airframe through a first-order motor lag. It integrates at 1 kHz (RK4) and reports sensors every
dt = 5 ms. The airframe defaults follow Isaac Sim's NTNU ARL-Robot-1 (1.24 kg, about 52 cm across).

Sensors (each draws from its own seeded generator, so changing one sensor's rate or outages leaves the others'
noise untouched):

* IMU, every step: the average specific force f = Rᵀ(a - g) and angular rate over the step, as an integrating IMU
  reports them (Δv/dt and Δθ/dt), plus a turn-on bias, a bias random walk and white noise.
* GNSS: position and velocity at gnss_rate, with white noise or a first-order Gauss–Markov error (gnss_tau > 0),
  optional outages and a one-off glitch.
* Barometer: height at baro_rate, white noise plus an optional random-walk drift.
* Magnetometer: the unit Earth field in the body frame at mag_rate, plus noise and an optional hard-iron offset.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from quat import q_conj, q_from_rotvec, q_mul, q_to_rotmat, q_to_rotvec

GRAVITY = 9.81


@dataclass(frozen=True)
class Airframe:
    mass: float = 1.24                                   # kg
    inertia: tuple = (0.0145, 0.0155, 0.0160)            # kg m², body x, y, z
    drag: float = 0.10                                   # N per m/s, linear air drag
    motor_tau: float = 0.02                              # s, thrust and torque lag
    max_thrust: float = 30.0                             # N, about 2.5 times the weight
    max_torque: tuple = (1.0, 1.0, 0.3)                  # N m


@dataclass(frozen=True)
class SensorSpec:
    accel_density: float = 7.0e-4                        # m/s²/√Hz
    gyro_density: float = 5.0e-5                         # rad/s/√Hz
    accel_bias: tuple = (0.05, -0.04, 0.08)              # m/s², turn-on
    gyro_bias: tuple = (0.003, -0.002, 0.004)            # rad/s, turn-on
    accel_bias_walk: float = 2.0e-5                      # m/s²/√s, true random walk (the filter assumes more)
    gyro_bias_walk: float = 2.0e-6                       # rad/s/√s
    gnss_rate: float = 5.0                               # Hz
    gnss_sigma_h: float = 0.5                            # m
    gnss_sigma_v: float = 1.0                            # m
    gnss_sigma_vel: float = 0.05                         # m/s
    gnss_tau: float = 0.0                                # s; 0 = white position error, > 0 = Gauss–Markov
    gnss_outages: tuple = ()                             # ((t_start, t_end), ...): no GNSS in these windows
    gnss_glitch: tuple | None = None                     # (t, dx, dy, dz): one fix jumps by this much
    baro_rate: float = 25.0                              # Hz
    baro_sigma: float = 0.2                              # m
    baro_drift: float = 0.0                              # m/√s random walk
    mag_rate: float = 25.0                               # Hz
    mag_sigma: float = 0.01                              # unit field
    mag_inclination: float = math.radians(65.0)          # the field dips 65° below the horizon
    field_azimuth: float = 0.0                           # rad: the field's horizontal part points along +x
    mag_offset: tuple = (0.0, 0.0, 0.0)                  # hard-iron offset in the body frame (unit field)
    mag_offset_from: float = math.inf                    # s: the offset appears at this time


def earth_field(spec: SensorSpec) -> tuple[float, float, float]:
    c = math.cos(spec.mag_inclination)
    return (c * math.cos(spec.field_azimuth), c * math.sin(spec.field_azimuth), -math.sin(spec.mag_inclination))


@dataclass
class Truth:
    t: float = 0.0
    p: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    v: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    q: tuple = (1.0, 0.0, 0.0, 0.0)
    w: list = field(default_factory=lambda: [0.0, 0.0, 0.0])        # body rates
    thrust: float = 0.0
    torque: list = field(default_factory=lambda: [0.0, 0.0, 0.0])


def _unit(q):
    """Scale to unit length and keep the sign. quat.q_normalize also flips q to w >= 0, which is right for a stored
    attitude but wrong inside an integrator: an RK4 stage that crosses w = 0 would flip its derivative's sign, the
    stages would cancel, and the attitude would freeze at a 180° yaw while the rates kept growing."""
    n = math.sqrt(sum(c * c for c in q))
    return tuple(c / n for c in q)


def _rot(q, v):
    r = q_to_rotmat(q)
    return [sum(r[i][k] * v[k] for k in range(3)) for i in range(3)]


def _rot_t(q, v):
    r = q_to_rotmat(q)
    return [sum(r[k][i] * v[k] for k in range(3)) for i in range(3)]


class QuadSim:
    def __init__(self, airframe: Airframe | None = None, sensors: SensorSpec | None = None, seed: int = 1,
                 dt: float = 0.005, substeps: int = 5, p0=(0.0, 0.0, 0.0), yaw0: float = 0.0, t0: float = 0.0):
        """t0: the clock at power-on. drone_flight starts it at minus the alignment time, so that every time in
        SensorSpec (outages, glitch, interference) counts from take-off."""
        self.af, self.spec, self.dt, self.substeps = airframe or Airframe(), sensors or SensorSpec(), dt, substeps
        self.t0 = t0
        self.truth = Truth(t=t0, p=list(p0), q=q_from_rotvec([0.0, 0.0, yaw0]))
        self.sensors = SensorSuite(self.spec, seed, dt)
        self.k = 0

    @property
    def ba(self):
        """The accelerometer's true bias now (m/s²)."""
        return self.sensors.ba

    @property
    def bg(self):
        """The gyro's true bias now (rad/s)."""
        return self.sensors.bg

    def on_ground(self) -> bool:
        return self.truth.p[2] <= 0.0

    def _derivative(self, p, v, q, w, thrust, torque):
        af = self.af
        acc = _rot(q, [0.0, 0.0, thrust / af.mass])
        acc = [acc[i] - af.drag / af.mass * v[i] for i in range(3)]
        acc[2] -= GRAVITY
        qd = q_mul(q, (0.0, *w))
        qd = tuple(0.5 * x for x in qd)
        inertia = af.inertia
        iw = [inertia[i] * w[i] for i in range(3)]
        gyro = (w[1] * iw[2] - w[2] * iw[1], w[2] * iw[0] - w[0] * iw[2], w[0] * iw[1] - w[1] * iw[0])
        wd = [(torque[i] - gyro[i]) / inertia[i] for i in range(3)]
        return v, acc, qd, wd

    def step(self, thrust_cmd: float, torque_cmd) -> dict:
        """Advance dt with the commanded thrust (N) and body torques (N m); return this step's sensor readings."""
        af, tr, h = self.af, self.truth, self.dt / self.substeps
        thrust_cmd = min(max(thrust_cmd, 0.0), af.max_thrust)
        torque_cmd = [min(max(torque_cmd[i], -af.max_torque[i]), af.max_torque[i]) for i in range(3)]
        lag = 1.0 - math.exp(-h / af.motor_tau)
        q_start, f_sum = tr.q, [0.0, 0.0, 0.0]
        for _ in range(self.substeps):
            tr.thrust += (thrust_cmd - tr.thrust) * lag
            tr.torque = [tr.torque[i] + (torque_cmd[i] - tr.torque[i]) * lag for i in range(3)]
            p, v, q, w = tr.p, tr.v, tr.q, tr.w
            k1 = self._derivative(p, v, q, w, tr.thrust, tr.torque)
            k2 = self._derivative(*self._advance(p, v, q, w, k1, h / 2), tr.thrust, tr.torque)
            k3 = self._derivative(*self._advance(p, v, q, w, k2, h / 2), tr.thrust, tr.torque)
            k4 = self._derivative(*self._advance(p, v, q, w, k3, h), tr.thrust, tr.torque)
            comb = lambda a, b, c, d: [(a[i] + 2 * b[i] + 2 * c[i] + d[i]) * h / 6 for i in range(len(a))]   # noqa: E731
            p_new = [p[i] + d for i, d in enumerate(comb(k1[0], k2[0], k3[0], k4[0]))]
            v_new = [v[i] + d for i, d in enumerate(comb(k1[1], k2[1], k3[1], k4[1]))]
            q_new = _unit(tuple(q[i] + d for i, d in enumerate(comb(k1[2], k2[2], k3[2], k4[2]))))
            w_new = [w[i] + d for i, d in enumerate(comb(k1[3], k2[3], k3[3], k4[3]))]
            if p_new[2] <= 0.0 and v_new[2] <= 0.0:          # on the ground: it holds the drone, level is assumed
                p_new[2], v_new, w_new = 0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
            a = [(v_new[i] - v[i]) / h for i in range(3)]
            a[2] += GRAVITY                                   # a - g, with g = (0, 0, -9.81)
            f_mid = _rot_t(q_mul(q, q_from_rotvec([0.5 * x * h for x in w])), a)
            f_sum = [f_sum[i] + f_mid[i] * h for i in range(3)]
            tr.p, tr.v, tr.q, tr.w = p_new, v_new, q_new, w_new
        self.k += 1
        tr.t = round(self.t0 + self.k * self.dt, 9)
        return self.sensors.read(self.k, tr.t, tr.p, tr.v, tr.q, [f / self.dt for f in f_sum],
                                 [x / self.dt for x in q_to_rotvec(q_mul(q_conj(q_start), tr.q))])

    @staticmethod
    def _advance(p, v, q, w, k, s):
        return ([p[i] + k[0][i] * s for i in range(3)], [v[i] + k[1][i] * s for i in range(3)],
                _unit(tuple(q[i] + k[2][i] * s for i in range(4))), [w[i] + k[3][i] * s for i in range(3)])


class SensorSuite:
    """The drone's sensors, apart from any simulator: QuadSim feeds it its truth, and so can Isaac Sim
    (drone_record.py), so both see the same sensor models from the same seed."""

    def __init__(self, spec: SensorSpec, seed: int, dt: float):
        names = ("accel", "gyro", "accel_walk", "gyro_walk", "gnss", "baro", "mag")
        self.spec, self.dt = spec, dt
        self.rng = {name: random.Random(seed * 1009 + i) for i, name in enumerate(names)}
        self.ba, self.bg = list(spec.accel_bias), list(spec.gyro_bias)
        self.gnss_error = [0.0, 0.0, 0.0]
        self.baro_error = 0.0
        self.field = earth_field(spec)
        self.every = {"gnss": max(1, round(1.0 / (spec.gnss_rate * dt))), "baro": max(1, round(1.0 / (spec.baro_rate * dt))),
                      "mag": max(1, round(1.0 / (spec.mag_rate * dt)))}

    def read(self, k: int, t: float, p, v, q, f_true, w_true) -> dict:
        """Readings at step k (time t) for the true state (p, v, q) and the step's true average specific force
        and rate; IMU every step, the others at their rates."""
        s, dt, g = self.spec, self.dt, self.rng
        walk_a, walk_g = s.accel_bias_walk * math.sqrt(dt), s.gyro_bias_walk * math.sqrt(dt)
        self.ba = [b + g["accel_walk"].gauss(0.0, walk_a) for b in self.ba]
        self.bg = [b + g["gyro_walk"].gauss(0.0, walk_g) for b in self.bg]
        sa, sg = s.accel_density / math.sqrt(dt), s.gyro_density / math.sqrt(dt)
        out = {"t": t,
               "imu": ([f_true[i] + self.ba[i] + g["accel"].gauss(0.0, sa) for i in range(3)],
                       [w_true[i] + self.bg[i] + g["gyro"].gauss(0.0, sg) for i in range(3)]),
               "gnss": None, "baro": None, "mag": None}
        if k % self.every["gnss"] == 0:
            period = self.every["gnss"] * dt
            sig = (s.gnss_sigma_h, s.gnss_sigma_h, s.gnss_sigma_v)
            if s.gnss_tau > 0:
                decay = math.exp(-period / s.gnss_tau)
                self.gnss_error = [self.gnss_error[i] * decay + sig[i] * math.sqrt(1 - decay * decay) * g["gnss"].gauss(0, 1)
                                   for i in range(3)]
            else:
                self.gnss_error = [sig[i] * g["gnss"].gauss(0.0, 1.0) for i in range(3)]
            vel = [v[i] + g["gnss"].gauss(0.0, s.gnss_sigma_vel) for i in range(3)]
            pos = [p[i] + self.gnss_error[i] for i in range(3)]
            if s.gnss_glitch and abs(t - s.gnss_glitch[0]) < period / 2:
                pos = [pos[i] + s.gnss_glitch[1 + i] for i in range(3)]
            if not any(a <= t < b for a, b in s.gnss_outages):
                out["gnss"] = (pos, vel)
        if k % self.every["baro"] == 0:
            self.baro_error += s.baro_drift * math.sqrt(self.every["baro"] * dt) * g["baro"].gauss(0.0, 1.0)
            out["baro"] = p[2] + self.baro_error + g["baro"].gauss(0.0, s.baro_sigma)
        if k % self.every["mag"] == 0:
            m = _rot_t(q, self.field)
            offset = s.mag_offset if t >= s.mag_offset_from else (0.0, 0.0, 0.0)
            out["mag"] = [m[i] + offset[i] + g["mag"].gauss(0.0, s.mag_sigma) for i in range(3)]
        return out
