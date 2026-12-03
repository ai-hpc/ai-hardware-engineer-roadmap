"""The sensor-log contract shared by Isaac Sim recordings and the synthetic generator.

A log is a CSV file (one row per IMU sample) plus a JSON manifest that states
frames, conventions, units, rates and how noise was added. ``validate`` checks
the conventions that silently break a filter (gravity sign, gyro axis, clock,
quaternion order). ``synthetic_drive`` and ``synthetic_tilt`` write the same
schema with seeded noise, so every lab runs without a GPU or Isaac Sim.
"""
from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

from quat import q_conj, q_from_rotvec, q_mul, q_normalize, q_to_rotvec, rotate, rotate_inverse, yaw_of
from sensor_models import bias_step_sigma, discrete_sigma

SCHEMA = "kf-sim-log/1"
COLUMNS = ["t", "gyro_x", "gyro_y", "gyro_z", "acc_x", "acc_y", "acc_z", "wheel_l", "wheel_r",
           "gt_x", "gt_y", "gt_z", "gt_qw", "gt_qx", "gt_qy", "gt_qz", "gt_v", "gt_wz",
           "fix_valid", "fix_t", "fix_x", "fix_y"]
REQUIRED_MANIFEST = ["schema", "source", "imu_dt", "world_frame", "accel_convention",
                     "quaternion_order", "quaternion_meaning", "gravity", "units", "robot", "noise"]


@dataclass(frozen=True)
class NoiseSpec:
    """Seeded noise added *outside* the simulator, so it is reproducible and documented."""
    gyro_density: float = 1.7e-4       # rad/s/sqrt(Hz)  (about 0.01 deg/s/sqrt(Hz))
    gyro_bias_rw: float = 2.0e-5       # rad/s^2/sqrt(Hz)
    gyro_bias0: tuple[float, float, float] = (0.004, -0.003, 0.010)   # rad/s
    accel_density: float = 2.0e-3      # m/s^2/sqrt(Hz) (about 200 ug/sqrt(Hz))
    wheel_sigma: float = 0.05          # rad/s per encoder-speed sample
    fix_sigma: float = 0.10            # m per position fix

    def as_dict(self) -> dict:
        return {"gyro_density": self.gyro_density, "gyro_bias_rw": self.gyro_bias_rw,
                "gyro_bias0": list(self.gyro_bias0), "accel_density": self.accel_density,
                "wheel_sigma": self.wheel_sigma, "fix_sigma": self.fix_sigma}


@dataclass(frozen=True)
class Robot:
    wheel_radius: float = 0.033   # m
    track_width: float = 0.16     # m


@dataclass
class SimLog:
    rows: list[dict]
    manifest: dict
    truth_bias: list[tuple[float, float, float]] = field(default_factory=list)


def write_log(log: SimLog, csv_path: Path, manifest_path: Path) -> None:
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in log.rows:
            writer.writerow({k: repr(float(row[k])) for k in COLUMNS})
    Path(manifest_path).write_text(json.dumps(log.manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_log(csv_path: Path, manifest_path: Path) -> SimLog:
    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = [{k: float(v) for k, v in row.items()} for row in reader]
        header = reader.fieldnames or []
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    manifest.setdefault("_header", header)
    return SimLog(rows, manifest)


# ----------------------------------------------------------------------------- validation

@dataclass(frozen=True)
class Finding:
    code: str
    detail: str


def _slope_through_origin(xs: list[float], ys: list[float]) -> float:
    den = sum(x * x for x in xs)
    return sum(x * y for x, y in zip(xs, ys)) / den if den > 0 else math.nan


def gyro_attitude_rate_error(rows: list[dict], window: float = 1.0) -> float | None:
    """Median rate (rad/s) at which the integrated gyro drifts away from the true attitude.

    Each window starts from the true attitude, integrates the measured body rate (average of
    consecutive samples) and compares the result with the true attitude at the window's end.
    """
    if len(rows) < 3:
        return None
    dt = (rows[-1]["t"] - rows[0]["t"]) / (len(rows) - 1)
    n = int(round(window / dt)) if dt > 0 else 0
    if n < 2 or len(rows) < n + 1:
        return None
    errors = []
    for start in range(0, len(rows) - n, n):
        q = tuple(rows[start][k] for k in ("gt_qw", "gt_qx", "gt_qy", "gt_qz"))
        for j in range(start + 1, start + n + 1):
            a, b = rows[j - 1], rows[j]
            h = b["t"] - a["t"]
            q = q_normalize(q_mul(q, q_from_rotvec(tuple(0.5 * (a[f"gyro_{c}"] + b[f"gyro_{c}"]) * h for c in "xyz"))))
        q_true = tuple(rows[start + n][k] for k in ("gt_qw", "gt_qx", "gt_qy", "gt_qz"))
        err = q_to_rotvec(q_mul(q_conj(q_true), q))
        errors.append(math.sqrt(sum(e * e for e in err)) / (rows[start + n]["t"] - rows[start]["t"]))
    return sorted(errors)[len(errors) // 2]


def validate(log: SimLog, dt_tolerance: float = 0.01) -> list[Finding]:
    """Return a list of contract violations; an empty list means the log passed."""
    findings: list[Finding] = []
    manifest, rows = log.manifest, log.rows
    for key in REQUIRED_MANIFEST:
        if key not in manifest:
            findings.append(Finding("manifest_missing", key))
    header = manifest.get("_header") or (list(rows[0].keys()) if rows else [])
    missing = [c for c in COLUMNS if c not in header]
    if missing:
        findings.append(Finding("missing_column", ",".join(missing)))
        return findings
    if manifest.get("schema") != SCHEMA:
        findings.append(Finding("schema", str(manifest.get("schema"))))
    if manifest.get("accel_convention") != "specific_force" or manifest.get("world_frame") != "z-up":
        findings.append(Finding("convention", "expected z-up world and specific-force accelerometer"))
    if manifest.get("quaternion_order") != "wxyz":
        findings.append(Finding("convention", "expected wxyz quaternions"))
    bad = [i for i, r in enumerate(rows) if not all(math.isfinite(r[c]) for c in COLUMNS)]
    if bad:
        findings.append(Finding("non_finite", f"{len(bad)} rows, first at index {bad[0]}"))
        return findings
    dt = float(manifest.get("imu_dt", math.nan))
    gaps = [i for i in range(1, len(rows)) if rows[i]["t"] <= rows[i - 1]["t"]]
    if gaps:
        findings.append(Finding("time_not_increasing", f"{len(gaps)} times, first at index {gaps[0]}"))
    elif math.isfinite(dt):
        off = [i for i in range(1, len(rows)) if abs(rows[i]["t"] - rows[i - 1]["t"] - dt) > dt_tolerance * dt]
        if off:
            findings.append(Finding("dt_mismatch", f"{len(off)} intervals differ from imu_dt={dt}"))
    g = float(manifest.get("gravity", 9.81))
    static = [r for r in rows if abs(r["gt_v"]) < 1e-3 and abs(r["gt_wz"]) < 1e-3]
    if static:
        acc_z = sorted(r["acc_z"] for r in static)[len(static) // 2]
        if abs(acc_z + g) < 0.2 * g:
            findings.append(Finding("gravity_sign", f"static acc_z median {acc_z:.3f}: reports -g (gravity, not specific force?)"))
        elif abs(acc_z - g) > 0.2 * g:
            findings.append(Finding("gravity_magnitude", f"static acc_z median {acc_z:.3f}, expected about +{g}"))
    # Rotate the body-frame gyro into the world with the true attitude, then compare the
    # vertical component with the true world yaw rate (valid for planar and 3-D motion).
    turning = [(r["gt_wz"], rotate((r["gt_qw"], r["gt_qx"], r["gt_qy"], r["gt_qz"]),
                                   (r["gyro_x"], r["gyro_y"], r["gyro_z"]))[2])
               for r in rows if abs(r["gt_wz"]) > 0.05]
    if len(turning) >= 10:
        slope = _slope_through_origin([w for w, _ in turning], [gz for _, gz in turning])
        if not 0.9 <= slope <= 1.1:
            findings.append(Finding("gyro_yaw_mismatch", f"world yaw rate from gyro / gt_wz slope {slope:.3f} (sign or axis wrong?)"))
    # All three axes: the integrated gyro must follow the true attitude. Catches a rate the body never turns
    # at (a physics-solver velocity on a resting body) and wrong roll/pitch axes. Ideal (clean) sensors get a
    # tight limit; noisy logs a loose one, since an uncalibrated bias alone drifts ~0.01 rad/s.
    drift = gyro_attitude_rate_error(rows)
    clean = manifest.get("noise", {}).get("applied_by") in (None, "none")
    limit = 0.005 if clean else 0.05
    if drift is not None and drift > limit:
        findings.append(Finding("gyro_attitude_mismatch", f"integrated gyro drifts from the true attitude at {drift:.4f} rad/s "
                                                          f"(median of 1 s windows, limit {limit} for a {'clean' if clean else 'noisy'} log)"))
    norms = [abs(math.sqrt(r["gt_qw"] ** 2 + r["gt_qx"] ** 2 + r["gt_qy"] ** 2 + r["gt_qz"] ** 2) - 1.0) for r in rows]
    if max(norms) > 1e-3:
        findings.append(Finding("quaternion_norm", f"max |q|-1 = {max(norms):.2e}"))
    robot = manifest.get("robot", {})
    radius, moving = robot.get("wheel_radius"), [r for r in rows if abs(r["gt_v"]) > 0.05]
    if radius and len(moving) >= 10:
        slope = _slope_through_origin([r["gt_v"] for r in moving],
                                      [radius * 0.5 * (r["wheel_l"] + r["wheel_r"]) for r in moving])
        if not 0.8 <= slope <= 1.2:
            findings.append(Finding("wheel_speed_mismatch", f"wheel speed / gt_v slope {slope:.3f} (radius or sign?)"))
    max_delay = float(manifest.get("fix", {}).get("delay_s", 0.0)) + 1e-9
    future = [i for i, r in enumerate(rows) if r["fix_valid"] and not (r["t"] - max_delay - 1e-9 <= r["fix_t"] <= r["t"] + 1e-9)]
    if future:
        findings.append(Finding("fix_time", f"{len(future)} fixes stamped outside [t - delay, t]"))
    return findings


# ----------------------------------------------------------------------------- generators

DEFAULT_PROFILE = [  # (duration s, target speed m/s, target yaw rate rad/s)
    (2.0, 0.0, 0.0), (3.0, 0.5, 0.0), (4.0, 0.5, 0.4), (3.0, 0.0, 0.8),
    (4.0, 0.6, -0.3), (3.0, 0.4, 0.0), (2.0, 0.0, 0.0)]


def _manifest(source_generator: dict, imu_dt: float, noise: NoiseSpec, robot: Robot,
              gravity: float, fix_rate: float, fix_delay: float) -> dict:
    return {"schema": SCHEMA, "source": "synthetic", "generator": source_generator, "imu_dt": imu_dt,
            "physics_dt": imu_dt, "world_frame": "z-up", "accel_convention": "specific_force",
            "quaternion_order": "wxyz", "quaternion_meaning": "body_to_world", "gravity": gravity,
            "units": {"t": "s", "gyro": "rad/s", "acc": "m/s^2", "wheel": "rad/s", "position": "m"},
            "robot": {"wheel_radius": robot.wheel_radius, "track_width": robot.track_width},
            "noise": dict(noise.as_dict(), applied_by="generator"),
            "fix": {"rate_hz": fix_rate, "delay_s": fix_delay}}


def synthetic_drive(seed: int = 7, imu_dt: float = 0.005, profile=None, noise: NoiseSpec | None = None,
                    robot: Robot | None = None, gravity: float = 9.81, fix_rate: float = 1.0,
                    fix_delay: float = 0.0, slip: tuple[float, float, float] | None = None,
                    substeps: int = 10, lag: float = 0.3) -> SimLog:
    """A planar differential-drive run on level ground with seeded sensor noise.

    ``slip=(t_start, t_end, factor)`` multiplies the measured right-wheel speed
    by (1 + factor) in that window, like a wheel spinning on a slippery patch.
    ``fix_delay`` delivers each position fix that many seconds after it was taken.
    """
    profile = profile or DEFAULT_PROFILE
    noise, robot = noise or NoiseSpec(), robot or Robot()
    rng = random.Random(seed)
    sg, sa = discrete_sigma(noise.gyro_density, imu_dt), discrete_sigma(noise.accel_density, imu_dt)
    sb = bias_step_sigma(noise.gyro_bias_rw, imu_dt)
    bias = list(noise.gyro_bias0)
    x = y = yaw = v = w = 0.0
    t, h = 0.0, imu_dt / substeps
    rows, truth_bias, pending = [], [], []
    next_fix = 1.0 / fix_rate
    segments, elapsed = [], 0.0
    for duration, v_target, w_target in profile:
        segments.append((elapsed, elapsed + duration, v_target, w_target))
        elapsed += duration
    total_steps = int(round(elapsed / imu_dt))

    def target(time):
        for start, end, vt, wt in segments:
            if start <= time < end:
                return vt, wt
        return segments[-1][2], segments[-1][3]

    for _ in range(total_steps):
        v_dot = 0.0
        for _ in range(substeps):
            vt, wt = target(t)
            v_dot = (vt - v) / lag
            w_dot = (wt - w) / lag
            x += v * math.cos(yaw) * h
            y += v * math.sin(yaw) * h
            yaw += w * h
            v += v_dot * h
            w += w_dot * h
            t += h
        t = round(t, 12)
        v_clean = v if abs(v) > 1e-9 else 0.0
        w_clean = w if abs(w) > 1e-9 else 0.0
        gyro = [bias[0] + rng.gauss(0, sg), bias[1] + rng.gauss(0, sg), w_clean + bias[2] + rng.gauss(0, sg)]
        acc = [v_dot + rng.gauss(0, sa), v_clean * w_clean + rng.gauss(0, sa), gravity + rng.gauss(0, sa)]
        wl = (v_clean - w_clean * robot.track_width / 2) / robot.wheel_radius + rng.gauss(0, noise.wheel_sigma)
        wr = (v_clean + w_clean * robot.track_width / 2) / robot.wheel_radius + rng.gauss(0, noise.wheel_sigma)
        if slip and slip[0] <= t < slip[1]:
            wr *= 1.0 + slip[2]
        if t + 1e-9 >= next_fix:
            pending.append((t + fix_delay, t, x + rng.gauss(0, noise.fix_sigma), y + rng.gauss(0, noise.fix_sigma)))
            next_fix += 1.0 / fix_rate
        fix = (0.0, 0.0, 0.0, 0.0)
        if pending and pending[0][0] <= t + 1e-9:
            _, ft, fx, fy = pending.pop(0)
            fix = (1.0, ft, fx, fy)
        q = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        rows.append({"t": t, "gyro_x": gyro[0], "gyro_y": gyro[1], "gyro_z": gyro[2],
                     "acc_x": acc[0], "acc_y": acc[1], "acc_z": acc[2], "wheel_l": wl, "wheel_r": wr,
                     "gt_x": x, "gt_y": y, "gt_z": 0.0, "gt_qw": q[0], "gt_qx": q[1], "gt_qy": q[2],
                     "gt_qz": q[3], "gt_v": v_clean, "gt_wz": w_clean, "fix_valid": fix[0],
                     "fix_t": fix[1], "fix_x": fix[2], "fix_y": fix[3]})
        truth_bias.append(tuple(bias))
        bias = [b + rng.gauss(0, sb) for b in bias]
    generator = {"name": "sim_log.synthetic_drive", "seed": seed, "slip": list(slip) if slip else None}
    return SimLog(rows, _manifest(generator, imu_dt, noise, robot, gravity, fix_rate, fix_delay), truth_bias)


def synthetic_tilt(seed: int = 11, imu_dt: float = 0.005, duration: float = 20.0,
                   amplitudes=(0.8, 0.6, 0.3), frequencies=(0.23, 0.17, 0.05), still: float = 2.0,
                   noise: NoiseSpec | None = None, gravity: float = 9.81, substeps: int = 10,
                   shake: tuple[float, float, float] | None = None) -> SimLog:
    """A sensor board rotated by hand about a fixed point (no translation).

    Body angular velocity ω_b(t) = A_i sin(2π f_i t + φ_i) after a still period,
    integrated exactly enough with sub-steps. The accelerometer measures the
    specific force R(q)ᵀ[0, 0, g]; ``shake=(t0, t1, m/s^2)`` adds a non-gravity
    acceleration burst so you can test the accelerometer gate.
    """
    noise = noise or NoiseSpec()
    rng = random.Random(seed)
    sg, sa = discrete_sigma(noise.gyro_density, imu_dt), discrete_sigma(noise.accel_density, imu_dt)
    sb = bias_step_sigma(noise.gyro_bias_rw, imu_dt)
    bias = list(noise.gyro_bias0)
    phases = (0.0, 0.7, 1.3)
    q = (1.0, 0.0, 0.0, 0.0)
    t, h = 0.0, imu_dt / substeps

    def omega(time):
        if time < still:
            return (0.0, 0.0, 0.0)
        tt = time - still
        return tuple(a * math.sin(2 * math.pi * f * tt + p) * min(1.0, tt) for a, f, p in zip(amplitudes, frequencies, phases))

    rows, truth_bias = [], []
    for _ in range(int(round(duration / imu_dt))):
        for _ in range(substeps):
            wm = omega(t + 0.5 * h)
            q = q_normalize(q_mul(q, q_from_rotvec((wm[0] * h, wm[1] * h, wm[2] * h))))
            t += h
        t = round(t, 12)
        wb = omega(t)
        f_b = rotate_inverse(q, (0.0, 0.0, gravity))
        extra = (0.0, 0.0, 0.0)
        if shake and shake[0] <= t < shake[1]:
            extra = (shake[2] * math.sin(40.0 * t), shake[2] * math.cos(33.0 * t), 0.0)
        gyro = [wb[i] + bias[i] + rng.gauss(0, sg) for i in range(3)]
        acc = [f_b[i] + extra[i] + rng.gauss(0, sa) for i in range(3)]
        wz_world = rotate(q, wb)[2]
        rows.append({"t": t, "gyro_x": gyro[0], "gyro_y": gyro[1], "gyro_z": gyro[2],
                     "acc_x": acc[0], "acc_y": acc[1], "acc_z": acc[2], "wheel_l": 0.0, "wheel_r": 0.0,
                     "gt_x": 0.0, "gt_y": 0.0, "gt_z": 0.0, "gt_qw": q[0], "gt_qx": q[1], "gt_qy": q[2],
                     "gt_qz": q[3], "gt_v": 0.0, "gt_wz": wz_world if abs(wz_world) > 1e-9 else 0.0,
                     "fix_valid": 0.0, "fix_t": 0.0, "fix_x": 0.0, "fix_y": 0.0})
        truth_bias.append(tuple(bias))
        bias = [b + rng.gauss(0, sb) for b in bias]
    generator = {"name": "sim_log.synthetic_tilt", "seed": seed, "shake": list(shake) if shake else None}
    return SimLog(rows, _manifest(generator, imu_dt, noise, Robot(), gravity, 0.0, 0.0), truth_bias)


def add_noise(clean: SimLog, noise: NoiseSpec, seed: int, fix_rate: float = 1.0,
              fix_delay: float = 0.0) -> SimLog:
    """Add seeded sensor noise and position fixes to a clean (noise-free) recording.

    Use this on an Isaac Sim recording whose sensor columns are ideal: one
    expensive simulation run then yields as many independent noisy logs as you
    need for Monte Carlo consistency tests.
    """
    if clean.manifest.get("noise", {}).get("applied_by") not in (None, "none"):
        raise ValueError("log already contains noise")
    rng = random.Random(seed)
    dt = float(clean.manifest["imu_dt"])
    sg, sa = discrete_sigma(noise.gyro_density, dt), discrete_sigma(noise.accel_density, dt)
    sb = bias_step_sigma(noise.gyro_bias_rw, dt)
    bias = list(noise.gyro_bias0)
    rows, truth_bias, pending = [], [], []
    next_fix = clean.rows[0]["t"] + 1.0 / fix_rate if fix_rate > 0 else math.inf
    for row in clean.rows:
        out = dict(row)
        for i, axis in enumerate("xyz"):
            out[f"gyro_{axis}"] = row[f"gyro_{axis}"] + bias[i] + rng.gauss(0, sg)
            out[f"acc_{axis}"] = row[f"acc_{axis}"] + rng.gauss(0, sa)
        out["wheel_l"] = row["wheel_l"] + rng.gauss(0, noise.wheel_sigma)
        out["wheel_r"] = row["wheel_r"] + rng.gauss(0, noise.wheel_sigma)
        t = row["t"]
        if t + 1e-9 >= next_fix:
            pending.append((t + fix_delay, t, row["gt_x"] + rng.gauss(0, noise.fix_sigma), row["gt_y"] + rng.gauss(0, noise.fix_sigma)))
            next_fix += 1.0 / fix_rate
        out.update(fix_valid=0.0, fix_t=0.0, fix_x=0.0, fix_y=0.0)
        if pending and pending[0][0] <= t + 1e-9:
            _, ft, fx, fy = pending.pop(0)
            out.update(fix_valid=1.0, fix_t=ft, fix_x=fx, fix_y=fy)
        rows.append(out)
        truth_bias.append(tuple(bias))
        bias = [b + rng.gauss(0, sb) for b in bias]
    manifest = json.loads(json.dumps(clean.manifest))
    manifest.pop("_header", None)
    manifest["noise"] = dict(noise.as_dict(), applied_by="sim_log.add_noise", seed=seed)
    manifest["fix"] = {"rate_hz": fix_rate, "delay_s": fix_delay}
    return SimLog(rows, manifest, truth_bias)


def gt_yaw(row: dict) -> float:
    return yaw_of((row["gt_qw"], row["gt_qx"], row["gt_qy"], row["gt_qz"]))
