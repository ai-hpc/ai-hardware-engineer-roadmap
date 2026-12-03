"""Run the course's filters on a kf-sim-log/1 recording (Isaac Sim or synthetic) and report what they did.

    python3 filters_on_log.py run1.csv run1.json [--seeds 10] [--json report.json]
    python3 filters_on_log.py --synthetic                  # the same report on sim_log.synthetic_drive

A clean (noise-free) recording gets seeded noise from sim_log.add_noise once per seed, so one simulator
run becomes a Monte Carlo set; a log that already has noise is filtered as it is. The report covers:

* the validator's findings and the wheel geometry the log implies (least squares against the truth);
* the planar EKF (Lecture 05): NEES on [px, py, yaw] against the averaged chi-square band (Lecture 07),
  errors and gate counts, once with the manifest's wheel geometry and once with the calibrated one;
* the attitude ESKF (Lecture 06) on the same drive: as is, with WheelAcceleration, and with accelerometer
  updates skipped while the wheels report motion.
Standard library only; runs with any Python 3.10+, including Isaac Sim's.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consistency import averaged_band, fraction_inside, nees  # noqa: E402
from ekf_planar import PlanarEKF, PlanarParams, apply, events_from_log  # noqa: E402
from eskf_attitude import AttitudeESKF, AttitudeParams, WheelAcceleration  # noqa: E402
from kfmath import wrap_angle  # noqa: E402
from quat import q_to_rotmat, yaw_of  # noqa: E402
from sim_log import NoiseSpec, add_noise, read_log, synthetic_drive, validate  # noqa: E402


def _q(row: dict):
    return (row["gt_qw"], row["gt_qx"], row["gt_qy"], row["gt_qz"])


def calibrate(rows: list[dict], radius: float) -> tuple[float | None, float | None]:
    """Wheel radius and track width that best explain the true speed and yaw rate (least squares)."""
    moving = [r for r in rows if abs(r["gt_v"]) > 0.05]
    turning = [r for r in rows if abs(r["gt_wz"]) > 0.05]
    r_fit = b_fit = None
    if moving:
        mean_w = [0.5 * (r["wheel_l"] + r["wheel_r"]) for r in moving]
        r_fit = sum(r["gt_v"] * w for r, w in zip(moving, mean_w)) / sum(w * w for w in mean_w)
    if turning:
        rad = r_fit or radius
        diff = [rad * (r["wheel_r"] - r["wheel_l"]) for r in turning]
        b_fit = sum(d * r["gt_wz"] for d, r in zip(diff, turning)) / sum(r["gt_wz"] ** 2 for r in turning)
    return r_fit, b_fit


def planar(log, radius: float, track: float) -> dict:
    ekf, by_time = PlanarEKF(PlanarParams()), {r["t"]: r for r in log.rows}
    values, pos_err, yaw_err = [], [], []
    rejected = {"wheels": 0, "gyro": 0, "fix": 0}
    for event in events_from_log(log.rows, radius, track):
        result = apply(ekf, event)
        if result is not None and not result.accepted:
            rejected[event.kind] += 1
        if event.kind == "gyro":
            row = by_time[event.t]
            err = [ekf.x[0] - row["gt_x"], ekf.x[1] - row["gt_y"], wrap_angle(ekf.x[2] - yaw_of(_q(row)))]
            values.append(nees(err, [r[:3] for r in ekf.P[:3]]))
            pos_err.append(math.hypot(err[0], err[1]))
            yaw_err.append(err[2])
    return {"nees": values, "pos_err": pos_err, "yaw_err": yaw_err, "rejected": rejected}


def attitude(log, mode: str, radius: float, track: float, gravity: float) -> dict:
    rows = log.rows
    f = AttitudeESKF(AttitudeParams(gravity=gravity), q0=_q(rows[0]))
    wheels, tilt_sq, reasons = WheelAcceleration(radius), 0.0, {}
    for prev, row in zip(rows, rows[1:]):
        dt = row["t"] - prev["t"]
        f.predict((row["gyro_x"], row["gyro_y"], row["gyro_z"]), dt)
        linear = wheels.update(row["wheel_l"], row["wheel_r"], dt, row["gyro_z"] - f.b[2])
        v = radius * 0.5 * (row["wheel_l"] + row["wheel_r"])
        w = radius * (row["wheel_r"] - row["wheel_l"]) / track
        if mode == "motion_gate" and (abs(v) > 0.02 or abs(w) > 0.05):
            reasons["skipped_moving"] = reasons.get("skipped_moving", 0) + 1
        else:
            res = f.update_accel((row["acc_x"], row["acc_y"], row["acc_z"]),
                                 linear if mode == "wheel_accel" else (0.0, 0.0, 0.0))
            reasons[res.reason] = reasons.get(res.reason, 0) + 1
        up, up_true = q_to_rotmat(f.q)[2], q_to_rotmat(_q(row))[2]
        tilt_sq += math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(up, up_true))))) ** 2
    yaw_error = wrap_angle(yaw_of(f.q) - yaw_of(_q(rows[-1])))
    return {"tilt_rms_mrad": 1000 * math.sqrt(tilt_sq / (len(rows) - 1)),
            "yaw_error_deg": math.degrees(yaw_error),
            "yaw_error_over_sigma": abs(yaw_error) / math.sqrt(f.world_axis_variance(2)),
            "vertical_bias_estimate": f.b[2], "updates": reasons}


def rms(values) -> float:
    return math.sqrt(statistics.fmean(v * v for v in values))


def summarize_planar(runs: list[dict]) -> dict:
    m = len(runs)
    average = [sum(v) / m for v in zip(*[r["nees"] for r in runs])]
    band = averaged_band(3, m)
    return {"runs": m, "nees_mean": statistics.fmean(average), "nees_max": max(average),
            "fraction_in_band": fraction_inside(average, band), "band": list(band),
            "position_rmse_m": statistics.fmean(rms(r["pos_err"]) for r in runs),
            "final_position_error_m": statistics.fmean(r["pos_err"][-1] for r in runs),
            "yaw_rmse_deg": math.degrees(statistics.fmean(rms(r["yaw_err"]) for r in runs)),
            "rejected": {k: sum(r["rejected"][k] for r in runs) for k in runs[0]["rejected"]}}


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("csv", nargs="?")
    parser.add_argument("manifest", nargs="?")
    parser.add_argument("--synthetic", action="store_true", help="use sim_log.synthetic_drive instead of a file")
    parser.add_argument("--seeds", type=int, default=10, help="noise seeds for a clean log (Monte Carlo runs)")
    parser.add_argument("--attitude-runs", type=int, default=3)
    parser.add_argument("--fix-rate", type=float, default=1.0, help="position fixes per second added to a clean log")
    parser.add_argument("--json", help="also write the report here")
    args = parser.parse_args(argv)

    report: dict = {}
    if args.synthetic:
        logs = [synthetic_drive(seed=s) for s in range(1, args.seeds + 1)]
        report["source"] = "sim_log.synthetic_drive"
        report["findings"] = [[f.code, f.detail] for f in validate(logs[0])]
        truth_rows = logs[0].rows
    else:
        if not (args.csv and args.manifest):
            parser.error("give CSV and MANIFEST, or --synthetic")
        log = read_log(Path(args.csv), Path(args.manifest))
        report["source"] = args.csv
        report["findings"] = [[f.code, f.detail] for f in validate(log)]
        truth_rows = log.rows
        if log.manifest.get("noise", {}).get("applied_by") in (None, "none"):
            logs = [add_noise(log, NoiseSpec(), seed=s, fix_rate=args.fix_rate) for s in range(1, args.seeds + 1)]
        else:
            logs = [log]
    robot = logs[0].manifest["robot"]
    radius, track = robot["wheel_radius"], robot["track_width"]
    r_fit, b_fit = calibrate(truth_rows, radius)
    report["geometry"] = {"manifest_radius": radius, "manifest_track": track,
                          "calibrated_radius": r_fit, "calibrated_track": b_fit}
    report["planar"] = summarize_planar([planar(lg, radius, track) for lg in logs])
    if r_fit and b_fit:
        report["planar_calibrated"] = summarize_planar([planar(lg, r_fit, b_fit) for lg in logs])
    gravity = float(logs[0].manifest.get("gravity", 9.81))
    some = logs[: max(1, min(args.attitude_runs, len(logs)))]
    for mode in ("as_is", "wheel_accel", "motion_gate"):
        runs = [attitude(lg, mode, r_fit or radius, b_fit or track, gravity) for lg in some]
        report[f"attitude_{mode}"] = {
            "tilt_rms_mrad": [round(r["tilt_rms_mrad"], 2) for r in runs],
            "yaw_error_over_sigma": [round(r["yaw_error_over_sigma"], 2) for r in runs],
            "yaw_error_deg": [round(r["yaw_error_deg"], 2) for r in runs],
            "vertical_bias_estimate": [round(r["vertical_bias_estimate"], 4) for r in runs],
            "updates_run1": runs[0]["updates"]}
    print_report(report)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def print_report(report: dict) -> None:
    g = report["geometry"]
    print(f"log: {report['source']}")
    print("validator:", "no findings" if not report["findings"] else "; ".join(c for c, _ in report["findings"]))
    if g["calibrated_radius"] and g["calibrated_track"]:
        print(f"wheel geometry from the truth: radius {g['calibrated_radius']:.5f} m "
              f"({100 * (g['calibrated_radius'] / g['manifest_radius'] - 1):+.1f}% vs manifest), "
              f"track {g['calibrated_track']:.5f} m ({100 * (g['calibrated_track'] / g['manifest_track'] - 1):+.1f}%)")
    for key, label in (("planar", "manifest geometry"), ("planar_calibrated", "calibrated geometry")):
        if key in report:
            p = report[key]
            print(f"planar EKF, {label}, {p['runs']} runs: NEES mean {p['nees_mean']:.2f} (3 is ideal), "
                  f"max {p['nees_max']:.2f}, {100 * p['fraction_in_band']:.0f}% inside [{p['band'][0]:.2f}, "
                  f"{p['band'][1]:.2f}]; position RMSE {p['position_rmse_m']:.3f} m, yaw RMSE "
                  f"{p['yaw_rmse_deg']:.2f} deg; rejected {p['rejected']}")
    for mode in ("as_is", "wheel_accel", "motion_gate"):
        a = report[f"attitude_{mode}"]
        print(f"attitude ESKF, {mode:11s}: tilt RMS {a['tilt_rms_mrad']} mrad, |yaw error|/sigma "
              f"{a['yaw_error_over_sigma']}, vertical bias estimate {a['vertical_bias_estimate']} rad/s")


if __name__ == "__main__":
    main()
