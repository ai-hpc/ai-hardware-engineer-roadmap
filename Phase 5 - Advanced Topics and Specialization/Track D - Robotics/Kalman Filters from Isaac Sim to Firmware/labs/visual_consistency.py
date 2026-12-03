"""How honest the camera-fix EKF is: averaged NEES over noise seeds, for each fix of Part B, Lesson 10.

    python3 visual_consistency.py data/isaac_jetbot_run.csv data/isaac_jetbot_run.json \\
        --landmarks data/isaac_jetbot_run.landmarks.csv --camera data/isaac_jetbot_run.camera.json

Each variant runs the planar EKF with camera fixes on --seeds noisy copies of the recording. The detections are
real; only the gyro and the wheels get seeded noise. At every IMU step it averages NEES on [px, py, θ] over the
seeds. Each variant adds one change to the one before:

    as first built   first-order process noise, every detection, bearing sigma 0.5 mrad
    exact Q          ekf_planar's exact process noise (PlanarParams(exact_q=True))
    edge rule        detections whose board is cut by the image edge left out
    Part B default   bearing sigma landmarks.SIGMA_BEARING (0.7 mrad), what filter_tracks.py uses

An honest filter keeps the averaged NEES inside the band (99%: chi-square with 3 x seeds degrees of freedom, divided
by the seeds) with a mean near 3. Above the band, the filter claims more confidence than it has. Standard library only.
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consistency import averaged_band, fraction_inside, nees  # noqa: E402
from ekf_planar import Event, PlanarEKF, PlanarParams, apply, events_from_log  # noqa: E402
from landmarks import SIGMA_BEARING, read_visual, sigma_range, update_landmark  # noqa: E402
from quat import yaw_of  # noqa: E402
from sim_log import NoiseSpec, add_noise, read_log  # noqa: E402

VARIANTS = [  # (name, exact process noise, keep detections cut by the image edge, bearing sigma in rad)
    ("as first built", False, True, 0.0005),
    ("exact Q", True, True, 0.0005),
    ("edge rule", True, False, 0.0005),
    ("Part B default", True, False, SIGMA_BEARING),
]


def camera_nees(log, visual, seeds, exact_q: bool, sigma_bearing: float) -> dict:
    """Averaged NEES per IMU step (with its times), RMS position error per seed and the gate count."""
    detections, boards, offset = visual
    robot = log.manifest["robot"]
    runs, rms, gated = [], [], 0
    for seed in seeds:
        noisy = add_noise(log, NoiseSpec(), seed=seed, fix_rate=0.0)
        seen = [Event(d["t"], "landmark", (d["id"], d["range"], d["bearing"])) for d in detections]
        events = sorted(events_from_log(noisy.rows, robot["wheel_radius"], robot["track_width"]) + seen,
                        key=lambda e: (e.t, e.kind == "landmark"))
        ekf, truth = PlanarEKF(PlanarParams(exact_q=exact_q)), {r["t"]: r for r in noisy.rows}
        values, times, sq = [], [], 0.0
        for event in events:
            if event.kind == "landmark":
                marker, r, b = event.data
                gated += not update_landmark(ekf, (r, b), boards[marker], offset, sigma_range(r),
                                             sigma_bearing).accepted
                continue
            apply(ekf, event)
            if event.kind == "gyro":
                row = truth[event.t]
                yaw = yaw_of((row["gt_qw"], row["gt_qx"], row["gt_qy"], row["gt_qz"]))
                err = [ekf.x[0] - row["gt_x"], ekf.x[1] - row["gt_y"], math.remainder(ekf.x[2] - yaw, 2 * math.pi)]
                values.append(nees(err, [r[:3] for r in ekf.P[:3]]))
                times.append(event.t)
                sq += err[0] ** 2 + err[1] ** 2
        runs.append(values)
        rms.append(math.sqrt(sq / len(values)))
    return {"t": times, "nees": [sum(v) / len(runs) for v in zip(*runs)], "rms_m": rms, "gated": gated,
            "detections": len(detections), "seeds": len(runs)}


def summary(result: dict) -> dict:
    values, band = result["nees"], averaged_band(3, result["seeds"])
    peak = max(range(len(values)), key=values.__getitem__)
    return {"mean": statistics.fmean(values), "max": values[peak], "max_t": result["t"][peak],
            "inside": fraction_inside(values, band), "rms_m": statistics.fmean(result["rms_m"]), "band": band}


def main(argv=None) -> list[tuple[str, dict]]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("csv")
    parser.add_argument("manifest")
    parser.add_argument("--landmarks", required=True, help="<run>.landmarks.csv from visual_fixes.py")
    parser.add_argument("--camera", required=True, help="the <run>.camera.json that goes with it")
    parser.add_argument("--seeds", type=int, default=10, help="noise seeds 1..N (default 10)")
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    log = read_log(Path(args.csv), Path(args.manifest))
    out = []
    for name, exact_q, keep_cut, sigma_b in VARIANTS:
        visual = read_visual(args.landmarks, args.camera, keep_cut=keep_cut)
        s = summary(camera_nees(log, visual, range(1, args.seeds + 1), exact_q, sigma_b))
        if not out:
            print(f"NEES on [px, py, θ] averaged over {args.seeds} seeds: ideal mean 3, "
                  f"99% band [{s['band'][0]:.2f}, {s['band'][1]:.2f}]")
            print(f"{'variant':16s} {'detections':>10s} {'mean':>6s} {'max':>6s} {'at':>8s} {'inside':>7s} {'RMS':>8s}")
        print(f"{name:16s} {len(visual[0]):10d} {s['mean']:6.2f} {s['max']:6.2f} {s['max_t']:6.2f} s "
              f"{100 * s['inside']:6.0f}% {100 * s['rms_m']:5.2f} cm")
        out.append((name, s))
    return out


if __name__ == "__main__":
    main()
