"""The tracks the Isaac Sim window draws: truth, dead reckoning and the planar EKF on one noisy copy of a log.

    python3 filter_tracks.py run1.csv run1.json              # the numbers isaac_record.py --gui prints
    python3 filter_tracks.py run1.csv run1.json --p0 0.001   # the EKF told where it starts (1 mm, 1 mrad)
    python3 filter_tracks.py run1.csv run1.json --fix-rate 0 # no fixes: the EKF is dead reckoning
    python3 filter_tracks.py --synthetic --seed 3            # no simulator: sim_log.synthetic_drive

A clean (noise-free) recording gets seeded noise and position fixes from sim_log.add_noise; a log that already
has noise is used as it is. The planar EKF of Lecture 05 then runs three ways on the same events:

* ekf: the filter as configured, its initial position (m) and heading (rad) standard deviation set by --p0
  (0.1 is ekf_planar.default_p0);
* known_start: the same filter told its start to 1 mm and 1 mrad (--p0 0.001);
* dead_reckoning: the same filter without the position fixes (wheels and gyro only).

isaac_record.py --gui draws these tracks, the fixes and the EKF's 95% uncertainty ellipse into the scene.
Standard library only; runs with any Python 3.10+, including Isaac Sim's.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ekf_planar import Event, PlanarEKF, PlanarParams, apply, default_p0, events_from_log  # noqa: E402
from landmarks import SIGMA_BEARING, read_visual, sigma_range, update_landmark  # noqa: E402
from sim_log import NoiseSpec, add_noise, read_log, synthetic_drive  # noqa: E402

CHI2_2DOF_95 = 5.991464547107979    # a 2-D Gaussian puts 95% of its mass inside this squared Mahalanobis radius


def ellipse(cx: float, cy: float, pxx: float, pxy: float, pyy: float, k: float = CHI2_2DOF_95,
            n: int = 32) -> list[tuple[float, float]]:
    """Closed polyline of {p : (p - c)^T P^-1 (p - c) = k} for the 2x2 covariance P (k = 5.991: 95%)."""
    mean, half_diff = 0.5 * (pxx + pyy), 0.5 * (pxx - pyy)
    root = math.hypot(half_diff, pxy)
    major, minor = math.sqrt(k * (mean + root)), math.sqrt(k * max(mean - root, 0.0))
    angle = 0.5 * math.atan2(2.0 * pxy, pxx - pyy)                 # direction of the major axis
    c, s = math.cos(angle), math.sin(angle)
    points = []
    for i in range(n + 1):
        u = 2.0 * math.pi * i / n
        a, b = major * math.cos(u), minor * math.sin(u)
        points.append((cx + a * c - b * s, cy + a * s + b * c))
    return points


def semi_major(pxx: float, pxy: float, pyy: float, k: float = CHI2_2DOF_95) -> float:
    """Longest radius (m) of that ellipse."""
    return math.sqrt(k * (0.5 * (pxx + pyy) + math.hypot(0.5 * (pxx - pyy), pxy)))


def _ekf(p0_sigma: float, exact_q: bool = False) -> PlanarEKF:
    p0 = default_p0()
    for i in range(3):                       # px, py (m) and heading (rad)
        p0[i][i] = p0_sigma ** 2
    return PlanarEKF(PlanarParams(exact_q=exact_q), p0=p0)


def filter_tracks(log, seed: int = 1, fix_rate: float = 1.0, p0: float = 0.1, every: int = 4, visual=None,
                  exact_q: bool | None = None) -> dict:
    """Run the three filters on one noisy copy of `log`; tracks are sampled every `every` IMU samples.

    visual: (detections, boards, camera offset) from landmarks.read_visual. The camera's range and bearing to the
    ArUco boards then replace the position fixes (no fixes are added), with landmarks.SIGMA_BEARING and
    landmarks.sigma_range as the measurement noise. The detections are real, not seeded: only the other sensors
    get noise from `seed`.
    exact_q: the process noise of all three filters (ekf_planar.process_noise). None: the exact one with camera
    fixes, which are precise enough to see the first-order one's half-step heading lag, and first-order otherwise."""
    exact = bool(visual) if exact_q is None else exact_q
    clean = log.manifest.get("noise", {}).get("applied_by") in (None, "none")
    noisy = add_noise(log, NoiseSpec(), seed=seed, fix_rate=0.0 if visual else fix_rate) if clean else log
    robot = noisy.manifest["robot"]
    events = events_from_log(noisy.rows, robot["wheel_radius"], robot["track_width"])
    if visual:
        detections, boards, offset = visual
        seen = [Event(d["t"], "landmark", (d["id"], d["range"], d["bearing"])) for d in detections if d["id"] in boards]
        events = sorted(events + seen, key=lambda e: (e.t, e.kind == "landmark"))    # after the row's own sensors
    filters = {"ekf": _ekf(p0, exact), "known_start": _ekf(0.001, exact),
               "dead_reckoning": PlanarEKF(PlanarParams(exact_q=exact))}
    truth = {r["t"]: (r["gt_x"], r["gt_y"]) for r in noisy.rows}
    out = {"t": [], "truth": [], "ekf_cov": [], "fixes": [], "rays": [], **{name: [] for name in filters}}
    sq = {name: 0.0 for name in filters}
    samples, first_fix = 0, None
    for event in events:
        correction = event.kind in ("fix", "landmark")
        if correction:
            before = semi_major(*_cov(filters["ekf"]))
        for name, f in filters.items():
            if correction and name == "dead_reckoning":          # dead reckoning never sees a position measurement
                continue
            if event.kind == "landmark":
                marker, r, b = event.data
                result = update_landmark(f, (r, b), boards[marker], offset, sigma_range(r), SIGMA_BEARING)
                if name == "ekf":
                    out["rays"].append((event.t, marker, result.accepted))
            else:
                apply(f, event)
        if event.kind == "fix":
            out["fixes"].append((event.t, event.data[0], event.data[1]))
        if correction and first_fix is None:
            first_fix = (event.t, before, semi_major(*_cov(filters["ekf"])))
        if event.kind == "gyro":
            gx, gy = truth[event.t]
            for name, f in filters.items():
                sq[name] += (f.x[0] - gx) ** 2 + (f.x[1] - gy) ** 2
            if samples % every == 0:
                out["t"].append(event.t)
                out["truth"].append((gx, gy))
                out["ekf_cov"].append(_cov(filters["ekf"]))
                for name, f in filters.items():
                    out[name].append((f.x[0], f.x[1]))
            samples += 1
    out["rms_m"] = {name: math.sqrt(sq[name] / samples) for name in filters}
    out["ellipse_m"] = {"start": semi_major(*out["ekf_cov"][0]), "end": semi_major(*_cov(filters["ekf"]))}
    if first_fix:
        out["ellipse_m"].update(first_fix_t=first_fix[0], before_first_fix=first_fix[1], after_first_fix=first_fix[2])
    out["settings"] = {"seed": seed if clean else None, "fix_rate": (0.0 if visual else fix_rate) if clean else None,
                       "p0": p0, "noise_from": "sim_log.add_noise" if clean else "the log", "visual": bool(visual),
                       "exact_q": exact}
    if visual:
        out["boards"] = visual[1]
    return out


def _cov(f: PlanarEKF) -> tuple[float, float, float]:
    return f.P[0][0], f.P[0][1], f.P[1][1]


def report(tracks: dict) -> list[str]:
    s, rms, e = tracks["settings"], tracks["rms_m"], tracks["ellipse_m"]
    if s.get("visual"):
        rays = tracks["rays"]
        first = (f"noise seed {s['seed']} on the other sensors" if s["seed"] is not None else "noise as recorded")
        lines = [f"camera fixes: {len(rays)} detections of {len({m for _, m, _ in rays})} ArUco boards, "
                 f"{sum(1 for *_, ok in rays if not ok)} refused by the gate; {first}, EKF P0 sigma {s['p0']:g}, "
                 f"{'exact' if s['exact_q'] else 'first-order'} process noise"]
    else:
        noise = (f"noise seed {s['seed']}, fixes at {s['fix_rate']:g} Hz" if s["seed"] is not None
                 else "noise and fixes as recorded")
        lines = [f"{noise}, EKF P0 sigma {s['p0']:g} (m and rad); {len(tracks['fixes'])} fixes"
                 + ("; exact process noise" if s["exact_q"] else "")]
    lines.append(f"RMS position error against the truth: dead reckoning {100 * rms['dead_reckoning']:.1f} cm, "
                 f"EKF {100 * rms['ekf']:.1f} cm, EKF told its start (1 mm, 1 mrad) {100 * rms['known_start']:.1f} cm")
    if "before_first_fix" in e:
        which = "camera fix" if s.get("visual") else "fix"
        lines.append(f"EKF 95% position ellipse, longest radius: {100 * e['start']:.1f} cm at the start, "
                     f"{100 * e['before_first_fix']:.1f} cm just before the first {which} (t = {e['first_fix_t']:.2f} s), "
                     f"{100 * e['after_first_fix']:.1f} cm just after it, {100 * e['end']:.1f} cm at the end")
    else:
        lines.append(f"EKF 95% position ellipse, longest radius: {100 * e['start']:.1f} cm at the start, "
                     f"{100 * e['end']:.1f} cm at the end (no fixes)")
    return lines


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("csv", nargs="?")
    parser.add_argument("manifest", nargs="?")
    parser.add_argument("--synthetic", action="store_true", help="use sim_log.synthetic_drive instead of a file")
    parser.add_argument("--seed", type=int, default=1, help="noise seed")
    parser.add_argument("--fix-rate", type=float, default=1.0, help="position fixes per second (0: none)")
    parser.add_argument("--p0", type=float, default=0.1,
                        help="EKF initial position (m) and heading (rad) standard deviation; 0.1 is default_p0")
    parser.add_argument("--landmarks", help="camera fixes instead of position fixes: <run>.landmarks.csv "
                                            "(visual_fixes.py), with --camera <run>.camera.json")
    parser.add_argument("--camera", help="the <run>.camera.json that goes with --landmarks")
    parser.add_argument("--q", choices=("auto", "first-order", "exact"), default="auto",
                        help="process noise: exact with --landmarks, first-order otherwise (auto)")
    parser.add_argument("--json", help="also write the summary here")
    args = parser.parse_args(argv)
    if args.synthetic and args.fix_rate <= 0:
        parser.error("--synthetic needs --fix-rate > 0 (synthetic_drive always makes fixes); use a recording for 0")
    if bool(args.landmarks) != bool(args.camera):
        parser.error("--landmarks and --camera go together")
    if args.synthetic:
        log = synthetic_drive(seed=args.seed, fix_rate=args.fix_rate)
    elif args.csv and args.manifest:
        log = read_log(Path(args.csv), Path(args.manifest))
    else:
        parser.error("give CSV and MANIFEST, or --synthetic")
    visual = read_visual(args.landmarks, args.camera) if args.landmarks else None
    exact_q = {"auto": None, "first-order": False, "exact": True}[args.q]
    tracks = filter_tracks(log, seed=args.seed, fix_rate=args.fix_rate, p0=args.p0, visual=visual, exact_q=exact_q)
    for line in report(tracks):
        print(line)
    summary = {k: tracks[k] for k in ("settings", "rms_m", "ellipse_m")}
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=1) + "\n")
    return tracks


if __name__ == "__main__":
    main()
