"""Visual fixes: range and bearing from the robot's camera to landmarks at known positions.

The planar EKF's state is x = [px, py, θ, v, ω, b_g] (ekf_planar.py). A camera sits at `offset` = (ox, oy) in the
chassis frame (m, horizontal). For a landmark at L = (Lx, Ly):

    c = p + R(θ) o                              camera position in the world
    r = |L - c|,   β = atan2(Ly - cy, Lx - cx) - θ

The measurement z = [r, β] is nonlinear in x. The update linearizes it with the analytic Jacobian below, wraps
the bearing innovation to (-π, π], and gates on NIS like every other update in the course. The detections come
from visual_fixes.py; the camera's height and pitch only matter there, when pixels become a range and a bearing.
Standard library only.

    python3 landmarks.py run1.landmarks.csv run1.camera.json    # how far the detections are from the truth
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consistency import gate  # noqa: E402
from kf_linear import UpdateResult, joseph_update  # noqa: E402
from kfmath import add, all_finite, inv_spd, matmul, matvec, transpose, vadd, wrap_angle  # noqa: E402

# Measurement noise chosen from the Isaac recording (visual_fixes.py against the truth, AprilTag corner refinement,
# boards cut by the image edge left out): bearing error 0.23 mrad RMS with no bias; range error +1% on average,
# growing like 0.23 cm x r^2. A board seen again from almost the same place repeats almost the same error, and the
# filter would count each repeat as new information, so R must be wider than the spread of one frame (Lesson 10).
SIGMA_BEARING = 0.0007                      # rad: three times the measured spread; 0.5 mrad is overconfident at rest


def sigma_range(r: float) -> float:
    """Range standard deviation (m): a 1 cm floor, the +1% bias, and the r^2 growth of size-based ranging."""
    return 0.01 + 0.01 * r + 0.0023 * r * r


def read_visual(landmarks_csv, camera_json, keep_cut: bool = False
                ) -> tuple[list[dict], dict[int, tuple[float, float]], tuple[float, float]]:
    """Detections (t, id, range, bearing, ...) from visual_fixes.py, the board positions and the camera offset.

    Detections whose board was cut by the image edge (cut = 1) are left out unless keep_cut."""
    with open(landmarks_csv, newline="") as f:
        rows = [{k: (int(v) if k in ("id", "cut") else float(v)) for k, v in row.items()} for row in csv.DictReader(f)]
    rows = [r for r in rows if keep_cut or not r.get("cut", 0)]
    meta = json.loads(Path(camera_json).read_text())
    boards = {b["id"]: (b["center"][0], b["center"][1]) for b in meta["markers"]["boards"]}
    return rows, boards, tuple(meta["camera_offset_xy"])


def camera_position(x, offset=(0.0, 0.0)) -> tuple[float, float]:
    """World position of a camera mounted at `offset` in the chassis frame."""
    c, s = math.cos(x[2]), math.sin(x[2])
    return x[0] + c * offset[0] - s * offset[1], x[1] + s * offset[0] + c * offset[1]


def range_bearing(x, landmark, offset=(0.0, 0.0)) -> tuple[float, float]:
    """Predicted range (m) and bearing (rad, from the heading, counterclockwise) to a landmark."""
    cx, cy = camera_position(x, offset)
    dx, dy = landmark[0] - cx, landmark[1] - cy
    return math.hypot(dx, dy), wrap_angle(math.atan2(dy, dx) - x[2])


def jacobian(x, landmark, offset=(0.0, 0.0)) -> list[list[float]]:
    """2 x 6 Jacobian of range_bearing with respect to the planar EKF state."""
    c, s = math.cos(x[2]), math.sin(x[2])
    cx, cy = camera_position(x, offset)
    dx, dy = landmark[0] - cx, landmark[1] - cy
    q = dx * dx + dy * dy
    r = math.sqrt(q)
    dcx, dcy = -s * offset[0] - c * offset[1], c * offset[0] - s * offset[1]     # d(camera position)/dθ
    return [[-dx / r, -dy / r, -(dx * dcx + dy * dcy) / r, 0.0, 0.0, 0.0],
            [dy / q, -dx / q, (dy * dcx - dx * dcy) / q - 1.0, 0.0, 0.0, 0.0]]


def update_landmark(ekf, z, landmark, offset=(0.0, 0.0), sigma_r: float = 0.05, sigma_b: float = 0.005,
                    probability: float = 0.999) -> UpdateResult:
    """EKF update of `ekf` (a PlanarEKF) with z = (range, bearing) to `landmark`; gated at `probability`."""
    if not (all_finite(list(z)) and sigma_r > 0 and sigma_b > 0):
        return UpdateResult(False, math.nan, "non_finite")
    h = range_bearing(ekf.x, landmark, offset)
    y = [z[0] - h[0], wrap_angle(z[1] - h[1])]
    hm = jacobian(ekf.x, landmark, offset)
    r = [[sigma_r ** 2, 0.0], [0.0, sigma_b ** 2]]
    s_inv = inv_spd(add(matmul(matmul(hm, ekf.P), transpose(hm)), r))
    nis = sum(y[i] * s_inv[i][j] * y[j] for i in range(2) for j in range(2))
    if nis > gate(2, probability):
        return UpdateResult(False, nis, "gated", tuple(y))
    k = matmul(matmul(ekf.P, transpose(hm)), s_inv)
    ekf.x = vadd(ekf.x, matvec(k, y))
    ekf.x[2] = wrap_angle(ekf.x[2])
    ekf.P = joseph_update(ekf.P, k, hm, r)
    return UpdateResult(True, nis, "ok", tuple(y))


def accuracy(all_rows: list[dict], frames: int) -> list[str]:
    """How far the measurements are from the truth: the numbers to start the filter's R from."""
    rows, cut = [r for r in all_rows if not r["cut"]], [r for r in all_rows if r["cut"]]
    rms = lambda v: math.sqrt(statistics.fmean(x * x for x in v)) if v else math.nan      # noqa: E731
    cut_line = (f"{len(cut)} more cut by the image edge, not used: bearing error RMS "
                f"{rms([1000 * wrap_angle(r['bearing'] - r['bearing_true']) for r in cut]):.2f} mrad, range error RMS "
                f"{100 * rms([r['range'] - r['range_true'] for r in cut]):.1f} cm")
    if not rows:
        return ["no usable markers detected", cut_line]
    db = [1000 * wrap_angle(r["bearing"] - r["bearing_true"]) for r in rows]
    dr = [r["range"] - r["range_true"] for r in rows]
    rel = [100 * e / r["range_true"] for e, r in zip(dr, rows)]
    per_frame = len(rows) / max(frames, 1)
    return [f"{len(rows)} detections in {frames} frames ({per_frame:.2f} per frame), markers "
            f"{sorted({r['id'] for r in rows})}, {min(r['side_px'] for r in rows):.0f}-"
            f"{max(r['side_px'] for r in rows):.0f} px across, {min(r['range_true'] for r in rows):.2f}-"
            f"{max(r['range_true'] for r in rows):.2f} m away",
            f"bearing error: mean {statistics.fmean(db):+.2f} mrad, RMS {rms(db):.2f} mrad",
            f"range error: mean {100 * statistics.fmean(dr):+.2f} cm, RMS {100 * rms(dr):.2f} cm "
            f"({rms(rel):.2f}% of the range, RMS)", cut_line]


def main(argv=None) -> list[str]:
    parser = argparse.ArgumentParser(description="How far the camera detections are from the truth: the numbers "
                                                 "the filter's R starts from.")
    parser.add_argument("landmarks_csv", help="<run>.landmarks.csv from visual_fixes.py")
    parser.add_argument("camera_json", help="the <run>.camera.json that goes with it")
    args = parser.parse_args(argv)
    rows = read_visual(args.landmarks_csv, args.camera_json, keep_cut=True)[0]
    lines = accuracy(rows, len(json.loads(Path(args.camera_json).read_text())["frames"]))
    for line in lines:
        print(line)
    return lines


if __name__ == "__main__":
    main()
