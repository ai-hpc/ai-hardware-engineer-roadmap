"""Visual fixes: find the ArUco boards in the Jetbot camera frames and turn each into a range and a bearing.

    python visual_fixes.py run1.camera.json              # writes run1.landmarks.csv beside it, prints the accuracy
    python visual_fixes.py run1.camera.json --no-refine  # plain ArUco corners: see the bias the refinement removes

Needs OpenCV (cv2) and NumPy. Isaac Sim's Python has both; elsewhere run `pip install opencv-python numpy`. The
filters never import this module: they read the CSV it writes (labs/data ships one).

For each frame, cv2.aruco finds the markers and their four corners, and cv2.solvePnP (IPPE_SQUARE) gives each
marker's position in the camera frame. A marker whose board is cut by the image edge is kept but marked (cut = 1),
and the filters leave it out: the corner refinement needs the white border around the black square, and without it
the Isaac recording's worst detections were off by 1-2 mrad and 9-14 cm. The recorded camera-in-chassis transform moves that into the chassis frame,
and the range and bearing are measured from the camera's horizontal position, the convention of landmarks.py.
The CSV also carries the true range and bearing from the recorded camera pose, the way the sensor log carries
gt_ columns, so you can measure the noise against the truth before you choose the filter's R.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from landmarks import accuracy  # noqa: E402,F401  (stdlib; isaac_record.py calls it as visual_fixes.accuracy)

CV_TO_USD = np.diag([1.0, -1.0, -1.0])      # OpenCV camera (x right, y down, z ahead) -> USD (x right, y up, -z ahead)
COLUMNS = ["t", "id", "range", "bearing", "u", "v", "side_px", "range_true", "bearing_true", "cut"]


def wrap(a: float) -> float:
    return math.remainder(a, 2.0 * math.pi)


def true_range_bearing(camera_to_world, marker_xy) -> tuple[float, float]:
    """Range and bearing from a recorded camera pose (USD row-vector 4x4, looking down -Z) to a marker centre."""
    m = np.asarray(camera_to_world, dtype=float).reshape(4, 4)
    cx, cy = m[3, 0], m[3, 1]
    ahead = -m[2, :3]                                            # the camera's -Z axis in the world
    heading = math.atan2(ahead[1], ahead[0])                     # the camera yaw is the chassis heading
    dx, dy = marker_xy[0] - cx, marker_xy[1] - cy
    return math.hypot(dx, dy), wrap(math.atan2(dy, dx) - heading)


def board_in_picture(corners, image_size, marker_size: float, board_size: float) -> bool:
    """True when the marker's whole board, its white border included, is inside the image.

    corners: the marker's four pixel corners. The white border is (board - marker) / 2 wide; in pixels that is the
    marker's mean side in pixels times (board - marker) / (2 marker)."""
    pts = [(float(x), float(y)) for x, y in corners]
    side_px = sum(math.dist(pts[j], pts[(j + 1) % 4]) for j in range(4)) / 4.0
    border_px = side_px * (board_size - marker_size) / (2.0 * marker_size)
    width, height = image_size
    xs, ys = [x for x, _ in pts], [y for _, y in pts]
    return min(min(xs), width - 1 - max(xs), min(ys), height - 1 - max(ys)) >= border_px


def marker_finder(dictionary_name: str, refine: bool = True):
    """A function image -> (corners, ids) for OpenCV 4.7+ (ArucoDetector) and older releases (detectMarkers).

    refine: AprilTag-style corner refinement. Unrefined corners sit about half a pixel inside the black square, so
    a marker 20-40 px across looks smaller, and so farther away: measured on the Isaac recording, +3 to +6% of the
    range. With this refinement the bias drops to +0.6-0.9% (markers over 30 px) and the bearing error from 0.94 to
    0.26 mrad RMS; plain sub-pixel refinement helps less and makes markers under 30 px worse."""
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    new_api = hasattr(cv2.aruco, "ArucoDetector")
    params = cv2.aruco.DetectorParameters() if new_api else cv2.aruco.DetectorParameters_create()
    if refine:
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
    if new_api:
        finder = cv2.aruco.ArucoDetector(dictionary, params)
        return lambda image: finder.detectMarkers(image)[:2]
    return lambda image: cv2.aruco.detectMarkers(image, dictionary, parameters=params)[:2]


def detect(camera_json: Path, refine: bool = True) -> tuple[list[dict], dict]:
    """Detections as rows of COLUMNS (cut = 1: the board is cut by the image edge), and the camera log."""
    meta = json.loads(Path(camera_json).read_text())
    k = np.array([[meta["intrinsics"]["fx"], 0, meta["intrinsics"]["cx"]],
                  [0, meta["intrinsics"]["fy"], meta["intrinsics"]["cy"]], [0, 0, 1]], dtype=float)
    side = meta["markers"]["marker_size"]
    corners_3d = np.array([[-side / 2, side / 2, 0], [side / 2, side / 2, 0], [side / 2, -side / 2, 0],
                           [-side / 2, -side / 2, 0]], dtype=float)      # ArUco corner order, marker frame
    cam_in_chassis = np.asarray(meta["camera_in_chassis"], dtype=float).reshape(4, 4)
    ox, oy = meta["camera_offset_xy"]
    boards = {b["id"]: b["center"] for b in meta["markers"]["boards"]}
    find = marker_finder(meta["markers"]["dictionary"], refine)
    rows = []
    for frame in meta["frames"]:
        image = cv2.imread(str(Path(camera_json).parent / frame["file"]), cv2.IMREAD_GRAYSCALE)
        corners, ids = find(image)
        if ids is None:
            continue
        for c, marker in zip(corners, ids.flatten()):
            marker = int(marker)
            if marker not in boards:                             # not one of ours: no known position
                continue
            pts = c.reshape(4, 2).astype(float)
            side_px = float(np.mean([np.linalg.norm(pts[j] - pts[(j + 1) % 4]) for j in range(4)]))
            inside = board_in_picture(pts, meta["image_size"], side, meta["markers"]["board_size"])
            ok, _, tvec = cv2.solvePnP(corners_3d, pts, k, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            in_chassis = np.append(CV_TO_USD @ tvec.reshape(3), 1.0) @ cam_in_chassis
            dx, dy = in_chassis[0] - ox, in_chassis[1] - oy
            r_true, b_true = true_range_bearing(frame["camera_to_world"], boards[marker])
            centre = pts.mean(axis=0)
            rows.append({"t": frame["t"], "id": marker, "range": math.hypot(dx, dy), "bearing": math.atan2(dy, dx),
                         "u": float(centre[0]), "v": float(centre[1]),
                         "side_px": side_px,
                         "range_true": r_true, "bearing_true": b_true, "cut": int(not inside)})
    return rows, meta


def write_landmarks(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=COLUMNS)
        out.writeheader()
        for row in rows:
            out.writerow({key: (f"{row[key]:.6f}" if isinstance(row[key], float) else row[key]) for key in COLUMNS})


def main(argv=None) -> list[dict]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("camera_json", help="the <run>.camera.json that isaac_record.py --camera writes")
    parser.add_argument("--out", help="landmark CSV (default: <run>.landmarks.csv beside the JSON)")
    parser.add_argument("--no-refine", action="store_true", help="no AprilTag corner refinement")
    args = parser.parse_args(argv)
    path = Path(args.camera_json)
    rows, meta = detect(path, refine=not args.no_refine)
    out = Path(args.out) if args.out else path.with_name(path.name.replace(".camera.json", ".landmarks.csv"))
    write_landmarks(rows, out)
    for line in accuracy(rows, len(meta["frames"])):
        print(line)
    print(f"wrote {out}")
    return rows


if __name__ == "__main__":
    main()
