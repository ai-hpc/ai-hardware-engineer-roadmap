"""Record a clean sensor log from Isaac Sim 6.x for the Kalman labs.

Executed on Isaac Sim 6.1.0 (source build 6.1.0-rc.26, Windows 11, RTX 4060 8 GB) on December 2, 2026, with the
Jetbot preset below. Run it with Isaac Sim's own Python (python.sh on Linux, python.bat on Windows):

    python.sh isaac_record.py --out run1                                 # Jetbot from the asset server
    python.sh isaac_record.py --assets-root /data/isaac-6.1 --out run1   # Jetbot from a local mirror
    python.sh isaac_record.py --gui --out run1                           # watch it in the Isaac Sim window

For another differential-drive robot pass --robot-usd, --body-path, --left-joint, --right-joint, --wheel-radius
and --track-width (open the asset in the GUI and copy them). What the script does, and why:

* Spawns the robot with its lowest collider 2 mm above the ground and lets it settle (--settle). At the asset
  origin the Jetbot's wheels start 3.4 cm inside the ground, and the solver flips it onto its tail.
* Takes every *rate* from the chassis pose. With PhysX's TGS solver (Isaac's default) the resting Jetbot chassis
  reports a 0.095 rad/s pitch rate and 8 mm/s of climb it never performs, and the IMU, which reads the body's
  velocity, reports them too (sim_log.validate flags it: gyro_attitude_mismatch). The PGS solver reports
  consistent rates, but its contact chatter puts 1-5 m/s^2 on the resting accelerometer. So the script keeps
  TGS, uses the IMU's accelerometer, and differences the pose for the gyro and the true speed and yaw rate.
  The wheel joints' reported velocities carry the same artifact (2.5 mm/s of forward speed at rest and a
  0.003 rad/s turn), so the wheel rates are differenced joint angles, which is what an encoder counts.
* Steps physics directly at --dt and reads the IMU, wheel joints and chassis pose after every step, so the
  log has exactly one row per physics step, stamped with simulation time.
* Drives sim_log.DEFAULT_PROFILE (x --speed-scale) through a first-order command lag (--lag), the same motion
  model as sim_log.synthetic_drive. Refuses a profile that asks the wheels for more than 95% of their joint
  velocity limit: the Jetbot's is 720 deg/s (0.42 m/s), and above it both wheels clamp to the same speed, so
  every turn becomes a straight line in a log that still passes the validator. It also records how well the
  robot followed the commands.
* Writes *ideal* sensors: IMU specific force (+g at rest), body rate (from the pose; --gyro imu for the IMU's),
  wheel joint rates, and the chassis pose as ground truth. Add noise afterwards, seeded, with sim_log.add_noise.
* Refuses to save a log whose static accelerometer reading is not +g along body z, then runs sim_log.validate.
* Writes everything before SimulationApp.close(): in Isaac Sim 6.x close() ends the Python process, so code
  after it never runs.
* With --gui it opens the Isaac Sim window and drives down an aisle of Isaac's Simple Warehouse (--env).
  The warehouse is scenery only: before play the script strips the physics schemas from every layer that
  composes it, so PhysX never sees it. The camera follows the robot while the drive plays with its true
  path drawn in green, at real time or slower when rendering cannot keep up (a frame every 15 ms of
  simulated time; on the RTX 4060 the 21 s drive took about 35 s). Then the camera frames the whole path,
  Lecture 05's planar EKF runs on one seeded noisy copy of the log (filter_tracks.py; --overlay-seed,
  --overlay-fix-rate, --overlay-p0), and the script draws the position fixes (yellow), wheels + gyro dead
  reckoning (red) and the EKF (blue) with its 95% position ellipse. Until the window is closed, the robot then
  replays the drive (same commands, not recorded) while the filter is redrawn as it was at each moment: the
  ellipse grows between fixes and shrinks at each one. App updates only render (physics steps only through
  SimulationManager.step), so the log is the same as a headless run's. Start it from the desktop: a window
  opened from an SSH session is invisible.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import statistics
import sys
import time
import traceback
from pathlib import Path

JETBOT = "/Isaac/Robots/NVIDIA/Jetbot/jetbot.usd"
CAMERA_PRIM = "chassis/rgb_camera/jetbot_camera"   # the Jetbot's own camera, under --robot-path
CAMERA_SIZE, CAMERA_PERIOD = (1280, 720), 0.1      # pixels; seconds between captures (10 Hz)
BOARDS = {  # ArUco id: (x, y, facing in deg), in the world frame, where the drive starts at the origin facing +x;
    # chosen so at least two are in view in every frame of the default drive (two sit on the rack face)
    0: (3.56, 1.26, 180.0), 1: (3.41, 3.32, -140.0), 2: (1.41, 3.82, -100.0),
    3: (-0.95, 2.40, 0.0), 4: (-0.95, 4.00, 0.0), 5: (2.56, 4.03, -120.0)}
BOARD_SIZE, BOARD_CENTRE_Z = 0.40, 0.30            # m; the black marker is 2/3 of the board, inside a white margin
# Camera views: (azimuth, elevation (deg) of the eye seen from the aim point; distance in planned-path sizes; aim
# point's offset along x and height (m) from the path's centre). OVERHEAD frames the whole path from behind and above.
OVERHEAD = (-90.0, 54.0, 1.86, 0.0, 0.0)
ENVIRONMENTS = {  # --env name: (USD under the assets root, where the drive starts in it (m), camera view)
    # in front of the racks along the west wall, pallets on three shelf levels behind the drive; the view shows the
    # whole path and the racks to 3 m (checked by projecting both through the default 60-degree lens)
    "warehouse": ("/Isaac/Environments/Simple_Warehouse/warehouse.usd", (-7.6, 2.0), (35.0, 45.0, 2.4, -0.5, 1.0)),
    "grid": ("/Isaac/Environments/Grid/default_environment.usd", (0.0, 0.0), OVERHEAD),
}

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--robot-usd", help="robot USD path or URL (default: the Jetbot under the assets root)")
parser.add_argument("--assets-root", help="assets root to use instead of the server's (a local mirror)")
parser.add_argument("--robot-path", default="/World/Robot")
parser.add_argument("--body-path", default="/World/Robot/chassis", help="rigid body that carries the IMU")
parser.add_argument("--left-joint", default="left_wheel_joint")
parser.add_argument("--right-joint", default="right_wheel_joint")
parser.add_argument("--wheel-radius", type=float, default=0.0335, help="m (Jetbot wheel collider radius)")
parser.add_argument("--track-width", type=float, default=0.1204, help="m (Jetbot wheel collider spacing)")
parser.add_argument("--dt", type=float, default=0.005, help="physics and IMU period (s)")
parser.add_argument("--lag", type=float, default=0.3, help="first-order command lag (s)")
parser.add_argument("--speed-scale", type=float, default=0.6,
                    help="multiplies the profile's speeds and rates; 0.6 keeps the Jetbot's wheels under their "
                         "720 deg/s joint limit (at 1.0 both wheels clamp and the robot drives straight through turns)")
parser.add_argument("--settle", type=float, default=1.0, help="physics time before t = 0 (s)")
parser.add_argument("--solver", choices=("TGS", "PGS"), default="TGS",
                    help="PhysX solver: TGS (Isaac's default) gives a smooth accelerometer but reported body rates "
                         "with a resting-contact artifact; PGS the reverse (see the module docstring)")
parser.add_argument("--gyro", choices=("pose", "imu"), default="pose",
                    help="pose: body rate from consecutive chassis orientations (consistent with the ground truth); "
                         "imu: the IMU sensor's angular velocity, artifact included")
parser.add_argument("--wheels", choices=("angle", "velocity"), default="angle",
                    help="angle: wheel rates from differenced joint angles, as an encoder measures them; velocity: "
                         "the joints' reported velocities, which inherit the chassis's phantom pitch rate")
parser.add_argument("--out", default="isaac_run")
parser.add_argument("--gui", action="store_true",
                    help="open the Isaac Sim window: the drive plays (at real time or slower) with its path drawn, "
                         "then the planar EKF's estimate is drawn over it; the log is the same as a headless run's")
parser.add_argument("--hold", type=float, default=0.0,
                    help="with --gui: replay the drive for this many seconds after it, then close the window "
                         "(default: replay until you close it)")
parser.add_argument("--snapshot", help="with --gui: save the final view to this PNG file")
parser.add_argument("--env", help="with --gui or --camera: scenery around the drive: warehouse (the default), grid, a "
                                  "USD path, or none. Its physics is stripped first, so it cannot change the log")
parser.add_argument("--camera", action="store_true",
                    help="also record the Jetbot's own camera at 10 Hz with six ArUco boards around the drive, then "
                         "detect them (visual_fixes.py): <out>.camera.json, <out>_camera/, <out>.landmarks.csv. "
                         "Needs OpenCV in Isaac Sim's Python; the sensor log does not change. With --gui, the window "
                         "then shows the EKF with these camera fixes instead of position fixes")
parser.add_argument("--overlay-seed", type=int, help="with --gui: noise seed of the copy the drawn filters run on (1)")
parser.add_argument("--overlay-fix-rate", type=float,
                    help="with --gui: position fixes per second for it (1.0; 0: none)")
parser.add_argument("--overlay-p0", type=float,
                    help="with --gui: the drawn EKF's initial position (m) and heading (rad) standard deviation (0.1)")
args = parser.parse_args()
overlay_args = (args.overlay_seed, args.overlay_fix_rate, args.overlay_p0)
if (args.hold or args.snapshot or any(a is not None for a in overlay_args)) and not args.gui:
    parser.error("--hold, --snapshot and --overlay-* need --gui")
if args.env and not (args.gui or args.camera):
    parser.error("--env needs --gui or --camera (it is scenery for what renders)")
if args.camera and args.overlay_fix_rate is not None:
    parser.error("--overlay-fix-rate does nothing with --camera: the camera fixes replace the position fixes")
OVERLAY = {"seed": 1 if args.overlay_seed is None else args.overlay_seed,
           "fix_rate": 1.0 if args.overlay_fix_rate is None else args.overlay_fix_rate,
           "p0": 0.1 if args.overlay_p0 is None else args.overlay_p0}
if args.snapshot and Path(args.snapshot).exists():
    parser.error(f"--snapshot {args.snapshot} exists: pick another file")

from isaacsim import SimulationApp  # noqa: E402  (must be created before other isaacsim imports)

simulation_app = SimulationApp({"headless": not args.gui})

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
from isaacsim.core.experimental.objects import GroundPlane  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.sensors.experimental.physics import IMU, IMUSensor  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from filter_tracks import ellipse, filter_tracks, report  # noqa: E402
from landmarks import read_visual  # noqa: E402
from quat import q_conj, q_mul, q_to_rotvec, rotate, yaw_of  # noqa: E402
from sim_log import DEFAULT_PROFILE, SCHEMA, SimLog, gyro_attitude_rate_error, validate, write_log  # noqa: E402


def central(values: list[tuple], dt: float, diff) -> list[tuple[float, ...]]:
    """Rate at each sample: average of the interval rates on both sides (one-sided at the ends)."""
    step = [tuple(c / dt for c in diff(a, b)) for a, b in zip(values, values[1:])]
    padded = [step[0]] + step + [step[-1]]
    return [tuple(0.5 * (u + v) for u, v in zip(padded[k], padded[k + 1])) for k in range(len(values))]


def rates_from_poses(rows: list[dict], dt: float):
    """Body rate (rad/s, body frame) and world velocity (m/s) from the chassis pose by central differences."""
    q = [(r["gt_qw"], r["gt_qx"], r["gt_qy"], r["gt_qz"]) for r in rows]
    p = [(r["gt_x"], r["gt_y"], r["gt_z"]) for r in rows]
    body_rates = central(q, dt, lambda a, b: q_to_rotvec(q_mul(q_conj(a), b)))
    velocities = central(p, dt, lambda a, b: tuple(bi - ai for ai, bi in zip(a, b)))
    return body_rates, velocities


def assets_root() -> str:
    if args.assets_root:
        return args.assets_root.replace("\\", "/").rstrip("/")
    from isaacsim.storage.native import get_assets_root_path

    # skip_check: the check stats the server's *folders*, which fails behind some networks (it returned
    # ERROR_CONNECTION on the test machine) even though the files themselves download.
    return get_assets_root_path(skip_check=True)


def robot_usd() -> str:
    return args.robot_usd or assets_root() + JETBOT


def scenery_only(stage, root: str, keep: tuple[str, ...]) -> int:
    """Strip the physics from every layer that composes `root`, except layers that also compose a `keep` path.

    Removes Physics*/Physx* API schemas (colliders, bodies, mass, materials) and deactivates physics-typed prims
    (scenes, joints, collision groups), so PhysX never sees the scenery and it cannot change the recording.
    The edits stay in memory: nothing is saved. Returns how many schemas and prims were removed.
    """
    def layers_under(path: str) -> set:
        return {spec.layer for prim in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies())
                for spec in prim.GetPrimStack()}

    def physics(token: str) -> bool:
        return token.startswith(("Physics", "Physx"))

    protected = {stage.GetRootLayer(), stage.GetSessionLayer()}
    for path in keep:
        protected |= layers_under(path)
    removed = 0
    with Sdf.ChangeBlock():
        for layer in layers_under(root) - protected:
            paths = []
            layer.Traverse(Sdf.Path.absoluteRootPath, lambda p: paths.append(p) if p.IsPrimPath() else None)
            for path in paths:
                spec = layer.GetPrimAtPath(path)
                if spec is None:
                    continue
                if physics(spec.typeName) and spec.active:
                    spec.active = False
                    removed += 1
                if not spec.HasInfo("apiSchemas"):
                    continue
                ops, kept = spec.GetInfo("apiSchemas"), Sdf.TokenListOp()
                fields = ("explicitItems",) if ops.isExplicit else ("prependedItems", "appendedItems", "addedItems")
                hits = sum(physics(t) for name in fields for t in getattr(ops, name))
                if hits:
                    for name in fields:
                        setattr(kept, name, [t for t in getattr(ops, name) if not physics(t)])
                    if not ops.isExplicit:
                        kept.deletedItems, kept.orderedItems = list(ops.deletedItems), list(ops.orderedItems)
                    spec.SetInfo("apiSchemas", kept)
                    removed += hits
    return removed


def lowest_collider_z(path: str) -> float:
    """Lowest world z over the robot's collision shapes at the asset's authored pose."""
    stage = stage_utils.get_current_stage()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                        UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide])
    lows = [cache.ComputeWorldBound(p).ComputeAlignedRange().GetMin()[2]
            for p in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies())
            if p.HasAPI(UsdPhysics.CollisionAPI)]
    if not lows:
        raise RuntimeError(f"no collision shapes under {path}")
    return min(lows)


def joint_velocity_limits(root: str, names) -> list[float]:
    """physxJoint:maxJointVelocity of the named joints, in rad/s (authored in deg/s); missing ones are skipped."""
    stage, out = stage_utils.get_current_stage(), []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        attr = prim.GetAttribute("physxJoint:maxJointVelocity") if prim.GetName() in names else None
        value = attr.Get() if attr and attr.IsValid() else None
        if value is not None and math.isfinite(value):
            out.append(math.radians(value))
    return out


def app_version() -> str:
    try:
        import carb.settings

        return str(carb.settings.get_settings().get("/app/version"))
    except Exception:  # provenance only
        return "unknown"


def command_at(segments, time_s: float) -> tuple[float, float]:
    """Target (speed, yaw rate) of the profile segment that contains time_s; zero after the last."""
    for t0, t1, v, w in segments:
        if t0 <= time_s < t1:
            return v, w
    return 0.0, 0.0


def planned_path(segments, dt: float, lag: float) -> list[tuple[float, float]]:
    """Where the profile should take the robot: the lagged commands through a unicycle, from (0, 0) facing +x."""
    x = y = yaw = v = w = 0.0
    path = [(x, y)]
    for k in range(int(round(segments[-1][1] / dt))):
        v_target, w_target = command_at(segments, k * dt)
        v += (v_target - v) * dt / lag
        w += (w_target - w) * dt / lag
        x, y, yaw = x + v * math.cos(yaw) * dt, y + v * math.sin(yaw) * dt, yaw + w * dt
        path.append((x, y))
    return path


GREEN, RED, BLUE, YELLOW = (0.1, 0.8, 0.2, 1.0), (0.95, 0.25, 0.2, 1.0), (0.2, 0.5, 1.0, 1.0), (1.0, 0.85, 0.1, 1.0)
MAGENTA = (0.9, 0.2, 0.9, 1.0)
LENS_Z = 0.09                                      # m: about the height of the Jetbot camera, where the rays start
PLAY_SIMULATIONS = "/app/player/playSimulations"   # carb setting: does an app update also step physics?
RENDER_EVERY = 3                                   # physics steps per rendered frame with --gui (67 Hz at 5 ms)


def dress_stage(env: str):
    """Scenery, or plain lights, for anything that renders (the window or the camera); returns the overview view.

    A new stage has no lights, and RTX renders it black."""
    stage = stage_utils.get_current_stage()
    view = Viewer.add_scenery(stage, env)
    if view is None:
        UsdLux.DomeLight.Define(stage, "/World/Lights/Dome").CreateIntensityAttr(1000.0)
        UsdLux.DistantLight.Define(stage, "/World/Lights/Sun").CreateIntensityAttr(3000.0)   # shines down -z
        return OVERHEAD
    Viewer.wait_for_loading()
    return view


class CameraRecorder:
    """--camera: six ArUco boards around the drive, and the Jetbot's own camera captured at 10 Hz.

    The boards are plain textured quads with no physics, and a capture only renders (rep.orchestrator.step with no
    timeline advance), so the sensor log is the same as without --camera. Each capture waits for its render: the
    annotator's plain get_data() after an app update returns the previous capture's image (measured: 30 px off)."""

    def __init__(self, out: str):
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("--camera needs OpenCV (cv2) in Isaac Sim's Python, to draw the markers") from exc
        import omni.replicator.core as rep

        self.cv2, self.rep = cv2, rep
        self.json_path, self.dir = Path(out + ".camera.json"), Path(out + "_camera")
        self.dir.mkdir(parents=True, exist_ok=True)
        stage = stage_utils.get_current_stage()
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for marker, (x, y, facing) in BOARDS.items():
            self.board(stage, marker, x, y, facing)
        self.camera = stage.GetPrimAtPath(f"{args.robot_path}/{CAMERA_PRIM}")
        if not self.camera.IsValid():
            raise RuntimeError(f"no camera at {args.robot_path}/{CAMERA_PRIM}")
        self.chassis = stage.GetPrimAtPath(args.body_path)
        lens = UsdGeom.Camera(self.camera)
        self.fx = CAMERA_SIZE[0] * lens.GetFocalLengthAttr().Get() / lens.GetHorizontalApertureAttr().Get()
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annotator.attach([rep.create.render_product(str(self.camera.GetPath()), CAMERA_SIZE)])
        self.frames = []

    def board(self, stage, marker: int, x: float, y: float, facing: float) -> None:
        cv2 = self.cv2
        png = self.dir / f"marker_{marker}.png"
        image = cv2.aruco.generateImageMarker(self.dictionary, marker, 400)
        cv2.imwrite(str(png), cv2.copyMakeBorder(image, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255))
        root = UsdGeom.Xform.Define(stage, f"/World/Boards/board_{marker}")
        root.AddTranslateOp().Set(Gf.Vec3d(x, y, BOARD_CENTRE_Z))
        root.AddRotateZOp().Set(facing)
        h = BOARD_SIZE / 2
        mesh = UsdGeom.Mesh.Define(stage, f"/World/Boards/board_{marker}/quad")    # faces +x before the rotation
        mesh.CreatePointsAttr([(0, -h, -h), (0, h, -h), (0, h, h), (0, -h, h)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateDoubleSidedAttr(True)
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                UsdGeom.Tokens.vertex).Set([(0, 0), (1, 0), (1, 1), (0, 1)])
        base = f"/World/Boards/board_{marker}/look"
        material = UsdShade.Material.Define(stage, base)
        surface = UsdShade.Shader.Define(stage, f"{base}/surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        reader = UsdShade.Shader.Define(stage, f"{base}/st")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        texture = UsdShade.Shader.Define(stage, f"{base}/texture")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(png.resolve()).replace("\\", "/"))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    def capture(self, t: float) -> None:
        self.rep.orchestrator.step(delta_time=0.0, pause_timeline=False)      # render now and wait for it
        rgb = np.asarray(self.annotator.get_data())
        if rgb.ndim != 3 or rgb.size == 0:
            print(f"WARNING: no camera image at t = {t:.3f} s", flush=True)
            return
        name = f"frame_{len(self.frames):04d}.jpg"
        self.cv2.imwrite(str(self.dir / name), self.cv2.cvtColor(rgb[:, :, :3], self.cv2.COLOR_RGB2BGR),
                         [self.cv2.IMWRITE_JPEG_QUALITY, 92])
        pose = UsdGeom.Xformable(self.camera).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        self.frames.append({"t": t, "file": f"{self.dir.name}/{name}", "camera_to_world": [v for row in pose for v in row]})

    def write(self) -> Path:
        now = Usd.TimeCode.Default()
        in_chassis = (UsdGeom.Xformable(self.camera).ComputeLocalToWorldTransform(now)
                      * UsdGeom.Xformable(self.chassis).ComputeLocalToWorldTransform(now).GetInverse())
        w, h = CAMERA_SIZE
        meta = {"schema": "kf-camera-log/1", "image_size": [w, h], "rate_hz": round(1.0 / CAMERA_PERIOD, 6),
                "intrinsics": {"fx": self.fx, "fy": self.fx, "cx": w / 2, "cy": h / 2},
                "camera_frame": "USD camera: +X right, +Y up, looks down -Z; 4x4 matrices are row-vector (p' = p M)",
                "camera_in_chassis": [v for row in in_chassis for v in row],
                "camera_offset_xy": [in_chassis[3][0], in_chassis[3][1]],
                "markers": {"dictionary": "DICT_4X4_50", "board_size": BOARD_SIZE, "marker_size": BOARD_SIZE * 2 / 3,
                            "boards": [{"id": i, "center": [x, y, BOARD_CENTRE_Z], "facing_deg": f}
                                       for i, (x, y, f) in BOARDS.items()]},
                "frames": self.frames}
        self.json_path.write_text(json.dumps(meta, indent=1) + "\n")
        return self.json_path


class Viewer:
    """--gui: aims the camera, draws the paths into the scene, paces the drive and keeps the window open."""

    def __init__(self, planned: list[tuple[float, float]], view):
        import carb.settings

        self.settings = carb.settings.get_settings()
        self.draw, self.last, self.tracks, self.follow_lap = None, None, None, False
        if app_utils.enable_extension("isaacsim.util.debug_draw"):
            from isaacsim.util.debug_draw import _debug_draw

            self.draw = _debug_draw.acquire_debug_draw_interface()
        else:
            print("GUI: WARNING: isaacsim.util.debug_draw is not available, so no paths are drawn", flush=True)
        for _ in range(2):          # let the viewport pick up the new stage (timeline stopped: no physics)
            simulation_app.update()
        xs, ys = [p[0] for p in planned], [p[1] for p in planned]
        cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
        size = max(max(xs) - min(xs), max(ys) - min(ys), 0.5)
        azimuth, elevation, factor, aim_dx, aim_z = view
        aim = [cx + aim_dx, cy, aim_z]
        dist, azimuth, elevation = factor * size, math.radians(azimuth), math.radians(elevation)
        eye = [aim[0] + dist * math.cos(elevation) * math.cos(azimuth),
               aim[1] + dist * math.cos(elevation) * math.sin(azimuth), aim[2] + dist * math.sin(elevation)]
        self.view = (eye, aim)
        follow = math.radians(30.0)     # the camera that follows the robot: 1.6 m away, 30 degrees down, same side
        self.follow_offset = (1.6 * math.cos(follow) * math.cos(azimuth), 1.6 * math.cos(follow) * math.sin(azimuth),
                              1.6 * math.sin(follow))
        self.camera = None
        try:
            from isaacsim.core.rendering_manager import ViewportManager

            self.camera = ViewportManager.get_camera()
            self.overview()
        except Exception as exc:  # the framing is a convenience: the view can be orbited with the mouse
            self.camera = None
            print(f"GUI: WARNING: could not aim the camera: {exc}", flush=True)

    def aim(self, eye, target) -> None:
        if self.camera is not None:
            from isaacsim.core.rendering_manager import ViewportManager

            ViewportManager.set_camera_view(self.camera, eye=list(eye), target=list(target))

    def overview(self) -> None:
        """The camera on the whole planned path (and the scenery around it)."""
        self.aim(*self.view)

    @staticmethod
    def add_scenery(stage, env: str):
        """Reference an environment around the drive as scenery, its physics stripped before play.

        Returns the camera view for it, or None when there is no scenery."""
        if env == "none":
            return None
        usd, (sx, sy), view = ENVIRONMENTS.get(env, (env, (0.0, 0.0), OVERHEAD))
        if env in ENVIRONMENTS:
            usd = assets_root() + usd
        holder = UsdGeom.Xform.Define(stage, "/World/Scenery")    # own prim: keeps the asset's root transform
        holder.AddTranslateOp().Set(Gf.Vec3d(-sx, -sy, 0.0))
        try:
            prim = stage_utils.add_reference_to_stage(usd_path=usd, path="/World/Scenery/Environment")
            loaded = prim.IsValid() and bool(prim.GetChildren())
        except Exception as exc:  # a missing file must not stop the recording
            print(f"GUI: WARNING: {exc}", flush=True)
            loaded = False
        if not loaded:
            print(f"GUI: WARNING: could not load the environment {usd}; showing the bare ground", flush=True)
            stage.RemovePrim("/World/Scenery")
            return None
        removed = scenery_only(stage, "/World/Scenery", keep=(args.robot_path, "/World/ground"))
        left = sum(1 for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Scenery"), Usd.TraverseInstanceProxies())
                   if any(s.startswith(("Physics", "Physx")) for s in p.GetAppliedSchemas()))
        # the scenery brings its own floor; the hidden ground plane's collider still carries the robot
        UsdGeom.Imageable(stage.GetPrimAtPath("/World/ground")).MakeInvisible()
        print(f"GUI: scenery {usd}: {removed} physics schemas and prims removed"
              + (f"; WARNING: {left} prims still carry physics, so the log may differ" if left else ""), flush=True)
        return view

    @staticmethod
    def wait_for_loading(timeout: float = 120.0) -> None:
        """Update the app until the stage has loaded nothing for 1 s, so the drive starts in finished scenery.

        The timeline is stopped, so no physics runs. The first run converts the scenery's textures, which takes
        a minute or two; later runs read them from Kit's cache."""
        print("GUI: loading the scenery (a minute or two the first time, while Kit converts its textures)", flush=True)
        start, quiet_since = time.perf_counter(), None
        while simulation_app.is_running() and time.perf_counter() - start < timeout:
            simulation_app.update()
            if stage_utils.is_stage_loading():                  # files still loading
                quiet_since = None
            elif quiet_since is None:
                quiet_since = time.perf_counter()
            elif time.perf_counter() - quiet_since > 1.0:
                break
        print(f"GUI: scenery ready after {time.perf_counter() - start:.0f} s", flush=True)

    def lines(self, points, color, width: float = 3.0) -> None:
        if self.draw is not None and len(points) > 1:
            starts = [(x, y, 0.01) for x, y in points[:-1]]       # 1 cm up, clear of the ground plane
            ends = [(x, y, 0.01) for x, y in points[1:]]
            self.draw.draw_lines(starts, ends, [color] * len(starts), [width] * len(starts))

    def dots(self, points, color, size: float = 12.0) -> None:
        if self.draw is not None and points:
            self.draw.draw_points([(x, y, 0.01) for x, y in points], [color] * len(points), [size] * len(points))

    def frame(self, sim_t: float, wall0: float, robot_xy=None, trail: bool = False, follow: bool = False,
              animate: bool = False) -> bool:
        """One rendered frame: extend the green trail to robot_xy (trail), keep the camera on the robot (follow),
        redraw the filters up to sim_t (animate); then wait until the wall clock reaches sim_t and render.
        False once the window is closed."""
        if robot_xy is not None and trail:
            if self.last is not None:
                self.lines([self.last, robot_xy], GREEN)
            self.last = robot_xy
        if robot_xy is not None and follow:
            fx, fy, fz = self.follow_offset
            self.aim((robot_xy[0] + fx, robot_xy[1] + fy, fz), (robot_xy[0], robot_xy[1], 0.08))
        if animate:
            self.draw_overlay(upto=sim_t)
        ahead = sim_t - (time.perf_counter() - wall0)
        if ahead > 0:
            time.sleep(ahead)
        simulation_app.update()     # renders only: PLAY_SIMULATIONS is off during the drive
        return simulation_app.is_running()

    def show_filters(self, log: SimLog, visual=None) -> None:
        """Lecture 05's planar EKF on one seeded noisy copy of the drive (filter_tracks.py), drawn over the truth.
        visual (landmarks.read_visual): the camera's fixes on the ArUco boards replace the position fixes."""
        self.tracks = filter_tracks(log, seed=OVERLAY["seed"], fix_rate=OVERLAY["fix_rate"], p0=OVERLAY["p0"],
                                    visual=visual)
        self.draw_overlay()
        if visual:
            print("GUI: green = true path, red = wheels + gyro only (dead reckoning), blue = planar EKF with the "
                  "camera fixes and its 95% position ellipse; during the replays, a yellow line from the EKF's "
                  "position to each board the camera saw in its latest frame (magenta: refused by the gate)",
                  flush=True)
        else:
            print("GUI: green = true path, yellow = position fixes, red = wheels + gyro only (dead reckoning), "
                  "blue = planar EKF with the fixes and its 95% position ellipse", flush=True)
        for line in report(self.tracks):
            print("GUI:", line, flush=True)

    def draw_overlay(self, upto=None) -> None:
        """The tracks up to sim time `upto` (all of them when None), the fixes received by then, and the EKF's
        estimate at that time with its 95% position ellipse. Debug draw keeps what it is given, so each call
        clears it first."""
        tracks = getattr(self, "tracks", None)
        if self.draw is None or not tracks:
            return
        n = len(tracks["t"]) if upto is None else bisect.bisect_right(tracks["t"], upto + 1e-9)
        self.draw.clear_lines()
        self.draw.clear_points()
        for name, color in (("truth", GREEN), ("dead_reckoning", RED), ("ekf", BLUE)):
            self.lines(tracks[name][:n], color)
        self.dots([(x, y) for t, x, y in tracks["fixes"] if upto is None or t <= upto + 1e-9], YELLOW)
        if n:
            ex, ey = tracks["ekf"][n - 1]
            self.lines(ellipse(ex, ey, *tracks["ekf_cov"][n - 1]), BLUE, width=2.0)
            self.dots([(ex, ey)], BLUE, size=9.0)
            if upto is not None and tracks["settings"].get("visual"):     # the camera's latest frame
                seen = [(m, ok) for t, m, ok in tracks["rays"] if upto - CAMERA_PERIOD < t <= upto + 1e-9]
                if seen:
                    self.draw.draw_lines([(ex, ey, LENS_Z)] * len(seen),
                                         [(*tracks["boards"][m], BOARD_CENTRE_Z) for m, _ in seen],
                                         [YELLOW if ok else MAGENTA for _, ok in seen], [2.0] * len(seen))

    def snapshot(self, path: str) -> None:
        """Save the viewport as a PNG.

        The capture writes cap*.tmp beside the file and then renames it. On the test machine a virus scanner
        holding the new file made that rename fail (Windows error 32) in most runs, leaving a finished image
        behind; a complete one is copied into place instead."""
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

        target = Path(path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(10):         # a few frames with the overlay before the capture
            simulation_app.update()
        before = set(target.parent.glob("cap*.tmp"))
        capture_viewport_to_file(get_active_viewport(), str(target))
        deadline, how = time.perf_counter() + 30.0, "saved"
        while simulation_app.is_running() and time.perf_counter() < deadline and not target.exists():
            simulation_app.update()
            time.sleep(0.1)
            for tmp in set(target.parent.glob("cap*.tmp")) - before:
                try:
                    if time.time() - tmp.stat().st_mtime < 2.0:     # untouched for 2 s: the rename gave up
                        continue
                    data = tmp.read_bytes()
                    if not data.endswith(b"IEND\xaeB`\x82"):        # not a whole PNG
                        continue
                    target.write_bytes(data)
                    how = "copied the capture's temporary file"
                    tmp.unlink()
                    break
                except OSError:     # still held by the scanner: try again on the next pass
                    pass
        print(f"GUI: {how}: {target}" if target.exists() else
              f"GUI: WARNING: no snapshot within 30 s: {target}", flush=True)

    def replay(self, drive_once, seconds: float) -> None:
        """Drive the same lap again and again over the drawn paths until the window is closed (or for seconds).

        drive_once(deadline) drives one lap and returns False to stop. The replays are not recorded. On each lap
        the filters are redrawn as they were at that moment of the drive; odd laps follow the robot, even laps show
        the whole path."""
        print(f"GUI: replaying the drive for {seconds:g} s" if seconds > 0 else
              "GUI: replaying the drive until you close the Isaac Sim window", flush=True)
        deadline = time.perf_counter() + seconds if seconds > 0 else math.inf
        lap = 0
        while simulation_app.is_running() and time.perf_counter() < deadline:
            lap += 1
            self.follow_lap = lap % 2 == 1
            if not self.follow_lap:
                self.overview()
            print(f"GUI: lap {lap}: " + ("the camera follows the robot" if self.follow_lap else "the whole path"),
                  flush=True)
            if not drive_once(deadline):
                return
            self.draw_overlay()                        # the whole picture again, for a moment, before the next lap
            rest = time.perf_counter() + 2.0
            while simulation_app.is_running() and time.perf_counter() < min(rest, deadline):
                simulation_app.update()
                time.sleep(1 / 60)


def main() -> int:
    usd_path = robot_usd()
    stage_utils.create_new_stage()
    SimulationManager.setup_simulation(dt=args.dt, device="cpu")
    for scene in [p for p in stage_utils.get_current_stage().Traverse() if p.IsA(UsdPhysics.Scene)]:
        PhysxSchema.PhysxSceneAPI.Apply(scene).CreateSolverTypeAttr().Set(args.solver)
    GroundPlane("/World/ground")
    stage_utils.add_reference_to_stage(usd_path=usd_path, path=args.robot_path)
    spawn_z = -lowest_collider_z(args.robot_path) + 0.002
    imu = IMUSensor(IMU.create(f"{args.body_path}/imu"))        # filter widths 1: raw readings, no averaging delay
    robot = Articulation(args.robot_path, positions=[[0.0, 0.0, spawn_z]], reset_xform_op_properties=True)
    body = RigidPrim(args.body_path)
    camera = CameraRecorder(args.out) if args.camera else None
    camera_every = max(1, int(round(CAMERA_PERIOD / args.dt)))

    segments, start = [], 0.0
    for duration, v_target, w_target in DEFAULT_PROFILE:
        segments.append((start, start + duration, args.speed_scale * v_target, args.speed_scale * w_target))
        start += duration
    peak = max(max(abs(v - w * args.track_width / 2), abs(v + w * args.track_width / 2)) / args.wheel_radius
               for _, _, v, w in segments)
    limits = joint_velocity_limits(args.robot_path, (args.left_joint, args.right_joint))
    if limits and peak > 0.95 * min(limits):
        print(f"REFUSED: the profile asks {peak:.2f} rad/s from wheels limited to {min(limits):.2f} rad/s "
              "(physxJoint:maxJointVelocity): both wheels would clamp and the robot would drive straight through "
              f"the turns. Use --speed-scale {0.9 * args.speed_scale * min(limits) / peak:.2f} or lower.", flush=True)
        return 3
    view = dress_stage(args.env or "warehouse") if (args.gui or args.camera) else None
    viewer = Viewer(planned_path(segments, args.dt, args.lag), view) if args.gui else None

    app_utils.play()
    simulation_app.update()
    names = list(robot.dof_names)
    left, right = names.index(args.left_joint), names.index(args.right_joint)
    targets = np.zeros((1, len(names)))
    SimulationManager.step(steps=max(int(round(args.settle / args.dt)), 0))

    def drive_command(k: int, v_cmd: float, w_cmd: float) -> tuple[float, float]:
        """Advance the lagged command by one step and send it to the wheels (the recording and the GUI replays)."""
        v_target, w_target = command_at(segments, k * args.dt)
        v_cmd += (v_target - v_cmd) * args.dt / args.lag
        w_cmd += (w_target - w_cmd) * args.dt / args.lag
        targets[0, left] = (v_cmd - w_cmd * args.track_width / 2) / args.wheel_radius
        targets[0, right] = (v_cmd + w_cmd * args.track_width / 2) / args.wheel_radius
        robot.set_dof_velocity_targets(targets)
        return v_cmd, w_cmd

    if viewer:      # from here an app update only renders; set after play, because play initializes physics only
        viewer.settings.set_bool(PLAY_SIMULATIONS, False)                  # while this setting is on
        start_state = [a.numpy() for a in robot.get_world_poses()] + [robot.get_dof_positions().numpy()]
        print(f"GUI: driving now ({start:.0f} s of simulated time); the camera follows the robot", flush=True)

    rows, static_acc_z, clock_drift, commands, angles = [], [], 0.0, [], []
    v_cmd = w_cmd = 0.0
    t_sim0 = SimulationManager.get_simulation_time()
    wall0 = time.perf_counter()
    for k in range(int(round(start / args.dt))):
        v_cmd, w_cmd = drive_command(k, v_cmd, w_cmd)
        commands.append((v_cmd, w_cmd))
        SimulationManager.step(steps=1)
        t = round((k + 1) * args.dt, 9)
        clock_drift = max(clock_drift, abs(SimulationManager.get_simulation_time() - t_sim0 - t))
        reading = imu.get_data()
        acc = np.asarray(reading["linear_acceleration"], dtype=float)
        gyro = np.asarray(reading["angular_velocity"], dtype=float)
        pos, quat = (a.numpy()[0] for a in body.get_world_poses())          # wxyz, body -> world
        lin, ang = (a.numpy()[0] for a in body.get_velocities())            # world frame
        qdq = robot.get_dof_velocities().numpy()[0]
        qpos = robot.get_dof_positions().numpy()[0]
        angles.append((float(qpos[left]), float(qpos[right])))
        yaw = math.atan2(2 * (quat[0] * quat[3] + quat[1] * quat[2]), 1 - 2 * (quat[2] ** 2 + quat[3] ** 2))
        v_body = lin[0] * math.cos(yaw) + lin[1] * math.sin(yaw)              # forward speed in the plane
        if t < 1.5:
            static_acc_z.append(acc[2])
        rows.append({"t": t, "gyro_x": gyro[0], "gyro_y": gyro[1], "gyro_z": gyro[2],
                     "acc_x": acc[0], "acc_y": acc[1], "acc_z": acc[2],
                     "wheel_l": qdq[left], "wheel_r": qdq[right],
                     "gt_x": pos[0], "gt_y": pos[1], "gt_z": pos[2], "gt_qw": quat[0], "gt_qx": quat[1],
                     "gt_qy": quat[2], "gt_qz": quat[3], "gt_v": v_body, "gt_wz": ang[2],
                     "fix_valid": 0.0, "fix_t": 0.0, "fix_x": 0.0, "fix_y": 0.0})
        if camera and (k + 1) % camera_every == 0:
            camera.capture(t)
        if (viewer and (k + 1) % RENDER_EVERY == 0
                and not viewer.frame(t, wall0, (float(pos[0]), float(pos[1])), trail=True, follow=True)):
            print("GUI: the window was closed before the drive finished; nothing was written", flush=True)
            return 4
    wall = time.perf_counter() - wall0

    if not viewer:              # with --gui the timeline keeps playing (physics steps only by hand) for the replays
        app_utils.stop()

    imu_drift = gyro_attitude_rate_error(rows)          # how far the IMU's own rate is from the true attitude change
    imu_minus_pose, reported_minus_pose = [0.0, 0.0, 0.0], [0.0, 0.0]
    body_rates, velocities = rates_from_poses(rows, args.dt)
    for row, rate, vel in zip(rows, body_rates, velocities):
        q = (row["gt_qw"], row["gt_qx"], row["gt_qy"], row["gt_qz"])
        yaw = yaw_of(q)
        gt_v = vel[0] * math.cos(yaw) + vel[1] * math.sin(yaw)
        gt_wz = rotate(q, rate)[2]
        for i, axis in enumerate("xyz"):
            imu_minus_pose[i] += (row[f"gyro_{axis}"] - rate[i]) / len(rows)
        reported_minus_pose[0] += (row["gt_v"] - gt_v) / len(rows)
        reported_minus_pose[1] += (row["gt_wz"] - gt_wz) / len(rows)
        row["gt_v"], row["gt_wz"] = gt_v, gt_wz
        if args.gyro == "pose":
            row["gyro_x"], row["gyro_y"], row["gyro_z"] = rate
    wheel_rates = central(angles, args.dt, lambda a, b: tuple(math.remainder(y - x, 2 * math.pi) for x, y in zip(a, b)))
    joint_minus_angle = [0.0, 0.0]
    for row, (rate_l, rate_r) in zip(rows, wheel_rates):
        joint_minus_angle[0] += (float(row["wheel_l"]) - rate_l) / len(rows)
        joint_minus_angle[1] += (float(row["wheel_r"]) - rate_r) / len(rows)
        if args.wheels == "angle":
            row["wheel_l"], row["wheel_r"] = rate_l, rate_r
    tracking = [math.sqrt(sum((r["gt_v"] - c[0]) ** 2 for r, c in zip(rows, commands)) / len(rows)),
                math.sqrt(sum((r["gt_wz"] - c[1]) ** 2 for r, c in zip(rows, commands)) / len(rows))]
    if tracking[0] > 0.05 or tracking[1] > 0.05:
        print(f"WARNING: the robot did not follow the commands (RMS error {tracking[0]:.3f} m/s, "
              f"{tracking[1]:.3f} rad/s): check wheel limits, slip and the joint names", flush=True)
    static = [r for r in rows if r["t"] < 1.5]
    gravity = statistics.median(math.sqrt(r["acc_x"] ** 2 + r["acc_y"] ** 2 + r["acc_z"] ** 2) for r in static)
    median_z = statistics.median(static_acc_z)
    if abs(median_z - gravity) > 0.5 or abs(gravity - 9.81) > 0.5:
        print(f"REFUSED: static acc_z median {median_z:.3f} is not +g: the robot is not upright on its wheels, or the "
              "IMU does not report specific force; fix the scene or the IMU, not the data", flush=True)
        return 2
    manifest = {"schema": SCHEMA, "source": "isaac-sim", "generator": {
                    "script": "isaac_record.py", "isaac_sim_version": app_version(), "robot_usd": usd_path,
                    "body_path": args.body_path, "joints": [args.left_joint, args.right_joint], "spawn_z": float(spawn_z),
                    "settle_s": args.settle, "lag_s": args.lag, "speed_scale": args.speed_scale,
                    "physics_device": "cpu", "max_clock_drift_s": float(clock_drift), "wall_s": round(wall, 2),
                    "gui": args.gui, "camera_log": Path(args.out + ".camera.json").name if camera else None,
                    "solver": args.solver, "gyro_source": args.gyro, "imu_gyro_drift_rad_s": float(imu_drift),
                    "imu_gyro_minus_pose_mean": [round(float(v), 6) for v in imu_minus_pose],
                    "reported_v_wz_minus_pose_mean": [round(float(v), 6) for v in reported_minus_pose],
                    "ground_truth_rates": "central differences of the chassis pose",
                    "command_tracking_rms": [round(float(v), 5) for v in tracking],
                    "wheel_source": args.wheels,
                    "joint_velocity_minus_angle_rate_mean": [round(v, 6) for v in joint_minus_angle],
                    "wheel_velocity_limits_rad_s": [round(float(v), 4) for v in limits],
                    "peak_wheel_target_rad_s": round(float(peak), 4)},
                "imu_dt": args.dt, "physics_dt": args.dt, "world_frame": "z-up", "accel_convention": "specific_force",
                "quaternion_order": "wxyz", "quaternion_meaning": "body_to_world", "gravity": round(float(gravity), 5),
                "units": {"t": "s", "gyro": "rad/s", "acc": "m/s^2", "wheel": "rad/s", "position": "m"},
                "robot": {"wheel_radius": args.wheel_radius, "track_width": args.track_width},
                "noise": {"applied_by": "none"}, "fix": {"rate_hz": 0.0, "delay_s": 0.0}}
    log = SimLog(rows, manifest)
    problems = validate(log)
    for finding in problems:
        print("FINDING", finding.code, finding.detail)
    write_log(log, Path(args.out + ".csv"), Path(args.out + ".json"))
    print(f"wrote {len(rows)} rows to {args.out}.csv in {wall:.1f} s wall; findings: {len(problems)}", flush=True)
    visual = None
    if camera:                  # after the sensor log: a detection problem cannot cost the recording
        camera_json = camera.write()
        print(f"camera: wrote {len(camera.frames)} frames to {camera.dir} and {camera_json}", flush=True)
        try:
            import visual_fixes

            detections, camera_meta = visual_fixes.detect(camera_json)
            visual_fixes.write_landmarks(detections, Path(args.out + ".landmarks.csv"))
            for line in visual_fixes.accuracy(detections, len(camera_meta["frames"])):
                print("camera:", line, flush=True)
            print(f"camera: wrote {args.out}.landmarks.csv", flush=True)
            visual = read_visual(args.out + ".landmarks.csv", camera_json)
        except Exception:       # the frames are saved: visual_fixes.py can be run on them later
            traceback.print_exc()
            print("camera: detection failed; the window shows position fixes instead", flush=True)
    if viewer:                  # the log is already on disk: closing the window from here on loses nothing
        viewer.overview()
        viewer.show_filters(log, visual)
        if args.snapshot:
            viewer.snapshot(args.snapshot)
        zeros = np.zeros((1, 3))
        robot.set_default_state(positions=start_state[0], orientations=start_state[1], linear_velocities=zeros,
                                angular_velocities=zeros, dof_positions=start_state[2],
                                dof_velocities=np.zeros_like(start_state[2]))

        def drive_again(deadline: float) -> bool:
            """One more lap: the same commands from the drive's start state, rendered. False to stop replaying."""
            robot.reset_to_default_state()
            v_cmd = w_cmd = 0.0
            wall0 = time.perf_counter()
            for k in range(int(round(start / args.dt))):
                v_cmd, w_cmd = drive_command(k, v_cmd, w_cmd)
                SimulationManager.step(steps=1)
                if (k + 1) % RENDER_EVERY == 0:
                    xy = tuple(float(c) for c in body.get_world_poses()[0].numpy()[0][:2])
                    if (not viewer.frame((k + 1) * args.dt, wall0, xy, follow=viewer.follow_lap, animate=True)
                            or time.perf_counter() > deadline):
                        return False
            return True

        viewer.replay(drive_again, args.hold)
    return 0


status = 1
try:
    status = main()
except Exception:
    traceback.print_exc()
finally:
    sys.stdout.flush()
    sys.stderr.flush()
    simulation_app.close()   # in Isaac Sim 6.x this ends the Python process: everything is written before it
sys.exit(status)
