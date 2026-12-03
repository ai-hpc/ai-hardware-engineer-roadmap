"""Fly the drone lessons' mission in Isaac Sim 6.1: NTNU's ARL-Robot-1 flies on its own navigation filter.

    <isaac-sim>/python.sh drone_record.py --out flight1                 # headless: writes flight1.csv / .json
    <isaac-sim>/python.sh drone_record.py --gui --out flight1           # watch it in the Isaac Sim window
    <isaac-sim>/python.sh drone_record.py --gui --outage 20 35 --out f2 # GNSS lost from 20 s to 35 s

This is drone_flight.py's closed loop with Isaac Sim's physics as the plant. Each 5 ms physics step:
the motors (first-order lag) push the base link with a body-frame thrust, torques and air drag
(RigidPrim.apply_forces_and_torques_at_pos, which acts for one step); PhysX moves the drone; the sensors of
quad_sim.SensorSuite read the new state (an integrating IMU from the pose and velocity change, GNSS, barometer,
magnetometer); ins_eskf.InsEskf updates; quad_control flies on the estimate (or on the truth with --fly-on truth).
Heights are measured from where the drone rests on the ground, as in quad_sim.

--gui opens the Isaac Sim window outdoors: a photographed sky and park (Isaac's noon_grass HDRI as the dome light, so the
sunlight and the horizon are real) over a grass field textured to match it. --env grid shows Isaac's grid instead. It draws the true path (green), the
estimate (blue), each GNSS fix (yellow), the waypoints (white) and the filter's 95% horizontal ring with a vertical
95% bar (blue) around the estimate, follows the drone, and keeps the final view open until you close the window
(or for --hold seconds). Start it from the desktop: a window started over SSH is invisible.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--out", required=True, help="output prefix: <out>.csv and <out>.json")
parser.add_argument("--assets-root", help="local mirror of the Isaac 6.1 assets (default: Isaac's asset server)")
parser.add_argument("--gui", action="store_true", help="open the Isaac Sim window")
parser.add_argument("--hold", type=float, default=0.0, help="with --gui: keep the final view this long (0: until closed)")
parser.add_argument("--snapshot", help="with --gui: save the final view to this PNG")
parser.add_argument("--snapshot-at", type=float, nargs="+", default=[],
                    help="with --gui: also save the follow camera's view at these flight times (s): <out>_t<T>.png")
parser.add_argument("--env", default="outdoor", choices=("outdoor", "grid", "none"),
                    help="with --gui: outdoor (a real sky and a grass field, the default), grid, or none")
parser.add_argument("--seed", type=int, default=1, help="sensor noise seed")
parser.add_argument("--fly-on", choices=("estimate", "truth"), default="estimate")
parser.add_argument("--mission", default="square", help="square (20 m at 5 m, about 55 s) or short (about 15 s)")
parser.add_argument("--outage", type=float, nargs=2, metavar=("T0", "T1"), help="no GNSS between these flight times (s)")
parser.add_argument("--mag-offset", type=float, nargs=3, help="magnetometer hard-iron offset (unit field, body frame)")
parser.add_argument("--mag-offset-from", type=float, default=0.0)
parser.add_argument("--no-compass", action="store_true")
args = parser.parse_args()
if (args.hold or args.snapshot or args.snapshot_at) and not args.gui:
    parser.error("--hold and --snapshot need --gui")

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": not args.gui})

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
from isaacsim.core.experimental.objects import GroundPlane  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from pxr import Sdf, Usd, UsdGeom, UsdLux  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drone_flight  # noqa: E402
from quad_control import MISSIONS  # noqa: E402
from quad_sim import GRAVITY, Airframe, SensorSpec, SensorSuite, Truth  # noqa: E402
from quat import q_conj, q_from_rotvec, q_mul, q_to_rotmat, q_to_rotvec  # noqa: E402

DT, ALIGN = 0.005, 1.0
HOLDER, DRONE, BODY = "/World/DroneHolder", "/World/DroneHolder/Drone", "/World/DroneHolder/Drone/base_link"
SPAWN_Z = 0.27      # m: PhysX rests ARL-Robot-1's base at 0.25 m (its box collider acts 0.5 m tall, twice its bound)
ASSET = "/Isaac/Robots/NTNU/ARL-Robot-1/arl_robot_1.usd"
GRID = "/Isaac/Environments/Grid/default_environment.usd"
SKY = "/NVIDIA/Assets/Skies/Clear/noon_grass_4k.hdr"                 # a park at noon: grass, trees, blue sky
# Isaac's Grass_Countryside base colour, tinted in linear light by (3.7, 3.2, 4.2) toward the photo's lawn (green
# albedo 0.23) and reduced to 1024 px; it ships with the labs, so the outdoor scene needs only the sky from the assets
GRASS_FIELD = Path(__file__).resolve().parent / "data" / "grass_field.jpg"
SKY_INTENSITY = 1500.0           # the photo's mean luminance is 0.56 (0.23 without the sun, which is 85° up)
PLAY_SIMULATIONS = "/app/player/playSimulations"
GREEN, BLUE, YELLOW, WHITE = (0.1, 0.8, 0.2, 1.0), (0.2, 0.5, 1.0, 1.0), (1.0, 0.85, 0.1, 1.0), (1.0, 1.0, 1.0, 1.0)
RENDER_EVERY = 10                                        # physics steps per rendered frame with --gui (20 Hz)


def assets_root() -> str:
    if args.assets_root:
        return args.assets_root.replace("\\", "/").rstrip("/")
    from isaacsim.storage.native import get_assets_root_path

    return get_assets_root_path()


def outdoor(stage, root: str, centre=(10.0, 10.0), size: float = 600.0, tile: float = 5.0) -> None:
    """A real sky as the dome light and a grass field (size m square, one texture per `tile` m) that meets it."""
    from pxr import Gf, UsdShade, Vt

    dome = UsdLux.DomeLight.Define(stage, "/World/Sky")
    dome.CreateTextureFileAttr().Set(root + SKY)
    dome.CreateTextureFormatAttr().Set(UsdLux.Tokens.latlong)
    dome.CreateIntensityAttr().Set(SKY_INTENSITY)
    h, (cx, cy) = size / 2, centre
    corners = [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)]
    mesh = UsdGeom.Mesh.Define(stage, "/World/Field")
    mesh.CreatePointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(x, y, 0.0) for x, y in corners]))
    mesh.CreateFaceVertexCountsAttr().Set([4])
    mesh.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 3])
    mesh.CreateNormalsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(0.0, 0.0, 1.0)] * 4))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray([Gf.Vec2f(x / tile, y / tile) for x, y in corners]))
    # OmniPBR (Kit's own MDL) with no specular layer: a UsdPreviewSurface keeps a Fresnel reflection at grazing
    # angles, and the far field then mirrors the dark tree line of the photo as a band below the horizon
    material = UsdShade.Material.Define(stage, "/World/Looks/Grass")
    shader = UsdShade.Shader.Define(stage, "/World/Looks/Grass/Shader")
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(GRASS_FIELD).replace("\\", "/")))
    shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(0.0)
    out = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for name in ("surface", "displacement", "volume"):
        material.CreateOutput(f"mdl:{name}", Sdf.ValueTypeNames.Token).ConnectToSource(out)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/ground")).MakeInvisible()     # its collider still holds the drone
    print(f"GUI: outdoors: sky {root + SKY}, a {size:.0f} m grass field", flush=True)


def strip_physics(stage, root: str) -> int:
    """Remove physics schemas and physics-typed prims from the layers that compose `root` (scenery only)."""
    layers = {spec.layer for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies())
              for spec in prim.GetPrimStack()} - {stage.GetRootLayer(), stage.GetSessionLayer()}
    removed = 0
    with Sdf.ChangeBlock():
        for layer in layers:
            paths = []
            layer.Traverse(Sdf.Path.absoluteRootPath, lambda p: paths.append(p) if p.IsPrimPath() else None)
            for path in paths:
                spec = layer.GetPrimAtPath(path)
                if spec is None:
                    continue
                if spec.typeName.startswith(("Physics", "Physx")):
                    spec.active = False
                    removed += 1
                    continue
                schemas = spec.GetInfo("apiSchemas")
                items = list(schemas.prependedItems) + list(schemas.explicitItems) + list(schemas.appendedItems)
                if any(s.startswith(("Physics", "Physx")) for s in items):
                    keep = [s for s in schemas.prependedItems if not s.startswith(("Physics", "Physx"))]
                    removed += len(items) - len(keep)
                    spec.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=keep))
    return removed


class IsaacPlant:
    """Isaac Sim's drone behind drone_flight.fly's plant interface (QuadSim's)."""

    def __init__(self, body: RigidPrim, spawn_z: float, spec: SensorSpec, seed: int):
        self.body, self.spawn_z, self.af, self.spec, self.dt = body, spawn_z, Airframe(), spec, DT
        self.sensors = SensorSuite(spec, seed, DT)
        self.k, self.thrust, self.torque = 0, 0.0, [0.0, 0.0, 0.0]
        self.truth = Truth(t=-ALIGN)
        self._read()

    ba = property(lambda self: self.sensors.ba)
    bg = property(lambda self: self.sensors.bg)

    def _read(self) -> None:
        p, q = (a.numpy()[0] for a in self.body.get_world_poses())
        v, w = (a.numpy()[0] for a in self.body.get_velocities())
        tr = self.truth
        tr.p = [float(p[0]), float(p[1]), float(p[2]) - self.spawn_z]
        tr.q = tuple(float(c) for c in q)
        tr.v = [float(c) for c in v]
        r = q_to_rotmat(tr.q)
        tr.w = [sum(r[k][i] * float(w[k]) for k in range(3)) for i in range(3)]          # body rates

    def on_ground(self) -> bool:
        return self.truth.p[2] < 0.02 and abs(self.truth.v[2]) < 0.05

    def step(self, thrust_cmd: float, torque_cmd) -> dict:
        af, tr = self.af, self.truth
        thrust_cmd = min(max(thrust_cmd, 0.0), af.max_thrust)
        torque_cmd = [min(max(torque_cmd[i], -af.max_torque[i]), af.max_torque[i]) for i in range(3)]
        lag = 1.0 - math.exp(-DT / af.motor_tau)
        self.thrust += (thrust_cmd - self.thrust) * lag
        self.torque = [self.torque[i] + (torque_cmd[i] - self.torque[i]) * lag for i in range(3)]
        r = q_to_rotmat(tr.q)
        drag = [-af.drag * sum(r[k][i] * tr.v[k] for k in range(3)) for i in range(3)]     # body frame
        q0, v0 = tr.q, list(tr.v)
        self.body.apply_forces_and_torques_at_pos(forces=np.array([[drag[0], drag[1], self.thrust + drag[2]]]),
                                                  torques=np.array([self.torque]), local_frame=True)
        SimulationManager.step(steps=1)
        self._read()
        self.k += 1
        tr.t = round(-ALIGN + self.k * DT, 9)
        turn = q_to_rotvec(q_mul(q_conj(q0), tr.q))
        acc = [(tr.v[i] - v0[i]) / DT for i in range(3)]
        acc[2] += GRAVITY
        r_mid = q_to_rotmat(q_mul(q0, q_from_rotvec([0.5 * x for x in turn])))
        f_true = [sum(r_mid[k][i] * acc[k] for k in range(3)) for i in range(3)]
        return self.sensors.read(self.k, tr.t, tr.p, tr.v, tr.q, f_true, [x / DT for x in turn])


class Window:
    """--gui: follow camera, the drawn paths and ring, real-time pacing."""

    def __init__(self, waypoints):
        import carb.settings

        self.settings = carb.settings.get_settings()
        self.draw, self.camera = None, None
        if app_utils.enable_extension("isaacsim.util.debug_draw"):
            from isaacsim.util.debug_draw import _debug_draw

            self.draw = _debug_draw.acquire_debug_draw_interface()
        try:
            from isaacsim.core.rendering_manager import ViewportManager

            self.camera = ViewportManager.get_camera()
        except Exception as exc:  # noqa: BLE001
            print(f"GUI: WARNING: could not aim the camera: {exc}", flush=True)
        self.waypoints = [(w.x, w.y, w.z) for w in waypoints]
        self.shots = sorted(args.snapshot_at)
        self.truth, self.est, self.fixes, self.wall0, self.n, self.lift = [], [], [], None, 0, 0.0

    def aim(self, eye, target) -> None:
        if self.camera is not None:
            from isaacsim.core.rendering_manager import ViewportManager

            ViewportManager.set_camera_view(self.camera, eye=list(eye), target=list(target))

    def overview(self) -> None:
        xs = [p[0] for p in self.waypoints] + [0.0]
        ys = [p[1] for p in self.waypoints] + [0.0]
        cx, cy, size = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), max(max(xs) - min(xs), max(ys) - min(ys), 4.0)
        # low and far, about 11° down: the 60°-wide lens (36° tall) then keeps the horizon and some sky in the top of
        # the picture
        self.aim((cx - 1.4 * size, cy - 1.4 * size, 0.45 * size + 2.0), (cx, cy, 3.0))

    def redraw(self, eskf) -> None:
        d = self.draw
        if d is None:
            return
        d.clear_lines()
        d.clear_points()
        for pts, color in ((self.truth, GREEN), (self.est, BLUE)):
            if len(pts) > 1:
                d.draw_lines(pts[:-1], pts[1:], [color] * (len(pts) - 1), [2.0] * (len(pts) - 1))
        if self.fixes:
            d.draw_points(self.fixes, [YELLOW] * len(self.fixes), [6.0] * len(self.fixes))
        d.draw_points(self.waypoints, [WHITE] * len(self.waypoints), [14.0] * len(self.waypoints))
        if eskf is not None:
            ring = drone_flight.ellipse_points(eskf, self.lift)
            d.draw_lines(ring[:-1], ring[1:], [BLUE] * (len(ring) - 1), [2.0] * (len(ring) - 1))
            z95 = 1.96 * math.sqrt(max(eskf.P[2][2], 0.0))
            x, y, z = eskf.p[0], eskf.p[1], eskf.p[2] + self.lift
            d.draw_lines([(x, y, z - z95)], [(x, y, z + z95)], [BLUE], [3.0])

    def on_step(self, t, plant, eskf, phase, reading, p_ref) -> bool:
        lift = plant.spawn_z
        self.lift = lift
        tr = plant.truth
        if reading.get("gnss"):
            g = reading["gnss"][0]
            self.fixes.append((g[0], g[1], g[2] + lift))
        self.n += 1
        if self.n % RENDER_EVERY:
            return True
        self.truth.append((tr.p[0], tr.p[1], tr.p[2] + lift))
        self.est.append((eskf.p[0], eskf.p[1], eskf.p[2] + lift))
        self.redraw(eskf)
        self.aim((tr.p[0] - 7.0, tr.p[1] - 7.0, tr.p[2] + lift + 1.6), (tr.p[0], tr.p[1], tr.p[2] + lift))   # 9° down
        if self.wall0 is None:
            self.wall0 = time.perf_counter() - t
        ahead = t - (time.perf_counter() - self.wall0)
        if ahead > 0:
            time.sleep(ahead)
        simulation_app.update()                    # renders only: PLAY_SIMULATIONS is off
        if self.shots and t >= self.shots[0]:
            self.snapshot(f"{args.out}_t{self.shots.pop(0):g}.png")
            self.wall0 = time.perf_counter() - t   # the capture took wall time: keep the pace from here
        return simulation_app.is_running()

    def snapshot(self, path: str) -> None:
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

        target = Path(path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(10):
            simulation_app.update()
        before = set(target.parent.glob("cap*.tmp"))
        capture_viewport_to_file(get_active_viewport(), str(target))
        deadline = time.perf_counter() + 30.0
        while simulation_app.is_running() and time.perf_counter() < deadline and not target.exists():
            simulation_app.update()
            time.sleep(0.1)
            for tmp in set(target.parent.glob("cap*.tmp")) - before:     # Defender can block the rename (error 32)
                try:
                    data = tmp.read_bytes()
                    if time.time() - tmp.stat().st_mtime > 2.0 and data.endswith(b"IEND\xaeB`\x82"):
                        target.write_bytes(data)
                        tmp.unlink()
                        break
                except OSError:
                    pass
        print(f"GUI: snapshot {'saved' if target.exists() else 'NOT saved'}: {target}", flush=True)


def main() -> int:
    stage_utils.create_new_stage()
    SimulationManager.setup_simulation(dt=DT, device="cpu")
    GroundPlane("/World/ground")
    root = assets_root()
    stage = stage_utils.get_current_stage()
    # The whole drone moves with its holder. Articulation(positions=...) would move only the root link (base_link):
    # the propeller links would stay behind, and their fixed joints would kick the drone over at play.
    holder = UsdGeom.Xform.Define(stage, HOLDER)
    stage_utils.add_reference_to_stage(usd_path=root + ASSET, path=DRONE)
    holder.AddTranslateOp().Set((0.0, 0.0, SPAWN_Z))
    Articulation(DRONE)
    body = RigidPrim(BODY)
    window = None
    waypoints = MISSIONS[args.mission]
    if args.gui:
        scenery = None
        if args.env == "outdoor":
            outdoor(stage, root)
            scenery = "outdoor"
        elif args.env == "grid":
            holder = UsdGeom.Xform.Define(stage, "/World/Scenery")
            holder.AddTranslateOp().Set((0.0, 0.0, 0.0))
            try:
                scenery = stage_utils.add_reference_to_stage(usd_path=root + GRID, path="/World/Scenery/Environment")
                print(f"GUI: scenery {root + GRID}: {strip_physics(stage, '/World/Scenery')} physics schemas removed",
                      flush=True)
                UsdGeom.Imageable(stage.GetPrimAtPath("/World/ground")).MakeInvisible()
            except Exception as exc:  # noqa: BLE001
                print(f"GUI: WARNING: no scenery ({exc})", flush=True)
                scenery = None
        if scenery is None:
            UsdLux.DomeLight.Define(stage, "/World/Lights/Dome").CreateIntensityAttr(1000.0)
            UsdLux.DistantLight.Define(stage, "/World/Lights/Sun").CreateIntensityAttr(3000.0)
        window = Window(waypoints)
        for _ in range(30):
            simulation_app.update()
        window.overview()

    app_utils.play()
    simulation_app.update()
    if window:      # from here an app update only renders; physics steps only with SimulationManager.step
        window.settings.set_bool(PLAY_SIMULATIONS, False)
    SimulationManager.step(steps=int(round(0.5 / DT)))          # drop 2 cm and settle on the ground
    spawn_z = float(body.get_world_poses()[0].numpy()[0][2])     # heights count from here
    spec = SensorSpec()
    if args.outage:
        spec = replace(spec, gnss_outages=(tuple(args.outage),))
    if args.mag_offset:
        spec = replace(spec, mag_offset=tuple(args.mag_offset), mag_offset_from=args.mag_offset_from)
    plant = IsaacPlant(body, spawn_z, spec, args.seed)
    if window:
        print("GUI: flying now: green = true path, blue = the filter's estimate with its 95% ring and height bar, "
              "yellow = GNSS fixes, white = waypoints", flush=True)
    wall0 = time.perf_counter()
    result = drone_flight.fly(seed=args.seed, fly_on=args.fly_on, sensors=spec, waypoints=waypoints,
                              compass=not args.no_compass, plant=plant,
                              on_step=window.on_step if window else None)
    wall = time.perf_counter() - wall0
    s = result["summary"]
    for line in drone_flight.report(s):
        print(line, flush=True)
    write_log(result, plant, wall)
    if window:
        window.overview()
        window.redraw(None)
        if args.snapshot:
            window.snapshot(args.snapshot)
        deadline = time.perf_counter() + args.hold if args.hold > 0 else math.inf
        print("GUI: the flight is over; close the Isaac Sim window to finish" if args.hold <= 0 else
              f"GUI: holding the final view for {args.hold:g} s", flush=True)
        while simulation_app.is_running() and time.perf_counter() < deadline:
            simulation_app.update()
            time.sleep(1 / 60)
    return 0


def write_log(result: dict, plant: IsaacPlant, wall: float) -> None:
    cols = ["t", "true_x", "true_y", "true_z", "true_yaw", "est_x", "est_y", "est_z", "est_yaw",
            "sigma_x", "sigma_y", "sigma_z", "ring95", "nees_pv", "tilt_deg", "thrust", "phase"]
    with open(args.out + ".csv", "w", newline="") as f:
        f.write(",".join(cols) + "\n")
        for i, t in enumerate(result["t"]):
            vals = [t, *result["truth"][i], *result["est"][i], *result["sigma"][i], result["ring"][i],
                    result["nees_pv"][i], result["tilt_deg"][i], result["thrust"][i]]
            f.write(",".join(f"{v:.6f}" for v in vals) + f",{result['phase'][i]}\n")
    manifest = {"schema": "kf-drone-flight/1", "generator": "drone_record.py (Isaac Sim)", "args": vars(args),
                "asset": ASSET, "spawn_z": plant.spawn_z, "physics_dt": DT, "airframe": asdict(plant.af),
                "sensors": asdict(plant.spec), "summary": result["summary"], "gnss_fixes": result["gnss"],
                "wall_s": round(wall, 1)}
    Path(args.out + ".json").write_text(json.dumps(manifest, indent=1, default=float) + "\n")
    print(f"wrote {len(result['t'])} rows to {args.out}.csv and the manifest to {args.out}.json "
          f"({wall:.1f} s wall)", flush=True)


status = 1
try:
    status = main()
except Exception:  # noqa: BLE001
    traceback.print_exc()
finally:
    sys.stdout.flush()
    sys.stderr.flush()
    simulation_app.close()
sys.exit(status)
