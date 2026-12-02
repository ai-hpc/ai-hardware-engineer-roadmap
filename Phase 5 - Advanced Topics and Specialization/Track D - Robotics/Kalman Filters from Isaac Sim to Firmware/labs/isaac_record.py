"""Record a clean sensor log from Isaac Sim 6.x for the Kalman labs.

UPSTREAM DOCUMENTED API, NOT EXECUTED IN THIS REPOSITORY. It follows the Isaac
Sim 6.x Core Experimental API and the experimental physics IMU used in the Isaac
Sim and Isaac Lab course (Lectures 03 and 07). Run it with Isaac Sim's own
Python, for example:

    ./python.sh isaac_record.py --robot-usd <path or URL to a differential-drive robot USD> \
        --robot-path /World/Robot --body-path /World/Robot/chassis \
        --left-joint left_wheel_joint --right-joint right_wheel_joint \
        --wheel-radius 0.03 --track-width 0.11 --out run1

Prim paths and joint names depend on the asset: open it in the GUI first and
copy them. The script writes run1.csv and run1.json in the kf-sim-log/1 schema
with *ideal* sensor values (noise is added afterwards, seeded, by
sim_log.add_noise) and refuses to save a log whose static accelerometer reading
is not the specific force +g along body z.
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--robot-usd", required=True)
parser.add_argument("--robot-path", default="/World/Robot")
parser.add_argument("--body-path", required=True, help="rigid body the IMU is attached to")
parser.add_argument("--left-joint", required=True)
parser.add_argument("--right-joint", required=True)
parser.add_argument("--wheel-radius", type=float, required=True)
parser.add_argument("--track-width", type=float, required=True)
parser.add_argument("--dt", type=float, default=0.005, help="physics and IMU period (s)")
parser.add_argument("--out", default="isaac_run")
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402  (must be created before other isaacsim imports)

simulation_app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
from isaacsim.core.experimental.objects import GroundPlane  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.sensors.experimental.physics import IMU, IMUSensor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_log import DEFAULT_PROFILE, SCHEMA, SimLog, validate, write_log  # noqa: E402

GRAVITY = 9.81


def field(reading, name):
    """IMU readings are dict-like in 6.x; accept attribute access too."""
    value = reading[name] if isinstance(reading, dict) else getattr(reading, name)
    return np.asarray(value, dtype=float).reshape(-1)


stage_utils.create_new_stage()
SimulationManager.setup_simulation(dt=args.dt, device="cpu")
GroundPlane("/World/ground")
stage_utils.add_reference_to_stage(usd_path=args.robot_usd, path=args.robot_path)
robot = Articulation(args.robot_path)
body = RigidPrim(args.body_path)
imu = IMUSensor(IMU.create(f"{args.body_path}/imu"))   # see Isaac course L07 for filter/gravity options

app_utils.play()
simulation_app.update()
names = list(robot.dof_names)
left, right = names.index(args.left_joint), names.index(args.right_joint)

segments, start = [], 0.0
for duration, v_target, w_target in DEFAULT_PROFILE:
    segments.append((start, start + duration, v_target, w_target))
    start += duration


def command(time):
    for t0, t1, v, w in segments:
        if t0 <= time < t1:
            return v, w
    return 0.0, 0.0


rows, static_acc_z = [], []
targets = np.zeros((1, len(names)))
for _ in range(int(round(start / args.dt))):
    t = SimulationManager.get_simulation_time()
    v_cmd, w_cmd = command(t)
    targets[0, left] = (v_cmd - w_cmd * args.track_width / 2) / args.wheel_radius
    targets[0, right] = (v_cmd + w_cmd * args.track_width / 2) / args.wheel_radius
    robot.set_dof_velocity_targets(targets)
    SimulationManager.step(steps=1)
    t = SimulationManager.get_simulation_time()
    reading = imu.get_data()
    acc, gyro = field(reading, "linear_acceleration"), field(reading, "angular_velocity")
    pos, quat = (a.numpy()[0] for a in body.get_world_poses())          # wxyz
    lin, ang = (a.numpy()[0] for a in body.get_velocities())
    qdq = robot.get_dof_velocities().numpy()[0]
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

app_utils.stop()
simulation_app.close()

median_z = statistics.median(static_acc_z)
if abs(median_z - GRAVITY) > 0.5:
    raise SystemExit(f"static acc_z median {median_z:.3f} is not +g: enable the IMU's gravity reading for your "
                     "Isaac Sim version (specific force) or fix the IMU frame before recording")
manifest = {"schema": SCHEMA, "source": "isaac-sim", "generator": {"script": "isaac_record.py",
            "robot_usd": args.robot_usd, "body_path": args.body_path}, "imu_dt": args.dt,
            "physics_dt": args.dt, "world_frame": "z-up", "accel_convention": "specific_force",
            "quaternion_order": "wxyz", "quaternion_meaning": "body_to_world", "gravity": GRAVITY,
            "units": {"t": "s", "gyro": "rad/s", "acc": "m/s^2", "wheel": "rad/s", "position": "m"},
            "robot": {"wheel_radius": args.wheel_radius, "track_width": args.track_width},
            "noise": {"applied_by": "none"}, "fix": {"rate_hz": 0.0, "delay_s": 0.0}}
log = SimLog(rows, manifest)
problems = validate(log)
for finding in problems:
    print("FINDING", finding.code, finding.detail)
write_log(log, Path(args.out + ".csv"), Path(args.out + ".json"))
print(f"wrote {len(rows)} rows to {args.out}.csv; findings: {len(problems)}")
