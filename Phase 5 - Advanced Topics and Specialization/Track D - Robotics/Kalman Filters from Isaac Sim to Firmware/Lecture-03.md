# Lecture 03 — Isaac Sim as the Ground-Truth Generator

Record ideal sensor data and exact ground truth from Isaac Sim, write it in a schema with a manifest, check its conventions with code, and add seeded noise outside the simulator.

**Prerequisites:** [Lecture 02](Lecture-02.md); [Isaac Sim and Isaac Lab](../Isaac%20Sim%20and%20Isaac%20Lab/README.md) Lecture 01 (stack and workflows), Lecture 03 (Core Experimental API) and Lecture 07 (physics sensors). **Effort:** reading 1.5 hours, exercise 2–3 hours. **Hardware:** CPU for the validator and generator; an Isaac Sim workstation for recording. **Roles:** simulation and test engineer, state-estimation engineer.

**Misconception this lecture corrects:** "simulated sensor data is correct by construction." The simulator computes what you asked for, in its own frame, units, clock and sign conventions. A z axis that reports −g at rest, an IMU mounted upside down, or a log stamped with wall-clock time are all "correct" simulator output and all break a filter. Check conventions with code before the first filter run.

## 1. Why simulate an estimator

On a real robot you rarely know the true pose at 200 Hz. In simulation you do, at every physics step. Three things become possible:

* **Error, not plausibility.** You measure estimate minus truth, not whether the plot looks smooth.
* **Consistency.** With many runs you test whether the covariance matches the error (Lecture 07). That needs ground truth and many seeds.
* **Controlled faults.** You inject a bias step, a slipping wheel or a late fix, on purpose and at a known time.

## 2. The log contract

Isaac Sim recordings and the synthetic generator write the same schema, `kf-sim-log/1`. That is why every lab runs on a CPU, and why a recording from your workstation replays on the ESP32 in Lecture 10.

| Columns | Meaning | Units, frame |
|---|---|---|
| `t` | simulation time of the sample | s, simulator clock |
| `gyro_x..z`, `acc_x..z` | IMU angular rate and specific force | rad/s and m/s², IMU/body frame |
| `wheel_l`, `wheel_r` | wheel joint velocities | rad/s |
| `gt_x..z`, `gt_qw..qz` | true body position and attitude | m; quaternion (w, x, y, z), body→world, z-up |
| `gt_v`, `gt_wz` | true forward speed and world yaw rate | m/s, rad/s |
| `fix_valid`, `fix_t`, `fix_x`, `fix_y` | position fix delivered in this row, and the time it was *taken* | s, m |

The JSON manifest states the schema, the source (`isaac-sim` or `synthetic`), `imu_dt`, `world_frame: z-up`, `accel_convention: specific_force`, the quaternion order and meaning, gravity, units, the robot's wheel radius and track width, and how noise was added (`applied_by`, seed, densities). [`labs/sim_log.py`](labs/sim_log.py) reads and writes both files.

## 3. Recording in Isaac Sim 6.x

[`labs/isaac_record.py`](labs/isaac_record.py) is a standalone recorder. **Upstream documented API, not executed in this repository:** it follows the Core Experimental API and the experimental physics IMU as taught in the Isaac course (6.1 examples; the current release is 6.2.0). The core of the loop:

```python
stage_utils.create_new_stage()
SimulationManager.setup_simulation(dt=args.dt, device="cpu")       # physics step = IMU period
GroundPlane("/World/ground")
stage_utils.add_reference_to_stage(usd_path=args.robot_usd, path=args.robot_path)
robot, body = Articulation(args.robot_path), RigidPrim(args.body_path)
imu = IMUSensor(IMU.create(f"{args.body_path}/imu"))                # isaacsim.sensors.experimental.physics
app_utils.play(); simulation_app.update()
for _ in range(steps):
    robot.set_dof_velocity_targets(wheel_targets(command(t)))       # same speed profile as the generator
    SimulationManager.step(steps=1)
    t = SimulationManager.get_simulation_time()                     # simulator clock, never wall clock
    reading = imu.get_data()                                        # linear_acceleration, angular_velocity
    pos, quat = (a.numpy()[0] for a in body.get_world_poses())      # (w, x, y, z)
```

Decisions you must make and write into the manifest:

* **The IMU must sit under a rigid body,** and moving it while the simulation plays invalidates it (Isaac course, Lecture 07). Attach it to the chassis prim that you also read ground truth from, or record the fixed transform between them.
* **Gravity.** The filter expects specific force: +g on the up axis at rest. The recorder refuses to save a log whose static z reading is not +g and tells you to enable the IMU's gravity reading for your version. 5.x scripts used `isaacsim.sensors.physics`; 6.0 deprecated it in favor of the experimental extension, whose result fields are `linear_acceleration` and `angular_velocity` (the 5.x names were `lin_acc` and `ang_vel`).
* **Smoothing.** The IMU offers rolling-average filters per measurement. Leave them off for raw data or record the window, because averaging changes the noise model and adds delay.
* **Physics step = sample period.** A physics sensor is read every physics step. Recording at 200 Hz with a 60 Hz physics step gives repeated samples, and the validator's `dt_mismatch` check reports them.
* **Asset paths and joint names** differ between robots and Isaac versions. The script takes them as arguments; open the asset in the GUI and copy them instead of guessing.

## 4. Validate before you filter

`validate(log)` returns findings. Every check exists because the mistake it catches is common and silent:

| Finding | Catches | How |
|---|---|---|
| `gravity_sign` / `gravity_magnitude` | gravity convention flipped, wrong units | median static `acc_z` vs +g |
| `gyro_yaw_mismatch` | gyro sign flipped, axes swapped, IMU mounted rotated | gyro rotated into the world with the *true* attitude, slope against true yaw rate |
| `wheel_speed_mismatch` | wrong wheel radius, swapped or reversed wheel | wheel-derived speed vs true speed |
| `quaternion_norm` | wrong order (xyzw read as wxyz), corrupted columns | unit norm |
| `time_not_increasing`, `dt_mismatch` | wall-clock stamps, repeated or dropped samples | monotonic time, constant period |
| `fix_time` | a fix stamped in the future or older than the stated delay | `t - delay <= fix_t <= t` |
| `non_finite`, `manifest_missing`, `convention` | NaN, missing metadata | direct checks |

**Tested here:**

```python
from sim_log import SimLog, synthetic_drive, validate
log = synthetic_drive(seed=7)
print(validate(log))                                             # []
flipped = SimLog([dict(r, acc_z=-r["acc_z"]) for r in log.rows], log.manifest)
print([f.code for f in validate(flipped)])                       # ['gravity_sign']
```

The tests in [`labs/test_filters.py`](labs/test_filters.py) (`LogContract`) apply each mistake to a clean log and require the matching finding. The gyro check rotates the measured rate into the world frame with the true attitude, so it also works for the 3-D tilt logs, not only for a robot on flat ground.

## 5. Add noise outside the simulator

The recorder saves *ideal* sensor values. `add_noise(clean, NoiseSpec(), seed=4, fix_rate=1.0, fix_delay=0.0)` then adds gyro white noise and a bias random walk, accelerometer and wheel noise, and generates position fixes from ground truth with an optional delivery delay. It records the seed and densities in the manifest and refuses a log that already has noise. One expensive simulator run thus becomes dozens of independent noisy logs, which is exactly what the Monte Carlo tests of Lecture 07 need. Sensor noise is also explicit and reproducible, rather than hidden inside a simulator setting.

## 6. What the simulator cannot validate

| Real effect | In this pipeline | Consequence |
|---|---|---|
| Vibration, motor electrical noise, aliasing | absent unless you add it | real accelerometer noise is often far above the datasheet floor while driving |
| Temperature-driven bias drift | modeled only as a random walk | warm-up drift can exceed the walk in the first minutes |
| Scale-factor and axis-misalignment errors | absent | a 1% gyro scale error is 3.6° per full turn |
| Wheel slip on real floors | depends on the contact model and friction you set | tune slip detection on the real robot too |
| Transport latency and jitter | absent in a log replay | Lectures 08, 10 and 11 measure it on the hardware |

## 7. Exercise

**Exercise / pseudocode** (CPU; Isaac Sim optional):

1. **Worked example.** Generate `synthetic_drive(seed=7)` and `synthetic_tilt()`, write both with `write_log`, read them back and validate them.
2. **Guided variation.** Apply three mistakes on purpose (negate `gyro_z`, set the manifest wheel radius to 0.066, swap the quaternion order), and record which finding each produces. Then make a mistake the validator does *not* catch (for example, a constant 0.5 s offset on every `t`) and explain why.
3. **Independent transfer.** On an Isaac Sim workstation, record a differential-drive robot with `isaac_record.py`. If the static check fails, fix the IMU configuration, not the data. Validate, add noise with three seeds, and keep the clean recording.

**Deliverable:** the clean and noisy logs with manifests, the validator output, and `log_notes.md` listing the Isaac Sim version, asset, prim paths, joint names and IMU settings. **Acceptance:** `validate` returns no findings, the manifest states every convention, and the deliberate-mistake table is complete.

## Failure clinic and self-check

**Failure clinic:** the IMU is created under the robot root rather than the chassis, and reports the root's motion. Physics runs at 60 Hz while the log claims 200 Hz. The quaternion is read as (x, y, z, w) because a ROS message was the source. Noise is added inside the simulator with an unknown seed, so the Monte Carlo runs are not independent.

1. **Why add noise after recording instead of in the simulator?** Reproducibility and independence: one seeded call per run, documented in the manifest, many runs from one recording.
2. **The validator reports `gyro_yaw_mismatch` with slope −1.0. What happened?** The gyro z sign is flipped, or the IMU is mounted upside down.
3. **Why does the gyro check use the true attitude?** On a tilted body, body z is not world z; rotating by the true attitude compares like with like.
4. **Which real-world error is impossible to find in a simulated log?** Any effect you did not model, such as vibration or temperature drift. That is why Lecture 10 records on the real sensor.

[Previous: sensor models](Lecture-02.md) · [Course index](README.md) · [Next: the linear Kalman filter done right](Lecture-04.md)
