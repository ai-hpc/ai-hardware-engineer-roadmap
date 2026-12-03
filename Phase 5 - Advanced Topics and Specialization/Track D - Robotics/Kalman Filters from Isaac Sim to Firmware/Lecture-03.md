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

[`labs/isaac_record.py`](labs/isaac_record.py) is a standalone recorder. **Executed on an Isaac Sim workstation, not in CI:** Isaac Sim 6.1.0 (source build 6.1.0-rc.26) on Windows 11 with an RTX 4060 8 GB, on December 2, 2026, driving the Jetbot from the Isaac assets (the course's Isaac lectures use 6.1 examples; the current release is 6.2.0). A run drives the course profile for 21 s at 200 Hz: about 15 s of CPU physics after 30–90 s of headless start-up. Record with Isaac Sim's own Python, then run the course's filters on the log with any Python:

```bash
./python.sh labs/isaac_record.py --out run1                                 # python.bat on Windows
./python.sh labs/isaac_record.py --assets-root /data/isaac-6.1 --out run1   # robot USD from a local mirror
./python.sh labs/isaac_record.py --gui --out run1                           # watch it in the Isaac Sim window
python3 labs/filters_on_log.py run1.csv run1.json --seeds 10                 # validator, planar EKF, attitude ESKF
```

The core of the loop:

```python
SimulationManager.setup_simulation(dt=args.dt, device="cpu")        # physics step = IMU period
stage_utils.add_reference_to_stage(usd_path=usd_path, path=args.robot_path)
spawn_z = -lowest_collider_z(args.robot_path) + 0.002               # wheels on the ground, not in it
imu = IMUSensor(IMU.create(f"{args.body_path}/imu"))                 # isaacsim.sensors.experimental.physics
robot = Articulation(args.robot_path, positions=[[0.0, 0.0, spawn_z]], reset_xform_op_properties=True)
app_utils.play(); simulation_app.update()
for k in range(steps):
    robot.set_dof_velocity_targets(wheel_targets(lagged_command(k * dt)))   # the generator's profile
    SimulationManager.step(steps=1)
    acc = imu.get_data()["linear_acceleration"]                      # specific force, +g at rest
    pos, quat = (a.numpy()[0] for a in body.get_world_poses())       # (w, x, y, z), body -> world
    angles = robot.get_dof_positions().numpy()[0]                    # wheel angles, as an encoder counts them
# afterwards: the gyro, the wheel rates and the true speed and yaw rate are central differences
# of quat, angles and pos, stamped with simulation time (k + 1) * dt
```

**What the first real run found.** Seven problems, none of them visible in the documentation. The script handles each one, and the validator catches the ones a log can show:

| Symptom | Cause | What the recorder does |
|---|---|---|
| `get_assets_root_path()` raises "Could not find assets root folder" | It checks the asset server's *folders*. On the test network that returned `ERROR_CONNECTION`, while the files themselves still downloaded, at 37 KB/s | Calls it with `skip_check=True`; `--assets-root` reads a local mirror (the Jetbot is two files, 32 MB) |
| The first version exited 0 and wrote nothing | In 6.x `SimulationApp.close()` ends the Python process, and the log was written after it | Writes everything before `close()` |
| The Jetbot ended on its tail, its accelerometer reading +9.80 m/s² along body x | At the asset origin its wheels start 3.4 cm inside the ground, and the solver flings it out | Spawns the lowest collider 2 mm above the ground, settles for 1 s, refuses a log whose static z reading is not +g |
| Commanded turns came out as straight lines | The wheel joints are limited to 720 °/s (0.42 m/s). Above it both wheels clamp to the same speed, and the log still validates | Refuses a profile above 95% of the limit; `--speed-scale 0.6` by default |
| The gyro read −0.093 rad/s of pitch with the robot at rest | The TGS solver's resting-contact velocity: the chassis reports a rate it never turns at, and the IMU reads the body's velocity | Takes the gyro from the pose. The raw IMU (`--gyro imu`) fails `gyro_attitude_mismatch` at 0.095 rad/s |
| The wheels read 2.5 mm/s of speed at rest and a 0.003 rad/s turn | The same artifact in the joint velocities, which are rates relative to the chassis | Takes the wheel rates from differenced joint angles |
| With the PGS solver instead, the resting accelerometer had a standard deviation of 0.7–5 m/s² | PGS contact chatter | Keeps TGS and its accelerometer |

The wheel artifact is the subtle one, because it looks like a calibration error. Fitting the wheel radius and track to the truth gave −1.0% and −0.6% from the joint velocities, and +0.0% and +0.0% from differenced angles: the wheels roll at exactly their collider radius. The manifest records each source and how far the solver-reported rates were from the pose-derived ones.

**Watching it.** `--gui` opens the Isaac Sim window instead of running headless, and the Jetbot drives down an aisle of Isaac's Simple Warehouse. Use `--env grid` for the plain grid floor or `--env none` for the bare ground plane. Start it from the workstation's desktop: a window opened from an SSH session is invisible. The camera follows the robot while the drive plays with the chassis's true path drawn in green, at real time or slower: on the RTX 4060, rendering a frame every 15 ms of simulated time stretched the 21 s drive to about 35 s. Afterwards the camera frames the whole path, and the script runs Lecture 05's planar EKF on one seeded noisy copy of the log. It then draws the 1 Hz position fixes (yellow), wheels + gyro dead reckoning (red) and the EKF with the fixes (blue). Until you close the window, the robot replays the drive over them; the replays are not recorded.

The window does not touch the data:

* **The warehouse is scenery only.** Before play, `scenery_only` strips the physics schemas from every layer that composes it; the 6.1 asset carries 781 colliders. PhysX never sees the warehouse, and the robot rolls on the hidden ground plane.
* **App updates only render.** After play the recorder switches off `/app/player/playSimulations`, so physics advances only through `SimulationManager.step`.

The GUI run's CSV was byte-identical to the headless run's, with and without the warehouse (December 3, 2026).

If you mirror the assets, also mirror what the warehouse's MDL materials name: two modules beside them (`OmniUe4Base.mdl` and `OmniUe4Function.mdl`) and 14 textures that no USD file mentions. Without the modules the materials fail to compile and render red.

The picture holds a surprise: the blue EKF strays further from the truth than the red dead reckoning. Over 10 noise seeds on this log, the EKF's position RMSE was 4.9 cm (2.5–8.0) and dead reckoning's 1.0 cm (0.4–2.9).

* **Not the process noise.** With \( \sigma_a \) and \( \sigma_\alpha \) ten times smaller, the EKF got worse, 6.6 cm.
* **The initial covariance.** `default_p0()` puts 10 cm of uncertainty on the start position, as much as one fix. So at the first fix (t = 1 s) the filter moves halfway to it (gain 0.50), while dead reckoning keeps the exact spawn pose. Given that pose to 1 mm and 1 mrad (P0 = 10⁻⁶ on x, y and yaw), the EKF gets 1.0 cm, the same as the wheels.

Over 21 s without wheel slip, 10 cm fixes cannot improve on odometry. They earn their place when the wheels slip (Lecture 05, §4) or the drive is long enough for odometry to drift. [`filter_tracks.py`](labs/filter_tracks.py) computes all three filters and the EKF's 95% position ellipse from the course modules; run it on your log (`--p0 0.001` gives the known start) and read it before you trust the colors. The hands-on course [Kalman Filter Inside Isaac Sim](../Kalman%20Filter%20Inside%20Isaac%20Sim/README.md) takes this window apart lesson by lesson.

Decisions you must make and write into the manifest:

* **The IMU must sit under a rigid body,** and moving it while the simulation plays invalidates it (Isaac course, Lecture 07). Attach it to the chassis prim that you also read ground truth from, or record the fixed transform between them.
* **Gravity.** The filter expects specific force: +g on the up axis at rest. In 6.1 `IMUSensor.get_data()` reports exactly that by default (it measured 9.80667 m/s² here, Isaac's g), and the recorder refuses a log whose static z reading is not +g. 5.x scripts used `isaacsim.sensors.physics`; 6.0 deprecated it in favor of the experimental extension, whose result fields are `linear_acceleration` and `angular_velocity` (the 5.x names were `lin_acc` and `ang_vel`).
* **Smoothing.** The IMU offers rolling-average filters per measurement. Leave them off for raw data or record the window, because averaging changes the noise model and adds delay.
* **Physics step = sample period.** A physics sensor is read every physics step. Recording at 200 Hz with a 60 Hz physics step gives repeated samples, and the validator's `dt_mismatch` check reports them.
* **Asset paths and joint names** differ between robots and Isaac versions. The script takes them as arguments; open the asset in the GUI and copy them instead of guessing.

## 4. Validate before you filter

`validate(log)` returns findings. Every check exists because the mistake it catches is common and silent:

| Finding | Catches | How |
|---|---|---|
| `gravity_sign` / `gravity_magnitude` | gravity convention flipped, wrong units | median static `acc_z` vs +g |
| `gyro_yaw_mismatch` | gyro sign flipped, axes swapped, IMU mounted rotated | gyro rotated into the world with the *true* attitude, slope against true yaw rate |
| `gyro_attitude_mismatch` | a rate the body never turns at (a solver artifact), wrong roll or pitch axis | gyro integrated over 1 s windows from the true attitude; median drift above 0.005 rad/s for a clean log, 0.05 for a noisy one |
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

The tests in [`labs/test_filters.py`](labs/test_filters.py) (`LogContract`) apply each mistake to a clean log and require the matching finding. The yaw check rotates the measured rate into the world frame with the true attitude, so it also works for the 3-D tilt logs, not only for a robot on flat ground. It cannot see a phantom *pitch* rate on a level robot, which is why `gyro_attitude_mismatch` exists: the Isaac run above produced exactly that, and the test injects the same 0.095 rad/s.

## 5. Add noise outside the simulator

The recorder saves *ideal* sensor values. `add_noise(clean, NoiseSpec(), seed=4, fix_rate=1.0, fix_delay=0.0)` then adds gyro white noise and a bias random walk, accelerometer and wheel noise, and generates position fixes from ground truth with an optional delivery delay. It records the seed and densities in the manifest and refuses a log that already has noise. One expensive simulator run thus becomes dozens of independent noisy logs, which is exactly what the Monte Carlo tests of Lecture 07 need. Sensor noise is also explicit and reproducible, rather than hidden inside a simulator setting. The simulator side is reproducible too: two recordings with the same arguments were byte-identical (PhysX on the CPU).

[`labs/filters_on_log.py`](labs/filters_on_log.py) does this for you: it validates a recording, adds noise with N seeds, and runs the planar EKF (Lecture 05) and the attitude ESKF (Lecture 06) on every noisy copy. **Measured here** on the Isaac Jetbot recording, 20 seeds, against the averaged 99% band [1.78, 4.60] for the NEES on \( [p_x, p_y, \theta] \) (3 is ideal):

| Planar EKF on | NEES mean | NEES max | Steps inside the band | Position RMSE | Wheel updates gated |
|---|---|---|---|---|---|
| Isaac, wheel rates from joint angles (default) | 2.02 | 3.44 | 67% | 0.051 m | 109 of 21,000 |
| Isaac, wheel rates from joint velocities (`--wheels velocity`) | 3.13 | 10.89 | 48% | 0.054 m | 123 |
| `synthetic_drive`, same seeds | 2.20 | 3.01 | 76% | 0.057 m | 4 |

With encoder-style wheels the filter is as consistent on Isaac data as on the synthetic drive. With the joint velocities its NEES climbs through the run: the filter estimates the gyro bias *against* the wheels, so the wheels' 0.003 rad/s phantom turn becomes a yaw drift that the filter is confident about. The attitude ESKF's result on the same drive is in Lecture 06.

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
3. **Independent transfer.** On an Isaac Sim workstation, record the Jetbot with `isaac_record.py` and run `filters_on_log.py` on it. Then record twice more, once with `--gyro imu` and once with `--wheels velocity`, and explain what the validator and the planar EKF's NEES show for each. If you record your own robot and the static check fails, fix the scene or the IMU configuration, not the data.

**Deliverable:** the clean and noisy logs with manifests, the validator output, and `log_notes.md` listing the Isaac Sim version, asset, prim paths, joint names and IMU settings. **Acceptance:** `validate` returns no findings, the manifest states every convention, and the deliberate-mistake table is complete.

## Failure clinic and self-check

**Failure clinic:** the IMU is created under the robot root rather than the chassis, and reports the root's motion. Physics runs at 60 Hz while the log claims 200 Hz. The quaternion is read as (x, y, z, w) because a ROS message was the source. Noise is added inside the simulator with an unknown seed, so the Monte Carlo runs are not independent. The robot is commanded beyond its joint velocity limit, so it drives straight through every turn and the log still validates. The wheel rates are the joints' reported velocities, which carry the chassis's solver artifact, and the filter then fits the artifact as a calibration error.

1. **Why add noise after recording instead of in the simulator?** Reproducibility and independence: one seeded call per run, documented in the manifest, many runs from one recording.
2. **The validator reports `gyro_yaw_mismatch` with slope −1.0. What happened?** The gyro z sign is flipped, or the IMU is mounted upside down.
3. **Why does the gyro check use the true attitude?** On a tilted body, body z is not world z; rotating by the true attitude compares like with like.
4. **Which real-world error is impossible to find in a simulated log?** Any effect you did not model, such as vibration or temperature drift. That is why Lecture 10 records on the real sensor.

[Previous: sensor models](Lecture-02.md) · [Course index](README.md) · [Next: the linear Kalman filter done right](Lecture-04.md)
