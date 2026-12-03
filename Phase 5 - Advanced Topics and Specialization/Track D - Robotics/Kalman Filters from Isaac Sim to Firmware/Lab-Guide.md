# Kalman filter firmware laboratory guide

[Course overview](README.md) · [Capstone](Lecture-12.md) · [Sources](Sources.md)

The labs implement every filter twice: a float64 Python reference that pins down the mathematics, and one portable float32 C core that runs on the ESP32, on a Jetson and in the host tests. Python modules use only the standard library, and the C code needs only a C11 compiler. They download nothing, open no hardware unless you ask, and run in this roadmap's CI on every change. ESP-IDF and ROS 2 code is provided and labeled **upstream documented, not executed here** until you run it. The Isaac Sim recorder was executed on a workstation, outside CI (see below).

## What is implemented and tested here

| File | Implemented behavior | What it does not establish |
|---|---|---|
| [kfmath.py](labs/kfmath.py), [quat.py](labs/quat.py) | Small dense matrices, Cholesky, SPD inverse, angle wrap; Hamilton quaternions (wxyz), exp/log maps, local attitude error | Performance; numerical behavior of other libraries |
| [consistency.py](labs/consistency.py) | NEES, NIS, chi-square CDF and quantiles (standard library), averaged bands, gates, `NisMonitor`, the strict constant-velocity Monte Carlo | Whiteness tests (an exercise in Lecture 07) |
| [sensor_models.py](labs/sensor_models.py) | Density ↔ per-sample conversions, bias random walk, overlapping Allan deviation, encoder quantization | Temperature effects, scale and misalignment errors |
| [sim_log.py](labs/sim_log.py) | The `kf-sim-log/1` schema and manifest, validator (gravity sign, gyro axis, gyro against the true attitude, wheel radius, clock, quaternion, fix time), seeded `synthetic_drive` and `synthetic_tilt`, `add_noise` for clean recordings | That a real or Isaac recording is free of effects the validator does not check |
| [kf_linear.py](labs/kf_linear.py) | Joseph-form gated linear KF, the tilt filter with trapezoidal or end-point integration, the complementary filter | — |
| [ekf_planar.py](labs/ekf_planar.py) | Planar EKF (6 states), Jacobian, wheel odometry, event stream from logs, `ReplayEKF` for late measurements, model-matched simulation, `drive_nees`; opt-in exact (Van Loan) process noise, `PlanarParams(exact_q=True)` | Slip modeling beyond gating; accelerometer-aided speed |
| [eskf_attitude.py](labs/eskf_attitude.py) | Attitude ESKF (6-state error), trapezoidal integration, accelerometer update with magnitude and NIS gates, reset Jacobian, world-axis variance; `WheelAcceleration` removes a driving robot's own acceleration | Magnetometer or other heading aiding (exercise) |
| [filters_on_log.py](labs/filters_on_log.py) | Validator, planar EKF Monte Carlo NEES (manifest and calibrated wheel geometry) and three attitude-ESKF variants on any recorded log, with seeded noise added to a clean one | Behavior on logs from real sensors |
| [filter_tracks.py](labs/filter_tracks.py) | The tracks the Isaac Sim window draws: the planar EKF (initial doubt set by `--p0`), the same filter told its start, and dead reckoning, on one seeded noisy copy, plus the 95% position ellipse; CLI with `--seed`, `--fix-rate`, `--p0`; camera fixes instead of position fixes with `--landmarks` and `--camera` (exact process noise unless `--q first-order`) | A Monte Carlo verdict (one noise seed per run; use `filters_on_log.py` or `visual_consistency.py` for NEES) |
| [landmarks.py](labs/landmarks.py) | Range and bearing from the camera's mounting point to a landmark at a known position: model, analytic Jacobian, wrapped and gated EKF update; the camera log reader (leaves out boards cut by the image edge); the detection-accuracy report (`python3 landmarks.py RUN.landmarks.csv RUN.camera.json`) | Landmarks without IDs (data association) |
| [visual_fixes.py](labs/visual_fixes.py) | ArUco detection with AprilTag corner refinement, `solvePnP` (IPPE_SQUARE), chassis-frame range and bearing, true values from the recorded camera pose, the board-in-picture rule; needs OpenCV and NumPy | Lens distortion, motion blur, lighting changes |
| [ins_eskf.py](labs/ins_eskf.py) | Drone navigation filter: 15-state error-state KF (position, velocity, attitude, accelerometer and gyro biases) driven by an integrating IMU, with GNSS position and velocity, barometer and 3-axis magnetometer updates, NIS gates, Joseph form and the attitude reset | Wind estimation, GNSS latency, magnetic disturbance modelling |
| [quad_sim.py](labs/quad_sim.py), [quad_control.py](labs/quad_control.py), [drone_flight.py](labs/drone_flight.py) | A CPU quadrotor (RK4, motor lag, drag, ground) with seeded IMU, GNSS, barometer and magnetometer models (outages, glitches, drift, hard iron); a geometric flight controller, waypoint missions and a covariance failsafe; the closed loop flying on the filter's estimate (`--outage`, `--mag-offset`, `--fly-on truth`) | Aerodynamics beyond linear drag; real flight-controller timing |
| [drone_record.py](labs/drone_record.py) | The same closed loop with Isaac Sim's physics: NTNU ARL-Robot-1 flies on its own estimate; `--gui` shows it over a photographed park sky and a grass field (`data/grass_field.jpg`) with the true path, the estimate, its 95% ring and the GNSS fixes | Executed on the course PC, not in CI |
| [visual_consistency.py](labs/visual_consistency.py) | NEES over noise seeds for the camera-fix EKF: as first built, exact process noise, edge rule, final bearing noise | Errors correlated across frames beyond what a wider \( R \) covers |
| [hil_protocol.py](labs/hil_protocol.py), [hil_host.py](labs/hil_host.py) | `$KF` frames with XOR checksum and sequence numbers, stdlib serial port, log-to-frames, host runner with round-trip timing and reference comparison | Behavior of a real UART or USB adapter |
| [firmware/kf_core/](labs/firmware/kf_core/kf_core.h) | C11 planar EKF and attitude ESKF (`kf_real` = float, or double with `-DKF_USE_DOUBLE`), frame codec | Execution time on the ESP32 or Jetson |
| [firmware/host/](labs/firmware/host/kf_host.c) | Command harness for parity tests; `kf_rt_linux.c` fixed-period loop with `clock_nanosleep`, best-effort `SCHED_FIFO` and `mlockall` | Real-time behavior of the machine running CI |
| [test_filters.py](labs/test_filters.py), [test_firmware_core.py](labs/test_firmware_core.py), [test_hil_protocol.py](labs/test_hil_protocol.py) | 69 tests: known answers, finite-difference Jacobians, consistency bands, negative cases, C parity in two precisions, protocol corruption, a full host run over a pseudo-terminal, the exact process noise against Van Loan's integral, camera fixes on the shipped camera log, the drone filter's transition, measurement and reset Jacobians, the quadrotor's sensors and a closed-loop flight with a GNSS outage | Hardware timing, sensor behavior |

**Executed on an Isaac Sim workstation, not in CI:** [isaac_record.py](labs/isaac_record.py), on Isaac Sim 6.1.0 (source build 6.1.0-rc.26), Windows 11 and an RTX 4060 8 GB on December 2, 2026, recording the Jetbot. [Lecture 03](Lecture-03.md) lists what that run found and what `filters_on_log.py` measured on it. On December 3 it also ran with `--gui`. That opens the Isaac Sim window, places the drive in Isaac's Simple Warehouse as scenery only, and draws the true path and the planar EKF into the scene; the replays animate the filter with its 95% ellipse. Its log was byte-identical to the headless one. The hands-on course [Kalman Filter Inside Isaac Sim](../Kalman%20Filter%20Inside%20Isaac%20Sim/README.md) is built on this window. Later on December 3 it ran with `--camera`: the Jetbot's own camera at 10 Hz, six ArUco boards, detection with the OpenCV 4.14 that Isaac Sim's Python ships. The log was again byte-identical, and its camera log and detections ship in `labs/data/`.

**Not executed here:** [firmware/esp32_kf/](labs/firmware/esp32_kf/main/app_main.c) (ESP-IDF 6.x project), [firmware/jetson_ros2/](labs/firmware/jetson_ros2/src/kf_node.cpp) (ROS 2 Jazzy package and `robot_localization` config).

**Local validation:** on December 3, 2026 the 69 tests passed with Python 3.12.3 and GCC 13.3 on Ubuntu (Linux 6.8, x86-64), in about 67 seconds. The C-compiling and pseudo-terminal tests skip on a machine without `cc` or without Linux pseudo-terminals, and the board-in-picture test without OpenCV.

## Run from the repository root

These commands are **tested here**.

```bash
KF_COURSE='Phase 5 - Advanced Topics and Specialization/Track D - Robotics/Kalman Filters from Isaac Sim to Firmware'
python3 -m unittest discover -s "$KF_COURSE/labs" -p 'test_*.py' -v
```

To use a module interactively:

```bash
cd "$KF_COURSE/labs"
python3 -c "from sim_log import synthetic_drive, validate; print(validate(synthetic_drive(seed=7)))"
```

## How the labs map to lectures

| Lecture | Lab module | Worked example → guided variation → transfer |
|---|---|---|
| [02](Lecture-02.md) | `sensor_models` | Recover \( N \) from an Allan deviation; change the record length; fill a model card from your IMU |
| [03](Lecture-03.md) | `sim_log`, `isaac_record`, `filters_on_log` | Validate synthetic logs; break conventions on purpose; record in Isaac Sim and filter the recording |
| [04](Lecture-04.md) | `kf_linear` | Reproduce the integration-rule table; change motion and rate; decide your IMU's rule from NIS |
| [05](Lecture-05.md) | `ekf_planar` | Slip case; gyro-as-input structure; accelerometer-aided speed |
| [06](Lecture-06.md) | `eskf_attitude` | Observability table and the driving-robot correction; reset and gate ablations; magnetometer update |
| [07](Lecture-07.md) | `consistency`, `drive_nees` | Strict Monte Carlo table; `sigma_a` sweep; real-log NIS and whiteness |
| [08](Lecture-08.md) | `ReplayEKF` | Late-fix table; delay and calibration sweep; snapshot-on-fix replay |
| [09](Lecture-09.md) | `firmware/kf_core`, `test_firmware_core` | Both builds; deliberate bugs; sparse predict with parity |
| [10](Lecture-10.md) | `firmware/esp32_kf`, `hil_host` | SENSOR-mode table; timer vs delay; HIL replay against the reference |
| [11](Lecture-11.md) | `firmware/host/kf_rt_linux.c`, `firmware/jetson_ros2` | Latency table; stale-message experiment; `robot_localization` comparison |
| [12](Lecture-12.md) | all, `NisMonitor` | Release record with fault injection and a monitor of demonstrated power |

## Rules for extending the labs

* Keep Python modules standard-library only and C sources C11 without allocation, so they run in CI and on the microcontroller.
* Every new check needs a negative case that shows it catches the failure it is meant to catch.
* Every statistical test uses fixed seeds and asserts a property with margin (a fraction inside a band, a mean within a range), never a single lucky value.
* Parity fixtures must keep every accept/reject decision clear of its threshold; assert that in the fixture.
* Do not assert timing thresholds in CI: shared runners are not real-time. Measure on the target and record the conditions.
