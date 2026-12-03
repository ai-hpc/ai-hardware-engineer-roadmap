# Kalman Filters from Isaac Sim to Firmware — Source Register

[Course overview](README.md) · [Lab guide](Lab-Guide.md)

**Checked: December 2, 2026.** Every version, API and hardware figure in this course is pinned to its primary source on that date, or to this roadmap's own compatibility records where those are the stronger evidence. Results labeled **measured here** were produced by this repository's labs on the review machine (Python 3.12.3, GCC 13.3, Ubuntu, Linux 6.8, x86-64) and are reproducible from the stated seeds; a number from a document is not a measurement made here.

## Platforms and versions

| Item | Pin and evidence | Lectures | Notes and limits |
|---|---|---|---|
| Isaac Sim | 6.2.0 GA, October 14, 2026 ([release](https://github.com/isaac-sim/IsaacSim/releases/tag/v6.2.0), [release notes](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/overview/release_notes.html)); course examples follow the 6.1 baseline of the [Isaac course](../Isaac%20Sim%20and%20Isaac%20Lab/Compatibility.md) | 03, 11 | No newer release found on the check date |
| Isaac Sim, executed | 6.1.0 source build (6.1.0-rc.26), Windows 11, RTX 4060 8 GB, December 2, 2026; Jetbot from the 6.1 assets (`/Isaac/Robots/NVIDIA/Jetbot/jetbot.usd`, two files, 32 MB) | 03, 06 | Not run in CI. PhysX TGS solver; the asset server's folder check returned `ERROR_CONNECTION` on the test network, so the robot was read from a local mirror. The `--gui` scenery is the 6.1 Simple Warehouse (`/Isaac/Environments/Simple_Warehouse/warehouse.usd`, 154 files, 286 MB with the MDL modules and textures its materials name) |
| Isaac Sim physics IMU | [IMU sensor](https://docs.isaacsim.omniverse.nvidia.com/latest/sensors/isaacsim_sensors_physics_imu.html); [6.0 migration to `isaacsim.sensors.experimental.physics`](https://docs.isaacsim.omniverse.nvidia.com/latest/migration_guides/isaac_sim_6_0/sensors_physics_to_experimental_physics.html) | 03 | Result fields renamed `lin_acc` → `linear_acceleration`, `ang_vel` → `angular_velocity`; rolling-average filters per measurement; noise is the user's to add |
| ESP-IDF | v6.0 released March 2026 ([Espressif announcement](https://www.espressif.com/en/news/ESP_IDF_6.0), [developer blog](https://developer.espressif.com/blog/2026/03/idf-v6-0-release/)); stable docs resolved to 6.1 at this roadmap's [2026-10-18 Espressif review](../../../Phase%202%20-%20Embedded%20Systems/2.%20Embedded%20Software/Espressif/Education/Lecture/Lecture-03.md); [version policy](https://docs.espressif.com/projects/esp-idf/en/stable/versions.html) | 10 | The firmware uses the `i2c_master` driver (5.2+) and `esp_driver_*` component names (5.3+); **not built here** |
| esp-dsp | [Component registry](https://components.espressif.com/components/espressif/esp-dsp), Kalman example "13-value state vector" for IMU attitude and gyro errors (1.8.x listings) | 06, 10 | An alternative implementation to compare; conventions must be checked |
| micro-ROS for ESP-IDF | [Component registry](https://components.espressif.com/components/micro-ros/micro_ros_espidf_component): Jazzy maps to the 24.x.y line, Kilted 25.x.y, Lyrical 26.x.y | 10 (alternative) | Not used by the course firmware, which uses a plain UART protocol |
| MPU-6050 | [TDK InvenSense product page](https://invensense.tdk.com/products/motion-tracking/6-axis/mpu-6050/) and the MPU-6000/6050 register map, revision 4.2 | 10 | Register values used: `PWR_MGMT_1`=0x01, `CONFIG`=0x03, `SMPLRT_DIV`=0x04, ±2 g, ±250 °/s; check part lifecycle and clones |
| Jetson Orin Nano 8GB | [Super developer kit](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/): up to 67 INT8 TOPS, 102 GB/s (68 GB/s originally), 1.7 GHz CPU | 11 | Peak figures from NVIDIA; the course measures only the CPU loop |
| JetPack / Jetson Linux | 7.2.1 / 39.2.1, Ubuntu 24.04, kernel 6.8, per the roadmap's [Jetson compatibility record](../../../Phase%204%20-%20Track%20B%20-%20Nvidia%20Jetson/Compatibility.md) (2026-10-18); [7.2 archive](https://developer.nvidia.com/embedded/jetpack/downloads/archive-7.2); NVIDIA's [downloads page](https://developer.nvidia.com/embedded/jetpack/downloads) lists Jetson Linux 39.2.2 / JetPack 7.2.2 on the check date | 11 | Record the exact release you flash; JetPack 7.2 is the first JetPack 7 release supporting Orin |
| ROS 2 | Jazzy on Ubuntu 24.04 | 11 | Humble pairs with Ubuntu 22.04 / JetPack 6 |
| OpenCV ArUco and pose | [ArUco marker detection](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html), [Perspective-n-Point (solvePnP, IPPE)](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html); executed with 4.14 (Isaac Sim 6.1's Python, the shipped detections) and 4.6 (Ubuntu) | Hands-on 08–10 | `ArucoDetector` from 4.7, `detectMarkers` before it; on the same 210 frames, 4.14 found 580 markers and 4.6 found 594 |
| `robot_localization` | [State estimation nodes](https://docs.ros.org/en/rolling/p/robot_localization/state_estimation_nodes.html); [index](https://index.ros.org/p/robot_localization/): Jazzy 3.8.4, status maintained | 08, 11 | 15-state omnidirectional model; `smooth_lagged_data`, `history_length` for lagged data; lifecycle support is on the rolling branch |
| Jetson SPE / FSP | The roadmap's [FSP course](../../../Phase%204%20-%20Track%20B%20-%20Nvidia%20Jetson/4.%20FSP%20%28Firmware%20Support%20Package%29%20Customization/Guide.md) | 11 | R39 (JetPack 7.2) SPE guide not confirmed at that review |

## Methods and references

| Reference | Used for | Lectures |
|---|---|---|
| J. Solà, [Quaternion kinematics for the error-state Kalman filter](https://arxiv.org/abs/1711.02508) (arXiv 1711.02508) | ESKF propagation, local error, reset Jacobian | 06 |
| Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to Tracking and Navigation*, Wiley, 2001 | NEES/NIS consistency tests and bands | 07 |
| IEEE Std 952-1997 (fiber-optic gyro test procedures, Allan variance); Kalibr's [IMU noise model](https://github.com/ethz-asl/kalibr/wiki/IMU-Noise-Model) | Noise densities, per-sample conversion, Allan slopes | 02 |
| C. F. Van Loan, "Computing integrals involving the matrix exponential," IEEE Trans. Automatic Control, 1978 | Exact process-noise discretization (exercise; worked solution `PlanarParams(exact_q=True)`) | 05, hands-on 10 |
| G. J. Bierman, *Factorization Methods for Discrete Sequential Estimation*, Academic Press, 1977 | UD and square-root filters | 09 |
| T. D. Larsen et al., "Incorporation of time delayed measurements in a discrete-time Kalman filter," IEEE CDC 1998; S. Roumeliotis and J. Burdick, "Stochastic cloning," ICRA 2002 | Delayed measurements, state augmentation | 08 |
| R. Mahony et al., "Nonlinear complementary filters on the special orthogonal group," IEEE TAC 2008; S. Madgwick's orientation filter (2010 report) | Complementary-filter baselines | 06 |

## Measured here (reproducible from the labs)

| Result | Value | Conditions | Lecture |
|---|---|---|---|
| Allan deviation recovers white-noise density | \( 1.706\times10^{-4} \) vs true \( 1.7\times10^{-4} \) | 120,000 samples at 200 Hz, seed 1 | 02 |
| Tilt filter, integration rule | RMSE 0.17 mrad / NEES 1.37 (trapezoidal) vs 0.86 mrad / 23.96 (end-point); complementary filter 3.01 mrad | `synthetic_tilt(amplitudes=(0, 0.6, 0))`, datasheet \( Q \) | 04 |
| Planar EKF, slip | 50 wheel updates gated, all in [9.0, 10.0) s; bias 0.00948 vs 0.0101 rad/s | `synthetic_drive(seed=7, slip=(9, 10, 0.4))` | 05 |
| Planar EKF, model-matched consistency | mean NEES 5.98 (6 states), 100% of steps in the 99% band | 20 runs × 250 steps, dt 0.02 | 05, 07 |
| Planar EKF, realistic motion | mean NEES 1.7 (3 states), 64% inside, max 3.02 | `synthetic_drive` seeds 20–29 | 07 |
| Attitude ESKF, integration rule | NEES 1.55 / RMS 2.2 mrad (trapezoidal) vs NEES 33 / RMS 72 mrad (end-point) | `synthetic_tilt()` | 06 |
| Attitude ESKF, observability | yaw variance 2.5e-3 → 0.134 rad² in 20 s level and still; roll variance → 5.9e-8 | `synthetic_tilt(amplitudes=(0, 0, 0))` | 06 |
| Late fixes | RMSE 0.058 m replay, 0.108 m apply on arrival, 0.065 m drop, 0.056 m on time | seeds 3–5, 2 Hz fixes, 0.3 s delay, 2% wheel-radius error | 08 |
| float32 parity | planar ≤ 2.5e-4 σ; attitude 0.05 σ, roll/pitch 1.3e-5 rad, yaw 2.0e-4 rad; double build agrees to ~1e-9 | host GCC 13.3, `-O2` | 09 |
| Linux loop on a loaded VM | step 3.1 µs p50; wake-up latency 76 µs p50, 5.7 ms p99, 14 ms max; 26 overruns in 2,000 | 4 vCPU (AMD EPYC 9354P host), load ≈ 16, `SCHED_OTHER` | 11 |
| HIL link | IMU frame 102 B, wheel frame 46 B, host→device 22.7 KB/s | synthetic log, 200 Hz | 10 |
| Camera fixes, accuracy | bearing +0.07 mrad mean, 0.24 mrad RMS; range +2.73 cm mean, 1.10% RMS; 567 sightings used, 13 cut by the image edge | `landmarks.py` on the shipped camera log | Hands-on 08 |
| Camera-fix EKF, honesty | NEES max 31.9 as first built; 9.69 with exact process noise; 5.22 with the edge rule; 3.74 with σ_β 0.7 mrad (band [1.38, 5.37]); RMS 0.56–0.60 cm | `visual_consistency.py`, seeds 1–10 | Hands-on 10 |
| Isaac recording, solver artifacts | IMU gyro −0.093 rad/s of pitch at rest; wheel joint velocities 0.085 and 0.095 rad/s above the differenced joint angles; with PGS instead, resting accelerometer standard deviation 0.7–5 m/s² | Jetbot, Isaac Sim 6.1.0-rc.26, 5 ms step | 03 |
| Isaac recording, planar EKF | NEES mean 2.02, max 3.44, 67% inside the band (wheel rates from joint angles) vs 3.13, 10.89, 48% (joint velocities); synthetic reference 2.20, 3.01, 76% | 20 noise seeds, `filters_on_log.py` | 03, 05 |
| Isaac recording in the GUI; planar EKF vs dead reckoning | `--gui` log byte-identical to the headless one, with and without the warehouse scenery; the 21 s drive took 32–39 s of wall time. Position RMSE: EKF 4.9 cm (2.5–8.0); wheels + gyro dead reckoning 1.0 cm (0.4–2.9); EKF with the start pose known (P0 = 10⁻⁶ on x, y, yaw) 1.0 cm; EKF with \( \sigma_a, \sigma_\alpha \) ÷ 10 6.6 cm | Jetbot, Isaac Sim 6.1.0-rc.26, RTX 4060, December 3, 2026; 10 noise seeds, 1 Hz fixes with 10 cm σ | 03, 05 |
| Attitude ESKF on a driving robot | uncompensated: tilt 14–20 mrad and yaw error 11–17 σ (synthetic), 4.9–5.2 mrad and 3.1–11.2 σ (Isaac); with `WheelAcceleration`: 1.2–1.3 mrad and 0.4–1.0 σ (synthetic), 0.8–1.0 mrad and 0.5–1.5 σ (Isaac) | `synthetic_drive` seeds 1–5; Isaac Jetbot, 5 noise seeds | 06 |
| Gyro-attitude check | clean log 1.6e-6 rad/s; injected 0.095 rad/s pitch rate flagged; noisy logs ≈ 0.011 rad/s (their bias), passed | `gyro_attitude_rate_error`, 1 s windows | 03 |
| NIS monitor power | ok > 80% (true \( Q \)), high > 80% (\( Q \times 0.01 \)), low ≈ 14% (\( Q \times 100 \)); no `high` after a 0.02 rad/s bias step on the planar filter | strict CV model; `synthetic_drive(seed=7)` | 12 |

Lecture text, synthetic generators, fixtures and lab code are original teaching material.
