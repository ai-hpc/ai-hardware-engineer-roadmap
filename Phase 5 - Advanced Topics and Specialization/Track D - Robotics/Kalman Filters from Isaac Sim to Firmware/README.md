# Kalman Filters from Isaac Sim to Firmware — Special Course

<div class="course-identity robotics" markdown="1">
<div class="course-identity__icon">KF</div>
<div markdown="1">
<p class="course-identity__eyebrow">Phase 5 · Robotics · Special Course</p>
<p class="course-identity__title">Design a robot state estimator against simulator ground truth, prove it is consistent, and ship the same filter code as ESP32 firmware and as a real-time process on a Jetson Orin Nano 8GB.</p>
<p class="course-identity__meta">12 lectures · 47 tested CPU checks, including C parity tests · ESP32-S3 and Jetson Orin Nano 8GB tracks · Isaac Sim ground truth</p>
</div>
</div>

**Sources checked: December 2, 2026.** Versions, APIs and hardware figures are pinned to that date in [Sources](Sources.md). Isaac Sim, ESP-IDF and JetPack move several times a year: re-check a pin before you build on it.

A Kalman filter is twenty lines of algebra. A robot estimator that you can trust is much more than that. It needs sensor models with defensible numbers, a clock everyone agrees on, frames and signs that are checked rather than assumed, a covariance that tells the truth about the error, and an implementation that keeps doing all of this at 200 Hz in single precision on a microcontroller. This course builds that estimator end to end. It uses three tools, each for the job it is best at:

* **Isaac Sim** produces ground truth. A simulated robot gives you the true pose, velocity and attitude at every physics step, so you can measure estimation error, not just watch it look smooth.
* **Python reference filters** pin down the mathematics. Every filter has a float64 reference with tests: Jacobians against finite differences, consistency against chi-square bounds, and negative cases.
* **One portable C core** runs on the hardware. The same float32 source compiles into ESP32 firmware (ESP-IDF, FreeRTOS), into a Linux real-time loop and a ROS 2 node on Jetson Orin Nano 8GB, and into the host tests that hold it to the Python reference.

**Layer mapping:** workload definition (the estimator contract and error budget) → runtime (fixed-rate loops, the simulator clock, ROS 2) → firmware and embedded Linux → hardware (FPU, memory, buses and sensors).

**Role targets:** Robotics State-Estimation Engineer · Embedded Firmware Engineer (sensor fusion) · Robotics Software Engineer (ROS 2) · Simulation and Test Engineer.

**Prerequisites:**

* The beginner [Kalman filter series](../../../Phase%203%20-%20Artificial%20Intelligence/Track%20A%20-%20Hardware%20and%20Edge%20AI/4.%20Sensor%20Fusion/kalman-filter/README.md), lessons 1–13: predict/update, matrix form, process and measurement noise. This course assumes them and does not repeat them.
* [Robotics Foundations](../Robotics%20Foundations/README.md): frames, rigid transforms and the ROS interface.
* For Lecture 03 and the simulator half of Lecture 11: [Isaac Sim and Isaac Lab](../Isaac%20Sim%20and%20Isaac%20Lab/README.md), Lectures 01, 07 (physics sensors) and 08 (ROS 2 bridge and clocks).
* For Lecture 10: the [Espressif track](../../../Phase%202%20-%20Embedded%20Systems/2.%20Embedded%20Software/Espressif/Guide.md) (ESP-IDF builds, FreeRTOS tasks).
* For Lecture 11: [Orin Nano real-time Linux](../../../Phase%204%20-%20Track%20B%20-%20Nvidia%20Jetson/1.%20Nvidia%20Jetson%20Platform/Orin-Nano-RT-Linux-Deep-Dive/Guide.md) and [GPIO, SPI, I²C and CAN on the Orin Nano](../../../Phase%204%20-%20Track%20B%20-%20Nvidia%20Jetson/1.%20Nvidia%20Jetson%20Platform/Orin-Nano-GPIO-SPI-I2C-CAN/Guide.md).

**Entry diagnostic:** write the predict and update equations of a linear Kalman filter from memory; say what an accelerometer reads when it lies still on a table and when it is in free fall; convert a gyro noise density of 0.01 °/s/√Hz to a per-sample standard deviation at 200 Hz; and say why `sleep(5 ms)` in a loop does not give a 200 Hz loop. If two of these are uncertain, work through the prerequisites first. Answers: Lectures 04, 02 and 10.

---

## Hardware tracks

| Track | Hardware | What you can do | Status in this repository |
|---|---|---|---|
| **CPU** | Any laptop | Every Python lab, the C core built in float32 and float64, parity, protocol and Linux timing-loop tests | Tested here: 47 checks, also run in CI |
| **ESP32** | ESP32-S3 DevKit, an MPU-6050 (or similar) breakout, a 3.3 V USB-UART adapter | Lecture 10: attitude firmware with a real IMU; hardware-in-the-loop with replayed logs | Firmware source provided, **not built here** (no ESP-IDF on the review machine) |
| **Jetson** | Jetson Orin Nano 8GB developer kit, JetPack 7.2.x, ROS 2 Jazzy | Lecture 11: real-time loop measurements, ROS 2 node, comparison with `robot_localization` | Linux loop tested on a PC; ROS 2 package **not built here** |
| **Simulator** | A workstation that meets [Isaac Sim's requirements](../Isaac%20Sim%20and%20Isaac%20Lab/Compatibility.md) | Lecture 03: recording ground truth; Lecture 11: live ROS 2 bridge | Recorder **executed** on Isaac Sim 6.1 (Windows 11, RTX 4060 8 GB, December 2026); not run in CI |

Every GPU or board exercise has a CPU fallback: the synthetic generator writes logs in exactly the schema the Isaac recorder writes, so a missing simulator or board changes where the data comes from, not what you can test. The Isaac recording this course was measured on ships in `labs/data/` (MD5 `e9b49ae0416036c0ecd5cbbcffc73a50`), with the camera log and marker detections of the same drive that the hands-on course's Part B uses (the frames themselves are not shipped).

**New to Kalman filters, or want to see one work first?** The hands-on companion [Kalman Filter Inside Isaac Sim](../Kalman%20Filter%20Inside%20Isaac%20Sim/README.md) takes one run in the Isaac Sim window apart in 10 lessons: what each line, dot and ring is, and why the filter does what it does. Its Part B adds the Jetbot's own camera as a sensor.

---

## Lecture map

<div class="lecture-map" markdown>

| # | Lecture | Inspectable artifact |
|---|---|---|
| | **Part A — Model and simulate** | |
| 01 | [The Estimation Contract](Lecture-01.md) | Estimator contract: states, frames, clocks, rates, error budget and exit tests |
| 02 | [Sensor Models You Can Defend](Lecture-02.md) | Sensor model card with Allan deviation and per-sample noise (`labs/sensor_models.py`) |
| 03 | [Isaac Sim as the Ground-Truth Generator](Lecture-03.md) | Validated log + manifest; convention checks that catch sign and axis errors (`labs/sim_log.py`) |
| | **Part B — Filters that tell the truth** | |
| 04 | [The Linear Kalman Filter Done Right](Lecture-04.md) | Tilt filter vs complementary filter, Joseph form, gating (`labs/kf_linear.py`) |
| 05 | [An EKF for a Differential-Drive Robot](Lecture-05.md) | Planar EKF with verified Jacobian, bias estimate and slip rejection (`labs/ekf_planar.py`) |
| 06 | [Attitude in 3D: the Error-State Kalman Filter](Lecture-06.md) | Quaternion ESKF with gravity updates and an observability report (`labs/eskf_attitude.py`) |
| 07 | [Is the Filter Telling the Truth?](Lecture-07.md) | NEES/NIS consistency report with chi-square bands (`labs/consistency.py`) |
| 08 | [Time: Delayed, Out-of-Order and Lost Measurements](Lecture-08.md) | Replay buffer that processes late fixes exactly (`ReplayEKF`) |
| | **Part C — Firmware** | |
| 09 | [From Python to Portable C](Lecture-09.md) | float32 core with double-precision exactness and float32 tolerance tests (`labs/firmware/kf_core/`) |
| 10 | [ESP32 Firmware](Lecture-10.md) | ESP-IDF firmware: 200 Hz task, I²C IMU, cycle counts, HIL over UART (`labs/firmware/esp32_kf/`) |
| 11 | [Jetson Orin Nano 8GB](Lecture-11.md) | Real-time loop latency report, ROS 2 node, `robot_localization` comparison (`labs/firmware/host/`, `jetson_ros2/`) |
| 12 | [Capstone: an Estimator You Can Ship](Lecture-12.md) | Closed-loop run with fault injection, consistency evidence and a release record |

</div>

Labs and tests: [Laboratory guide](Lab-Guide.md). Every pinned version and paper: [Sources](Sources.md).

---

## Why this is a hardware-first course

* **The filter is a fixed-rate real-time workload.** At 200 Hz the whole predict/update budget is 5 ms. On an ESP32-S3 a 6-state step is a few thousand floating-point operations. The danger is not average speed. It is a missed period, jitter from an interrupt you did not plan for, or a stalled I²C transaction. Lectures 10 and 11 measure cycles, jitter and overruns instead of assuming them.
* **Single precision is a design decision, not a default.** The ESP32-S3 FPU does single precision in hardware; double precision is emulated in software. Lecture 09 shows, with measured parity tests, that float32 is fine for the observable states and that round-off accumulates in an unobservable direction (yaw) that gravity never corrects.
* **Where the clock lives decides the error.** A 10 ms timestamp error at 1 rad/s is a 0.6° heading error, every time. The course treats time stamps, clock domains and late measurements as part of the estimator (Lecture 08).
* **The simulator is a measurement instrument.** Isaac Sim gives exact ground truth, which makes consistency tests possible. It also has its own clock, frames and sensor conventions, which Lecture 03 checks with code before any filter sees the data.

---

## What you ship

* **An estimator contract**: states, frames, units, rates, clock domains, the error budget and the tests that decide "done".
* **A sensor model card**: noise densities and bias walks with their source (datasheet or Allan deviation), converted to the per-sample values the filter uses.
* **A validated log**: an Isaac Sim (or synthetic) recording with a manifest that passes the convention checks.
* **A consistency report**: NEES and NIS against chi-square bands for the model-matched case and for realistic motion.
* **Firmware**: the C core with its parity evidence, an ESP32 build with timing measurements, and a Jetson loop or ROS 2 node with a latency histogram.
* **A capstone release record** that another engineer can rerun.

---

## Exit criteria

You are done when you can:

* explain why a filter's covariance can be wrong while its estimate looks good, and show it with NEES
* convert a datasheet noise density into per-sample filter noise and check it against an Allan deviation
* find a flipped gravity sign, a swapped gyro axis or a wrong wheel radius from the log alone, before filtering
* derive and test the Jacobians of a planar EKF and the measurement model of an attitude ESKF
* process a measurement that arrives 300 ms late with exactly the same result as if it had been on time
* put one filter source into ESP32 firmware and a Linux real-time process, and prove with tests that float32 is good enough for your states
* report loop latency and jitter on the target hardware with the scheduling policy that produced them

---

## References for the whole course

* [Sources](Sources.md): every pinned version, document and paper, with the date checked.
* Joan Solà, [Quaternion kinematics for the error-state Kalman filter](https://arxiv.org/abs/1711.02508): the reference for Lecture 06.
* Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to Tracking and Navigation* (Wiley, 2001): consistency testing (NEES/NIS) in Lecture 07.
* [Curriculum Authoring Guide](../../../Curriculum-Authoring-Guide.md): how commands are labelled (tested here, upstream documented, exercise).

**Companion course:** [Looped Transformers](../../Track%20G%20-%20ML%20Systems%20Engineering/Looped%20Transformers/README.md), Lecture 11, trains a transformer to filter unknown linear systems in context and scores it against the exact Kalman filter from this course.

---

## Next

* Start: [Lecture 01 — The Estimation Contract](Lecture-01.md)
* Back: [Track D — Robotics Guide](../Guide.md)
