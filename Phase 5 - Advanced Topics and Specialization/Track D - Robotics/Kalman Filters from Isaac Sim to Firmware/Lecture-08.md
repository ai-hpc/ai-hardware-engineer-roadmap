# Lecture 08 — Time: Delayed, Out-of-Order and Lost Measurements

Stamp every measurement with the time it describes, process a measurement that arrives late as if it had arrived on time, and size the history this costs on a microcontroller.

**Prerequisites:** [Lecture 05](Lecture-05.md), [Lecture 07](Lecture-07.md). **Effort:** reading 1.5 hours, exercise 2.5 hours. **Hardware:** CPU. **Roles:** state-estimation engineer, robotics software engineer, firmware engineer.

**Misconception this lecture corrects:** "a late measurement is still information, so fuse it when it arrives." Fused at the wrong time, a late position fix pulls the estimate toward where the robot *was*. In the measurement below, applying fixes on arrival doubled the position error and was worse than ignoring them.

## 1. Three clocks

| Clock | Where it lives | Use it for |
|---|---|---|
| Sample time | the sensor (its data-ready instant) or the simulator step | the time stamp of the measurement: what the data describes |
| Processor time | the MCU's `esp_timer` (µs since boot) or Linux `CLOCK_MONOTONIC` | scheduling, latency measurement, ordering |
| Receive time | when a packet reached the filter | nothing in the filter; only for measuring transport latency |

Every log in this course carries sample time (`t`, and `fix_t` for when a fix was *taken*). The ESP32 hardware-in-the-loop firmware uses the times inside the frames it receives, not its own clock, so a replayed Isaac Sim log runs on simulator time (Lecture 10). On a real robot the sensor's internal filter adds its own delay. For the MPU-6050 setting used in Lecture 10, the vendor's register map lists about 5 ms. Subtract a known, fixed delay from the stamp; measure it if the datasheet is silent.

## 2. Four ways to handle a late measurement

A position fix taken at \( t_m \) arrives at \( t_m + d \), after the filter has already processed everything up to the present. The options:

1. **Drop it.** Safe, and wasteful.
2. **Apply on arrival,** as if taken now. Wrong by the motion during \( d \): at 0.5 m/s and \( d = 0.3 \) s that is up to 15 cm, presented to the filter as a measurement with 10 cm noise.
3. **Replay.** Keep a history of events and the filter state before each one. Restore the state at \( t_m \), apply the fix there, and re-process every later event. Exact, and costs memory and a burst of computation.
4. **Augment the state** with the past state at the fix's sampling time (stochastic cloning). Exact for a known delay with a fixed state size, but more involved.

**Measured here** (planar EKF, `synthetic_drive` seeds 3–5, fixes at 2 Hz delivered 0.3 s late, and a 2% wheel-radius calibration error so that dead reckoning drifts as it does on a real robot):

| Handling | Position RMSE | Worst error |
|---|---|---|
| Fixes on time (reference, no delay) | 0.056 m | 0.123 m |
| **Replay** at the fix's true time | **0.058 m** | 0.133 m |
| Apply on arrival | 0.108 m | 0.223 m |
| Drop all fixes | 0.065 m | 0.119 m |

Replay matches on-time processing. Applying on arrival is the worst option on both measures. Dropping looks acceptable only because this run is 21 s long and the 2% calibration error drifts slowly; over minutes, dead reckoning drifts without bound and the fixes become essential. (Without the calibration error, dead reckoning on this synthetic robot is almost perfect over 21 s, and even good fixes add noise: a reminder that synthetic odometry is optimistic.)

## 3. Exact replay

`ReplayEKF` in [`labs/ekf_planar.py`](labs/ekf_planar.py) stores, for each processed event, the event and the filter state *before* it. A measurement stamped earlier than the newest event is inserted after the last event with an equal or earlier time (`bisect_right`), the state is restored there, and the remaining events are re-run. Because the operations happen in the same order as on-time processing, the result is the **same floating-point numbers**, not just close ones. `test_delayed_fix_replay_equals_on_time_processing` asserts equality of every state and covariance entry, and that a measurement older than the horizon is rejected with reason `too_old` rather than silently fused.

**Tested here:**

```python
from ekf_planar import PlanarEKF, PlanarParams, ReplayEKF, events_from_log
from sim_log import synthetic_drive
log = synthetic_drive(seed=3, fix_rate=2.0, fix_delay=0.3)
robot = log.manifest["robot"]
arrival = events_from_log(log.rows, robot["wheel_radius"], robot["track_width"])
on_time, late = ReplayEKF(PlanarEKF(PlanarParams())), ReplayEKF(PlanarEKF(PlanarParams()))
for e in sorted(arrival, key=lambda e: e.t):
    on_time.process(e)
for e in arrival:
    late.process(e)
print(late.replays, on_time.ekf.x == late.ekf.x)     # 41 True
```

## 4. What replay costs on a microcontroller

Count it before porting it. A snapshot of the planar filter is 6 + 36 floats, or 168 bytes in float32. At 200 Hz the event stream holds about 450 events per second (IMU predicts and updates, wheels, fixes). A 1 s history of full snapshots is therefore about 76 KB, a large share of an ESP32-S3's 512 KB of internal SRAM. Each late fix re-processes \( d \times 450 \) events, about 135 for a 0.3 s delay. In Python on the review machine the replayed run took 2.4 s of CPU against 1.3 s without replay. Measure the firmware equivalent in cycles (Lecture 10) before choosing.

Cheaper designs keep the accuracy:

* **Snapshot only before measurement events that can be late,** and store raw inputs for the rest. Memory falls by an order of magnitude; replay still re-runs the predicts.
* **Bound the horizon** to the worst delay you can justify (`horizon`), and reject older data explicitly.
* **Clone the state** at the fix's sampling time when the delay is known in advance (option 4).

## 5. Out-of-order data in ROS 2

Different topics arrive in different orders. The course's ROS 2 node (Lecture 11) drops messages older than its last processed stamp and counts them; a nonzero counter means you need a time-ordered input buffer or replay. `robot_localization`, the comparison baseline, handles lagged data with its `smooth_lagged_data` and `history_length` parameters, which revert to an earlier state and re-process, the same idea as `ReplayEKF`.

## 6. Clock synchronization between a microcontroller and a host

The ESP32's `esp_timer` and the Jetson's `CLOCK_MONOTONIC` start at different times and drift relative to each other by parts per million. To fuse ESP32-stamped IMU data on the Jetson, estimate offset and drift: send the host time, have the MCU echo it with its own time, and fit the mapping on the minimum-delay round trips (the NTP idea). Re-estimate periodically. A 50 ppm drift is 3 ms per minute, which Lecture 01 showed is not negligible during a turn.

## 7. Exercise

**Exercise / pseudocode** (CPU):

1. **Worked example.** Reproduce the Section 2 table (the comparison loop is short: `events_from_log(..., use_fix_time=False)` gives the apply-on-arrival variant).
2. **Guided variation.** Sweep the delay from 0 to 0.8 s and the wheel-radius error from 0 to 5%. Plot RMSE for replay, apply-on-arrival and drop. Where does dropping start to beat applying on arrival, and why?
3. **Independent transfer.** Implement snapshot-on-fix-only replay (store snapshots only before fix events, re-run from raw events). Show with a test that it gives the same state as `ReplayEKF`, and report the memory per second of history.

**Deliverable:** `timing_report.md` with the delay/calibration sweep, the memory and computation budget of your replay design for the ESP32, and the equality test. **Acceptance:** the replay test asserts equality, not closeness, and the budget uses your measured event rate.

## Failure clinic and self-check

**Failure clinic:** a log stamped with receive time makes estimation error grow with Wi-Fi load. A replay buffer trimmed by count instead of time silently drops the state a late fix needs. A fix whose stamp is in the future (a clock offset) is "processed on time" by every buffer. The history allocation happens inside the 200 Hz loop and fragments the heap.

1. **Why is applying a 0.3 s late fix on arrival worse than dropping it here?** It is a biased measurement presented as an unbiased one: the filter moves the estimate toward a position the robot left 15 cm ago.
2. **Why does replay give bit-identical results?** It performs exactly the on-time sequence of floating-point operations.
3. **What limits the replay horizon on an ESP32?** Snapshot memory (about 168 bytes per event here) and the re-processing burst inside one control period.
4. **Which clock should stamp an IMU sample read over I²C?** The sensor's data-ready instant, or the read time minus the known filter delay; never the time a host received the packet.

[Previous: is the filter telling the truth?](Lecture-07.md) · [Course index](README.md) · [Next: from Python to portable C](Lecture-09.md)
