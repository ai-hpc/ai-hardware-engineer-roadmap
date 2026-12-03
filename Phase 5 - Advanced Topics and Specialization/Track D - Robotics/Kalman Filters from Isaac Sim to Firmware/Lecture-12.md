# Lecture 12 — Capstone: an Estimator You Can Ship

Deliver one estimator with its evidence: the contract met, faults injected and handled, consistency shown, firmware parity and timing measured on the target, and a run-time monitor whose detection power you have actually tested.

**Prerequisites:** Lectures 01–11. **Effort:** 15–25 hours, most of it measurement. **Hardware:** CPU track for the full logic; ESP32 and/or Jetson track for the timing evidence; Isaac Sim for live ground truth (optional: synthetic logs follow the same schema). **Roles:** all of the course's roles; this is a portfolio artifact.

**Misconception this lecture corrects:** "the capstone is a demo run." A demo shows one success. A release shows that the requirements hold across seeds and faults, that the firmware computes what the reference computes, and that a monitor will notice when, in the field, they stop holding.

## 1. The scenario

The course robot (or your own) drives a 2–5 minute route in Isaac Sim, or from `synthetic_drive` with a longer profile. The planar estimator runs either on the ESP32 in HIL mode (Lecture 10) or on the Jetson as the ROS 2 node (Lecture 11); the attitude estimator runs on the ESP32 with a real IMU. Inject at least these faults at known times:

| Fault | How to inject | Required behavior |
|---|---|---|
| Wheel slip, 1 s | `synthetic_drive(slip=…)` or lower friction in Isaac | wheel updates gated during the slip; covariance grows honestly (Lecture 05) |
| Gyro bias step +0.02 rad/s | add to `gyro_z` after a chosen time | bias re-converges; the event is *detected* (Section 3) |
| Fixes delayed 0.3 s | `add_noise(..., fix_delay=0.3)` | replay matches on-time processing (Lecture 08) |
| 10 s without fixes | drop fix rows | heading and position covariance grow; no overconfidence |
| NaN sample and a 50 ms IMU dropout | edit rows | rejected and counted; no NaN reaches the state |
| Accelerometer shake | `synthetic_tilt(shake=…)` or tap the board | updates rejected by the magnitude and NIS gates (Lecture 06) |

## 2. Requirements from the contract

Take the numbers from your Lecture 01 contract. A reasonable default set for the course robot:

* **Accuracy:** position RMSE below 0.15 m with 1 Hz fixes; roll and pitch RMSE below 1 mrad on the tilt board.
* **Consistency:** on at least 10 seeds of the synthetic version of the route, the run-averaged NEES never exceeds the upper 99% band (Lecture 07). Report the fraction below the band as well: being conservative costs accuracy.
* **Parity:** the double build agrees with the reference to round-off, and the float32 build stays within the Lecture 09 tolerances on your route.
* **Timing:** on the target, zero overruns in 10 minutes at 200 Hz, and the p99 wake-up latency stated with its scheduling policy and load.
* **Robustness:** every injected fault is rejected or detected, and the counters prove it.

## 3. A monitor with detection power

A filter that handles a fault should also report it. [`labs/consistency.py`](labs/consistency.py) provides `NisMonitor`: the mean NIS over the last \( W \) updates against the band \( [\chi^2_{\alpha/2}(Wm), \chi^2_{1-\alpha/2}(Wm)]/W \), with status `ok`, `high` or `low`. **Tested here** on the strict model of Lecture 07: with the true \( Q \) more than 80% of windows read `ok`, and with \( Q \times 0.01 \) more than 80% read `high`. With \( Q \times 100 \) only about 14% of windows read `low`, because measurement noise dominates \( S \) and an inflated \( Q \) barely moves NIS. The monitor is reliable in the dangerous direction and weak in the other.

Now the part that makes this a capstone rather than a checklist. **Measured here:** on the course's planar filter, a gyro-NIS monitor (\( W = 200 \)) and a wheel-NIS monitor (\( W = 50 \)) read `low` during normal driving, and *neither* reached `high` after a 0.02 rad/s bias step on `synthetic_drive(seed=7)`. Reducing the yaw-rate process noise from 1.0 to 0.1 did not change that. The filter's generous process noise, chosen to stay safe on unmodelled motion (mean NEES 1.7 for 3 states), absorbs the evidence. The step is real and the filter partly tracks it (the bias estimate rose from 0.0095 to 0.0191 rad/s against a true 0.030 by the end of the run), but a χ²-band monitor on these innovations has almost no power to flag it.

Your capstone monitor must have demonstrated power. Two designs that work, which you choose between and test:

* **Calibrated thresholds.** Run 20 fault-free seeds, record the windowed-NIS distribution, and set thresholds from it (for example the 99.9th percentile) instead of from the theoretical band of an inflated model.
* **A raw-sensor residual.** Monitor \( r = g_z - \omega_{wheels} - \hat b_g \), whose statistics come from the sensor model card, not from \( Q \): with \( \sigma_r = \sqrt{\sigma_g^2 + \sigma_\omega^2} \), the mean of 50 samples has a standard deviation of \( \sigma_r/\sqrt{50} \). Compute how large a step that detects in 1 s at a given false-alarm rate, then verify it with the injected step.

Report detection delay and false alarms per hour for each fault. A monitor that never fires has not been tested yet.

## 4. The release record

Another engineer must be able to rerun every number. Ship:

* **Versions:** Isaac Sim, ESP-IDF, JetPack and Jetson Linux, ROS 2 distribution, compiler and flags, and this repository's commit.
* **Data:** clean recordings with manifests, the noise seeds, and the fault-injection script.
* **Evidence:** test output (47 CPU checks plus yours), the NEES/NIS report, the parity report from both builds, the ESP32 and Jetson timing tables, and the monitor's detection and false-alarm table.
* **Limits:** what the simulator could not test (Lecture 03's table), which numbers are analytical estimates, and which hardware was not available.

## 5. Grading rubric

| Criterion | Weak | Strong |
|---|---|---|
| Correctness | plots look right | Jacobian, parity, replay and consistency tests pass and are included |
| Faults | one slip shown | all six injected at known times, each with its counter or detection delay |
| Consistency | single run | ≥ 10 seeds, bands stated, overconfidence absent, conservatism quantified |
| Timing | "runs at 200 Hz" | overruns, p50/p99/max with policy, load, core and kernel on the target |
| Monitoring | NIS printed | detection power measured: delay and false alarms per fault |
| Reproducibility | screenshots | versions, seeds, scripts and raw logs; numbers regenerate |

## 6. Exercise

**Exercise / pseudocode:** build the release described above. Start from the CPU track: generate the route, inject the faults, run the Python reference and the C core through the host harness, and write the consistency and monitor reports. Then add the ESP32 HIL run and/or the Jetson ROS 2 run for the timing evidence. If a board is unavailable, mark its rows "not measured" rather than estimating them.

**Deliverable:** `release/` containing the record of Section 4 and `README.md` summarizing requirement by requirement whether it was met. **Acceptance:** every requirement in Section 2 is marked met, not met or not measured, with a link to its evidence.

## Failure clinic and self-check

**Failure clinic:** the fault times are chosen after looking at the results. The monitor threshold is tuned on the same seeds it is evaluated on. The timing table comes from the development PC. One "representative" seed stands in for consistency. The parity check uses the float build only, so a logic bug hides inside the float tolerance.

1. **Why can a correct, conservative filter hide a fault from a χ²-band monitor?** Inflated \( Q \) makes the predicted innovation covariance large, so real fault-induced innovations still look normal.
2. **Why monitor a raw residual such as gyro minus wheel yaw rate?** Its statistics come from the sensors, not from the tuning, so its detection power can be computed and does not change with \( Q \).
3. **What evidence shows the firmware is the reference?** The double build agreeing to round-off on the same inputs, plus identical accept/reject decisions.
4. **What do you write when the Jetson was not available?** "Not measured", with the CPU-fallback numbers clearly labeled as such.

[Previous: Jetson Orin Nano 8GB](Lecture-11.md) · [Course index](README.md)
