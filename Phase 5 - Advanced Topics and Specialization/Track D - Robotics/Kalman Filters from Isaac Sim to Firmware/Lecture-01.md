# Lecture 01 — The Estimation Contract

Write down, before any code, what the estimator must deliver, in which frames and clocks, at what rate, with what error, and which tests decide whether it does.

**Prerequisites:** the beginner [Kalman filter series](../../../Phase%203%20-%20Artificial%20Intelligence/Track%20A%20-%20Hardware%20and%20Edge%20AI/4.%20Sensor%20Fusion/kalman-filter/README.md), lessons 1–13. **Effort:** reading 1 hour, exercise 1.5 hours. **Hardware:** CPU. **Roles:** state-estimation engineer, embedded firmware engineer.

**Misconception this lecture corrects:** "the filter works when the plotted estimate looks smooth." Smoothness says nothing about error, and nothing about whether the covariance matches the error. Downstream code (a controller, a planner, a safety monitor) consumes the covariance as a promise. A filter that is smooth, wrong and confident is worse than no filter.

## 1. What a robot estimator is responsible for

A textbook filter maps measurements to a state. A robot estimator is a component with a contract. Every consumer depends on six things:

| Item | Question it answers | Example for this course's robot |
|---|---|---|
| State and frame | What is estimated, and expressed where? | \( [p_x, p_y, \theta, v, \omega, b_g] \), position and heading in a z-up world frame, speed and yaw rate in the body frame |
| Units and conventions | Radians or degrees, which quaternion order, which sign for gravity? | SI units; quaternions (w, x, y, z), body→world; accelerometer reports specific force |
| Clock | Whose time is on the stamp? | Simulator time in Isaac; sensor sample time on the robot, never "time the packet arrived" |
| Rate and latency | How often, and how old is an estimate when it is published? | 200 Hz prediction; estimate age under 2 ms after the IMU sample |
| Uncertainty | What does the covariance promise? | Error inside the 99% chi-square band on held-out runs |
| Failure behavior | What happens with bad, late or missing data? | Reject and count; never silently fuse a NaN, a stale sample or a slipping wheel |

Write these down for your own robot. The rest of the course turns each row into code and a test.

## 2. The robot used throughout

A small differential-drive robot with two driven wheels (radius \( r = 0.033 \) m, track \( b = 0.16 \) m), a 6-axis IMU (3-axis gyro and accelerometer) sampled at 200 Hz, wheel encoders, and an occasional absolute position fix at 1 Hz (in simulation a noisy copy of ground truth; on a real robot, GNSS, a motion-capture system or a fiducial marker). The same robot appears in Isaac Sim (Lecture 03), in the synthetic generator [`labs/sim_log.py`](labs/sim_log.py), in the ESP32 hardware-in-the-loop firmware (Lecture 10) and in the ROS 2 node (Lecture 11).

Two filters cover the important cases:

* a **planar EKF** for position, heading, speed, yaw rate and gyro bias, fusing gyro, wheel odometry and fixes (Lecture 05);
* an **attitude error-state filter** for roll, pitch, yaw and three gyro biases, fusing gyro and accelerometer (Lecture 06).

## 3. An error budget before a filter

Budget the error from each source, then design the filter to meet the total. Three worked numbers, all from the sensors and rates above:

* **Gyro integration.** With a gyro white-noise density \( N = 1.7\times10^{-4} \) rad/s/√Hz (about 0.01 °/s/√Hz), integrating for \( T \) seconds gives a heading standard deviation \( N\sqrt{T} \). After 60 s that is \( 1.7\times10^{-4}\times\sqrt{60} = 1.3\times10^{-3} \) rad. Noise is not the problem. An *uncorrected* bias of 0.01 rad/s gives 0.6 rad (34°) in the same minute, so the bias has to be a state.
* **Timestamps.** A heading computed with a 10 ms stale yaw rate during a 1 rad/s turn is off by 0.01 rad. At 2 m range, that is a 2 cm lateral error. A clock mistake is a systematic error that no amount of tuning removes.
* **Heading to position.** A heading error \( \delta\theta \) at speed \( v \) grows lateral error at \( v\,\delta\theta \): 0.5 m/s × 0.05 rad = 2.5 cm per second. Between 1 Hz fixes, that is the error the filter must survive.

**Exercise in arithmetic:** with 1 Hz fixes of 0.10 m standard deviation, what heading accuracy do you need so that dead reckoning between fixes adds less error than one fix has? (Answer: \( v\,\delta\theta \times 1\,\text{s} < 0.10 \) m, so \( \delta\theta < 0.2 \) rad at 0.5 m/s. That loose number tells you heading is not the bottleneck at this speed, but the bias would make it so within seconds.)

## 4. Definition of done

A filter is done when it passes tests, not when it looks right. The course uses five kinds of test, and every lab has them:

| Test | What it proves | Where |
|---|---|---|
| Known answer | The math is implemented as derived | Chi-square quantiles, Joseph vs simple form, checksums |
| Derivative check | Jacobians match finite differences | Lectures 05 and 06 |
| Consistency | Errors match the covariance (NEES/NIS in chi-square bands) | Lecture 07 |
| Negative case | Bad input is caught: flipped gravity, swapped axis, NaN, slip, stale fix | Lectures 03, 04, 05, 08 |
| Parity | The firmware computes what the reference computes | Lecture 09 |

## 5. Run the tests

**Tested here** (Python 3.12, from the repository root):

```bash
KF_COURSE='Phase 5 - Advanced Topics and Specialization/Track D - Robotics/Kalman Filters from Isaac Sim to Firmware'
python3 -m unittest discover -s "$KF_COURSE/labs" -p 'test_*.py'
```

On the review machine the 41 checks pass in about 30 CPU-seconds. Several of them compile C with `cc` and skip on a machine without a compiler. Read the test names: they are the contract of Section 4 written as code.

## 6. Exercise

**Exercise / pseudocode** (CPU):

1. **Worked example.** Copy the table of Section 1 into `estimator_contract.md` and fill it for the course robot. State the clock for every sensor and the frame of every state.
2. **Guided variation.** Change one requirement: fixes arrive at 0.2 Hz instead of 1 Hz. Redo the Section 3 budget. Which state now needs the tightest model?
3. **Independent transfer.** Write the contract for a robot you care about (a drone, a legged robot, a line follower). Name the consumer of every output and what it does with the covariance.

**Deliverable:** `estimator_contract.md` with the six rows, an error budget with three sources, and the five test types mapped to your sensors. **Acceptance:** every state has a frame and unit, every sensor has a clock, and every requirement can be checked by a test you can name.

## Failure clinic and self-check

**Failure clinic:** a filter tuned until the plot is smooth is overconfident, and the planner that trusts its covariance clips a doorway. A log stamped with packet-arrival time makes the filter's error grow with network load. A gravity vector with the wrong sign makes the attitude filter converge, upside down.

1. **Why is the bias a state rather than a calibration constant?** It drifts with temperature and time. 0.01 rad/s of residual bias gives 34° of heading error per minute, far larger than the noise budget.
2. **The covariance says ±5 cm and the error is 20 cm on most runs. Which is broken: the estimate or the filter?** The filter's model. The estimate may be as good as the sensors allow, but the covariance is a false promise; Lecture 07 measures it.
3. **Why stamp a measurement with sample time, not receive time?** Transport delay varies. Receive-time stamps turn latency jitter into measurement error with no noise model.
4. **What makes a test "negative"?** It feeds the failure on purpose (NaN, slip, sign flip) and passes only if the component catches it.

[Course index](README.md) · [Next: sensor models you can defend](Lecture-02.md)
