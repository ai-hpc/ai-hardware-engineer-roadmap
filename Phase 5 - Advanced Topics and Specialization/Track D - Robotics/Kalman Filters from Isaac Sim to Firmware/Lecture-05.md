# Lecture 05 — An EKF for a Differential-Drive Robot

Build a planar extended Kalman filter that fuses a gyro, wheel odometry and occasional position fixes, estimates its own gyro bias, and rejects a slipping wheel instead of believing it.

**Prerequisites:** [Lecture 04](Lecture-04.md); the beginner series' [EKF note](../../../Phase%203%20-%20Artificial%20Intelligence/Track%20A%20-%20Hardware%20and%20Edge%20AI/4.%20Sensor%20Fusion/kalman-filter/14-extended-kalman-filter.md). **Effort:** reading 2 hours, exercise 2–3 hours. **Hardware:** CPU. **Roles:** state-estimation engineer, robotics software engineer.

**Misconception this lecture corrects:** "the gyro is the motion input and the wheels are a measurement, as in every odometry tutorial." That structure uses the gyro sample in the process model and compares it with the wheel yaw rate in the update, so the same gyro noise enters both: process and measurement noise become correlated, which the standard EKF assumes they are not. Treating both sensors as measurements of the state avoids the correlation and makes the gyro bias observable from their difference.

## 1. State, process and Jacobian

The state is \( x = [p_x, p_y, \theta, v, \omega, b_g] \): position and heading in a z-up world, forward speed, yaw rate and gyro z bias ([`labs/ekf_planar.py`](labs/ekf_planar.py)). Over a step \( \Delta t \), Euler integration gives

$$
p_x^+ = p_x + v\cos\theta\,\Delta t,\quad p_y^+ = p_y + v\sin\theta\,\Delta t,\quad \theta^+ = \operatorname{wrap}(\theta + \omega\Delta t)
$$

and \( v, \omega, b_g \) are random walks. The Jacobian, evaluated at the state *before* the step, is \( F = I + \Delta t\,A \) with

$$
A_{0,2} = -v\sin\theta,\quad A_{0,3} = \cos\theta,\quad A_{1,2} = v\cos\theta,\quad A_{1,3} = \sin\theta,\quad A_{2,4} = 1
$$

and all other entries zero. `test_jacobian_matches_finite_differences` checks every entry against central differences to six decimal places. Write that test first for any EKF you build: a sign error in one Jacobian entry produces a filter that "mostly works".

Process noise uses the first-order discretization \( Q = \operatorname{diag}(0, 0, 0, \sigma_a^2\Delta t, \sigma_\alpha^2\Delta t, \sigma_{bw}^2\Delta t) \). Uncertainty reaches position and heading only through \( F \), one step later. For small steps relative to the dynamics that is adequate. The exact discretization (Van Loan's method) is an exercise; `PlanarParams(exact_q=True)` is a worked solution, and the hands-on course's [Lesson 10](../Kalman%20Filter%20Inside%20Isaac%20Sim/Lesson-10.md) shows the case where it matters: fixes precise enough to see the first-order version's half-step heading lag.

## 2. Measurements are all linear

| Sensor | Rate | \( z \) | \( H \) (nonzero entries) | \( R \) |
|---|---|---|---|---|
| Gyro z | 200 Hz | \( \omega + b_g \) | \( H_{0,4} = H_{0,5} = 1 \) | \( (N/\sqrt{\Delta t})^2 \) |
| Wheel odometry | 50 Hz | \( [v, \omega] \) from \( r(\omega_r \pm \omega_l) \) | \( H_{0,3} = H_{1,4} = 1 \) | \( \operatorname{diag}(\sigma_v^2, \sigma_\omega^2) \) (Lecture 02) |
| Position fix | 1 Hz | \( [p_x, p_y] \) | \( H_{0,0} = H_{1,1} = 1 \) | \( \sigma_{fix}^2 I \) |

All the nonlinearity is in the process model, so the update is the linear, gated, Joseph-form update of Lecture 04. Two observability facts follow directly from the table:

* **Bias.** Gyro minus wheel yaw rate is \( b_g \) plus noise. Whenever the wheels are trusted, the bias is observable, including at standstill.
* **Heading.** No sensor measures \( \theta \). It is observable only through position fixes while the robot moves: a heading error \( \delta\theta \) shows up as a cross-track position error that grows at \( v\,\delta\theta \). At standstill the heading variance grows and that is correct.

## 3. Multi-rate fusion as an event stream

`events_from_log` turns a log into time-ordered events: a `predict` to each IMU sample time, a `gyro` update every sample, a `wheels` update every fourth sample (50 Hz) and a `fix` update when one arrives. The ESP32 firmware (Lecture 10) and the ROS 2 node (Lecture 11) consume the same events in the same order, which is what makes their outputs comparable.

## 4. A slipping wheel

**Tested here** (from the `labs` directory):

```python
from ekf_planar import PlanarEKF, PlanarParams, apply, events_from_log
from sim_log import synthetic_drive
log = synthetic_drive(seed=7, slip=(9.0, 10.0, 0.4))     # right wheel reads 40% fast from 9 s to 10 s
robot = log.manifest["robot"]
ekf, gated = PlanarEKF(PlanarParams()), []
for event in events_from_log(log.rows, robot["wheel_radius"], robot["track_width"]):
    result = apply(ekf, event)
    if result is not None and not result.accepted:
        gated.append(round(event.t, 3))
print(len(gated), gated[0], gated[-1])       # 50 9.005 9.985
print(round(ekf.x[5], 5), round(log.truth_bias[-1][2], 5))   # 0.00948 0.0101
```

All 50 wheel updates in the slip window fail the 99.9% gate, and no update outside it does. The gyro, which agrees with the true yaw rate, keeps carrying \( \omega \). Two measured consequences are worth seeing:

* **Gating protects, and it also blinds.** With the wheels rejected, nothing measures speed. During this second the true robot slows from 0.5 m/s to a stop while turning, the filter keeps its last speed, and the position error reaches 0.47 m at \( t = 10.0 \) s. The filter's own \( 2\sigma \) bound at that moment is 0.60 m: the covariance grew honestly. Fixes and the returning wheels bring the error back to 0.026 m by the end of the run.
* **The bias survives the slip.** It was learned before the slip from the gyro−wheel difference and is not corrupted during it, because the corrupted wheel data never entered the filter.

Better slip handling uses information this filter does not have: the accelerometer's forward axis (to propagate \( v \) during a wheel outage), per-wheel gating, or a slip detector that compares the wheel yaw rate with the gyro before fusing. Each is an exercise below.

## 5. Consistency, in brief

Two measured results, explained fully in Lecture 07:

* **Model-matched:** truth simulated with the filter's own discrete model (`simulate_model`): over 20 runs of 250 steps, the run-averaged NEES on all six states had mean 5.98 (6 is ideal), and 100% of steps fell inside the 99% band.
* **Realistic motion:** on `synthetic_drive` (smooth first-order speed changes the filter does not model), over 10 seeds the NEES on \( [p_x, p_y, \theta] \) averaged 1.7 (3 is ideal) and never exceeded the upper band. The filter is conservative here, because the speed random walk is generous.

## 6. Exercise

**Exercise / pseudocode** (CPU):

1. **Worked example.** Run the slip block. Then run `synthetic_drive(seed=7)` without slip and compare the final bias and position errors.
2. **Guided variation.** Make the gyro a process input instead (replace \( \omega \) in the state with \( \omega_m - b_g \), and fuse the wheel yaw rate as a measurement of \( \omega_m - b_g \)). Run 20 seeds and compare NEES with the course design. Explain the difference with the correlated-noise argument.
3. **Independent transfer.** Add the forward accelerometer as a measurement of \( \dot v \) (augment the state with acceleration, or use it as a speed input with its own noise) and rerun the slip case. Report the peak position error during the slip.

**Deliverable:** `planar_ekf_report.md` with the Jacobian test output, the slip-case numbers before and after your improvement, and the NEES comparison of the two structures. **Acceptance:** every number states the seed and parameters; the improvement reduces the slip-time error without making the filter overconfident.

## Failure clinic and self-check

**Failure clinic:** a Jacobian evaluated after the state update (at the new heading) gives a small, persistent inconsistency on turns. A heading innovation computed without wrapping jumps by \( 2\pi \) when the robot crosses ±180°. A fixed wheel-noise \( R \) with no gate fuses a slipping wheel and drags the heading 20° off. Wheel radius 5% wrong looks like a bias that never converges.

1. **Why is the bias observable at standstill?** The wheels report \( \omega = 0 \), so the gyro reading is the bias plus noise.
2. **Why is heading unobservable at standstill even with position fixes?** A heading error changes the position only through motion: \( \partial p/\partial\theta \) is proportional to \( v \).
3. **During the slip, did the filter lie?** No. Its \( 2\sigma \) bound (0.60 m) contained the 0.47 m error: it lost information and said so.
4. **Why evaluate \( F \) at the prior state?** The Euler step uses the prior heading and speed, so its derivative must be taken there.

[Previous: the linear Kalman filter done right](Lecture-04.md) · [Course index](README.md) · [Next: attitude in 3D](Lecture-06.md)
