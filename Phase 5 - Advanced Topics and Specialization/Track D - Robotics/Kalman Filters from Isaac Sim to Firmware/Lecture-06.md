# Lecture 06 — Attitude in 3D: the Error-State Kalman Filter

Estimate a full 3-D attitude and three gyro biases from a 6-axis IMU with an error-state (multiplicative) Kalman filter, derive and test its accelerometer model, and see which parts of the attitude gravity can and cannot observe.

**Prerequisites:** [Lecture 04](Lecture-04.md), [Lecture 05](Lecture-05.md); the beginner series' [error-state note](../../../Phase%203%20-%20Artificial%20Intelligence/Track%20A%20-%20Hardware%20and%20Edge%20AI/4.%20Sensor%20Fusion/kalman-filter/16-error-state-kalman-filter.md); quaternions as rotations. **Effort:** reading 2.5 hours, exercise 3 hours. **Hardware:** CPU; the ESP32 track uses this filter in Lecture 10. **Roles:** state-estimation engineer, drone and legged-robot firmware engineer.

**Misconception this lecture corrects:** "put the four quaternion components in an EKF state and normalize after each update." The quaternion has four numbers but three degrees of freedom, so its covariance is singular, the update breaks the unit norm, and renormalizing afterwards moves the estimate in a direction the filter never accounted for. The error-state filter keeps the quaternion outside the filter and estimates a 3-D rotation error, whose covariance is well conditioned.

## 1. Conventions, fixed once

[`labs/eskf_attitude.py`](labs/eskf_attitude.py) and the C core use: Hamilton quaternions in (w, x, y, z) order; \( q \) rotates body vectors into the world, \( v_w = R(q)\,v_b \); a z-up world; a **local** (body-frame) error, \( q_{true} = q \otimes \operatorname{Exp}(\delta\theta) \). The derivations follow Solà's [Quaternion kinematics for the error-state Kalman filter](https://arxiv.org/abs/1711.02508). Isaac Sim's Core Experimental prim API also returns (w, x, y, z); ROS messages and Isaac Lab use (x, y, z, w), so reorder at the boundary ([Isaac course, Lecture 08](../Isaac%20Sim%20and%20Isaac%20Lab/Lecture-08.md)).

The nominal state is \( q \) and the bias \( b \in \mathbb{R}^3 \). The error state is \( \delta x = [\delta\theta, \delta b] \), with a 6×6 covariance.

## 2. Propagation

With \( \bar\omega \) the gyro rate over the step minus the bias estimate:

$$
q \leftarrow q \otimes \operatorname{Exp}(\bar\omega\,\Delta t), \qquad
F = \begin{bmatrix} \operatorname{Exp}(\bar\omega\Delta t)^\top & -I\Delta t \\ 0 & I \end{bmatrix}, \qquad
Q = \operatorname{diag}(N^2\Delta t\, I,\; K^2\Delta t\, I)
$$

The first block row says that a body-frame error rotates with the body, and that a bias error turns into an angle error at rate \( -\delta b \). As in Lecture 04, \( \bar\omega \) is the *average of the previous and current gyro samples* (`AttitudeParams.trapezoid`, on by default). That choice is measured in Section 5.

## 3. The accelerometer update, derived

At rest the specific force in the world is \( f_w = [0, 0, +g] \) (Lecture 02), so the prediction in the body frame is \( h(q) = R(q)^\top f_w \). Perturb the true attitude by the local error: \( R_{true} = R\operatorname{Exp}(\delta\theta) \approx R(I + [\delta\theta]_\times) \). Then

$$
h_{true} = (I - [\delta\theta]_\times) R^\top f_w = h - [\delta\theta]_\times h = h + [h]_\times \delta\theta
\quad\Rightarrow\quad H = \big[\, [h]_\times \;\; 0_{3\times3} \,\big]
$$

using \( -a \times b = b \times a \). `test_measurement_jacobian_matches_finite_differences` perturbs \( q \) by small rotations and checks every entry of \( [h]_\times \) numerically, which catches the classic sign error.

The update then runs in four steps:

1. **Dynamic gate.** If \( \big|\,\|a\| - g\,\big| > 0.5 \) m/s², the reading is not a gravity measurement. Return `dynamic`.
2. **Statistical gate.** If NIS exceeds the \( \chi^2_3 \) 99.9% quantile (16.27), return `gated`.
3. **Inject** \( \delta\hat x = K y \): \( q \leftarrow q \otimes \operatorname{Exp}(\delta\hat\theta) \), \( b \leftarrow b + \delta\hat b \), normalize \( q \).
4. **Reset** the covariance to the new error definition: \( P \leftarrow G P G^\top \) with \( G = \operatorname{blockdiag}(I - [\tfrac12\delta\hat\theta]_\times,\; I) \). It is often dropped as nearly the identity; it costs a few dozen multiplications and keeps the filter exact.

## 4. What gravity can and cannot observe

Gravity is one vector. A rotation about that vector does not change it, so **yaw is unobservable** from a gyro and accelerometer alone, and so is the gyro bias along the vertical while the body stays level. Measured on a level, motionless board for 20 s (`test_yaw_is_unobservable_from_gravity`):

| Quantity | Start | After 20 s |
|---|---|---|
| Roll variance (rad²) | 2.5×10⁻³ | 5.9×10⁻⁸ |
| Yaw variance (rad²) | 2.5×10⁻³ | 0.134 (σ ≈ 21°) |
| z-bias estimate (truth 0.0101 rad/s) | 0 | 0.0033 |

The filter is right to be uncertain about yaw. It has no information, and its covariance says so. When the board rotates about several axes, the bias components take turns being horizontal and all three become observable: on `synthetic_tilt` the three bias estimates end within 1×10⁻⁴ rad/s of the truth. Yaw itself stays unobservable. A magnetometer, a visual heading or a position-fix sequence (Lecture 05) is needed to bound it.

## 5. Measured: the integration rule decides consistency

On `synthetic_tilt` (20 s of rotation about all axes at up to 0.8 rad/s, instantaneous gyro samples; NEES on \( \delta\theta \), 3 states, statistics after 3 s):

| Integration | Mean NEES | RMS attitude error |
|---|---|---|
| Average of consecutive samples (default) | **1.55** | **2.2×10⁻³ rad** |
| Current sample only, datasheet \( Q \) | 33 | 7.2×10⁻² rad (4°, mostly yaw) |
| Current sample only, gyro noise × 10 | 1.26 | 5.2×10⁻³ rad |

With the end-point rule the yaw error grows by 4° with the filter fully confident, because the integration error lands in the one direction no measurement corrects. Inflating \( Q \) hides it at 2.4 times the error of the trapezoidal filter. `test_trapezoidal_integration_makes_the_eskf_consistent` asserts the first two rows. As in Lecture 04, choose the rule from what your sensor's samples represent.

## 6. Disturbances

`synthetic_tilt(shake=(12.0, 13.0, 3.0))` adds a 3 m/s² non-gravity acceleration for one second. **Measured here:** of the 201 accelerometer samples in that second, 161 failed the magnitude gate and 39 the NIS gate; one passed. None of the 3,799 samples outside the window was rejected. Roll and pitch error stayed at 0.32 mrad RMS (0.71 mrad worst) over the run. The gyro carried the attitude through the disturbance; a gyro bias error of 0.004 rad/s would have added only 4 mrad in that second. `test_tracks_roll_pitch_learns_bias_and_rejects_shake` asserts the rejection pattern with room for the 0.1% false rejections a 99.9% gate makes by design.

## 7. On a driving robot: the acceleration the gate cannot see

Mount the same filter on the robot of Lecture 05 and it fails, quietly. While the robot speeds up, slows down or turns, the accelerometer also measures the vehicle's own acceleration: \( \dot v \) along body x and the centripetal \( v\omega \) along body y. A horizontal acceleration \( a \) changes the magnitude only at second order, \( \|f\| = \sqrt{g^2 + a^2} \approx g + a^2/2g \), so 1 m/s² adds 0.05 m/s², far inside the 0.5 m/s² dynamic gate. The NIS gate catches the large readings. The smaller ones pass, tilt the estimate, and through that tilt the filter "learns" a vertical gyro bias it has no information about.

**Measured here** on the course drive (`synthetic_drive`, 5 seeds) and on the Isaac Sim Jetbot recording of Lecture 03 (5 noise seeds; the Jetbot drives the same profile at 0.6 times the speed), with the final yaw error divided by the filter's own yaw standard deviation:

| Accelerometer handling | Synthetic: tilt RMS | Synthetic: \( \lvert\text{yaw error}\rvert/\sigma \) | Isaac: tilt RMS | Isaac: \( \lvert\text{yaw error}\rvert/\sigma \) |
|---|---|---|---|---|
| As in Section 3 | 14–20 mrad | 11–17 | 4.9–5.2 mrad | 3.1–11.2 |
| Minus the robot's own acceleration (`WheelAcceleration`) | 1.2–1.3 mrad | 0.4–1.0 | 0.8–1.0 mrad | 0.5–1.5 |
| Skipped while the wheels report motion | 1.9–3.6 mrad | 0.0–1.9 | 1.4–5.2 mrad | 0.4–5.8 |

Uncompensated, the filter ends the first synthetic seed 55° wrong in yaw while reporting σ = 4°, and its vertical bias estimate peaks at 0.14 rad/s against a truth of 0.010.

The fix uses sensors the robot already has. `WheelAcceleration(radius)` turns the wheel encoders and the bias-corrected gyro into the body-frame specific force of the robot's own motion, \( (\dot v,\, v\omega,\, 0) \), differencing \( v \) over 10 samples, because a one-sample difference of encoder speeds at 200 Hz is mostly noise (about 0.3 m/s²). `update_accel(acc, linear=...)` subtracts it before both gates:

```python
wheels = WheelAcceleration(radius=0.033)
for prev, row in zip(rows, rows[1:]):
    dt = row["t"] - prev["t"]
    f.predict((row["gyro_x"], row["gyro_y"], row["gyro_z"]), dt)
    linear = wheels.update(row["wheel_l"], row["wheel_r"], dt, row["gyro_z"] - f.b[2])
    f.update_accel((row["acc_x"], row["acc_y"], row["acc_z"]), linear=linear)
```

`test_driving_robot_needs_its_own_acceleration_removed` asserts the first two rows on a 9 s drive: beyond 5σ and 8 mrad without the correction, within 3σ and 3 mrad with it. Skipping updates while moving is simpler, and it held on synthetic data, but on the Isaac recording it was overconfident in two of five runs. The correction assumes level ground and an IMU near the axle centre; on a slope or with a lever arm, those terms must be added too. The C core of Lecture 09 implements Section 3 as it stands, for the hand-held board of Lecture 10. On a driving robot, subtract the same vector from the accelerometer reading before calling `kf_att_update_accel`, or skip the update while the wheels report motion.

## 8. Alternatives you will meet

* **Madgwick and Mahony filters** are complementary-filter variants: very cheap, no covariance, a single gain. They are good baselines and good fallbacks. Compare them with this filter on the same log, and remember they cannot gate on NIS.
* **Espressif's esp-dsp** library ships an EKF example for IMU attitude with a 13-element state that estimates gyroscope errors (`idf.py create-project-from-example "espressif/esp-dsp:kalman"`). It is a useful second implementation to compare against on the ESP32, but check its conventions (quaternion order, frames, gravity sign) before comparing numbers.
* **Full inertial navigation** adds position, velocity and accelerometer bias (15 states). It needs position or velocity aiding (wheels, GNSS, vision): without it, double-integrated acceleration diverges within seconds.

## 9. Exercise

**Exercise / pseudocode** (CPU):

1. **Worked example.** Run the ESKF on `synthetic_tilt()`, print roll and pitch error and the yaw standard deviation every second, and reproduce the Section 4 table.
2. **Guided variation.** Turn the reset Jacobian off (use the identity) and the dynamic gate off. Measure the effect of each on NEES and on the shake window. Which matters more here, and why?
3. **Independent transfer.** Add a magnetometer update (a known horizontal field, body-frame measurement \( h_m = R^\top m_w \), Jacobian \( [h_m]_\times \)) and show that the yaw variance stops growing. Add a hard-iron offset to the simulated magnetometer and show what NIS does.

**Deliverable:** `attitude_report.md` with the observability table, the integration-rule table reproduced, and the magnetometer extension's yaw variance plot or table. **Acceptance:** every NEES value states the number of states and samples, and the magnetometer Jacobian passes a finite-difference test.

## Failure clinic and self-check

**Failure clinic:** an accelerometer model with the gravity sign flipped converges upside down. A global-error \( H \) paired with a local-error injection makes the filter consistent only near the identity attitude. Quaternions read in (x, y, z, w) order as (w, x, y, z) give a 180° flip that the filter tries, and fails, to correct. The yaw estimate is shipped to a controller with its 21° standard deviation ignored. The hand-held board's filter is moved onto a wheeled robot without removing the robot's own acceleration, and it reports a confident yaw that is tens of degrees off.

1. **Why is the error state 3-D when the quaternion is 4-D?** The unit norm removes one degree of freedom; the error is a small rotation vector.
2. **Why does a rotation about gravity not change the accelerometer prediction?** \( [h]_\times h = 0 \): the measurement Jacobian has no component along \( h \).
3. **Why do all three bias components become observable when the board tumbles?** Each body axis spends time horizontal, where a bias on that axis tilts the predicted gravity.
4. **The gate rejected 200 samples in one second. Was attitude lost?** No; the gyro integrated through it, and the error budget for one second of bias error is milliradians.
5. **Why does the dynamic gate pass a robot braking at 1 m/s²?** A horizontal acceleration changes \( \|f\| \) by about \( a^2/2g \), here 0.05 m/s², ten times below the gate. Remove the robot's own acceleration instead (Section 7).

[Previous: an EKF for a differential-drive robot](Lecture-05.md) · [Course index](README.md) · [Next: is the filter telling the truth?](Lecture-07.md)
