# Lecture 04 — The Linear Kalman Filter Done Right

Implement the update so that it stays symmetric and positive definite, gate measurements on their own statistics, and use the two-state tilt filter to see that model error, not tuning, decides consistency.

**Prerequisites:** [Lecture 02](Lecture-02.md), [Lecture 03](Lecture-03.md); the beginner series' [matrix form](../../../Phase%203%20-%20Artificial%20Intelligence/Track%20A%20-%20Hardware%20and%20Edge%20AI/4.%20Sensor%20Fusion/kalman-filter/10-matrix-form.md) and [numerical implementation](../../../Phase%203%20-%20Artificial%20Intelligence/Track%20A%20-%20Hardware%20and%20Edge%20AI/4.%20Sensor%20Fusion/kalman-filter/20-numerical-implementation.md) notes. **Effort:** reading 1.5 hours, exercise 2 hours. **Hardware:** CPU. **Roles:** state-estimation engineer, firmware engineer.

**Misconception this lecture corrects:** "if the filter is overconfident, increase Q until it isn't." Inflating Q hides a modeling error and costs accuracy. In this lecture's measured example, fixing how the gyro is integrated makes the filter both five times more accurate and consistent with the datasheet's Q.

## 1. Four implementation rules

[`labs/kf_linear.py`](labs/kf_linear.py) implements predict and update with four rules that every later filter, and the C core, keeps:

1. **Joseph-form update.** \( P^+ = (I-KH)P(I-KH)^\top + KRK^\top \) is valid for *any* gain \( K \) and stays symmetric positive semi-definite. The short form \( P^+ = (I-KH)P \) is algebraically equal only for the exact optimal gain, and in floating point it is not even symmetric. `test_joseph_equals_simple_form_only_for_optimal_gain` checks both statements: equal to 12 decimal places for the optimal gain; for a deliberately wrong gain, Joseph is exactly symmetric and positive definite while the short form is asymmetric by more than \( 10^{-3} \).
2. **Symmetrize after every predict and update.** Round-off makes \( P_{ij} \ne P_{ji} \); averaging the two triangles costs nothing.
3. **Gate on the normalized innovation squared.** With innovation \( y = z - Hx \) and \( S = HPH^\top + R \),

    $$ \text{NIS} = y^\top S^{-1} y \sim \chi^2_m $$

    for an \( m \)-dimensional measurement if the filter is consistent. Reject the measurement when NIS exceeds the 99.9% quantile: 10.83 for \( m=1 \), 13.82 for \( m=2 \), 16.27 for \( m=3 \) (`consistency.gate`). By design such a gate also rejects about 0.1% of good measurements, so Lecture 06's test allows a few rejections outside a disturbance window instead of demanding none.
4. **A rejected or non-finite measurement leaves the state untouched,** and the reason is returned (`UpdateResult.reason`: `ok`, `gated`, `non_finite`). Firmware counts these; silently fusing a NaN corrupts \( P \) forever.

## 2. The tilt filter

A single axis of an IMU board tilting about its y axis. The state is pitch and gyro bias, \( x = [\theta, b] \). The gyro rate \( \omega_m \) is an input:

$$
\theta_{k+1} = \theta_k + (\omega_m - b)\,\Delta t, \quad b_{k+1} = b_k + w_b, \qquad
F = \begin{bmatrix}1 & -\Delta t\\ 0 & 1\end{bmatrix},\;
B = \begin{bmatrix}\Delta t\\ 0\end{bmatrix}
$$

with \( Q = \text{diag}(N^2\Delta t,\; K^2\Delta t) \) from the sensor model card. The accelerometer gives a pitch measurement. Rotating by \( \theta \) about y, the specific force at rest is \( R_y(\theta)^\top [0, 0, g]^\top = [-g\sin\theta, 0, g\cos\theta] \), so

$$
z = \operatorname{atan2}(-a_x, a_z), \qquad H = [1, 0], \qquad R \approx (\sigma_a / g)^2
$$

(`accel_pitch`). The bias is observable because the gyro integral and the accelerometer angle disagree by exactly the integrated bias.

The **complementary filter** \( \theta \leftarrow \alpha(\theta + \omega_m\Delta t) + (1-\alpha)\,z \) with \( \alpha = \tau/(\tau + \Delta t) \) is the usual alternative. It has no bias state, so a constant bias \( b \) leaves a steady pitch error of about \( b\tau \).

## 3. A measured example: model error versus tuning

The test log is `synthetic_tilt(amplitudes=(0.0, 0.6, 0.0))`: 20 s of pure pitch motion at up to 0.6 rad/s, 200 Hz, with the course's sensor noise. Its gyro samples are instantaneous rates, as a simulator's are. **Measured here** (statistics after the first 2 s; NEES on \( [\theta, b] \), 2 states, so a consistent filter averages about 2):

| Filter | Pitch RMSE | Mean NEES | Bias estimate (truth −0.00291 rad/s) |
|---|---|---|---|
| Kalman, trapezoidal integration, datasheet \( Q \) | **0.17 mrad** | **1.37** | −0.00286 |
| Kalman, end-point integration, datasheet \( Q \) | 0.86 mrad | 23.96 | −0.00284 |
| Kalman, end-point, angle noise in \( Q \) × 10 | 0.47 mrad | 2.48 | −0.00283 |
| Kalman, trapezoidal, angle noise in \( Q \) × 1000 | 0.72 mrad | 0.50 | −0.00293 |
| Complementary filter, \( \tau = 1 \) s | 3.01 mrad | — | none |

Read it row by row. With the gyro sample at the *end* of each step, the filter integrates the wrong rate whenever the rate changes within the step. The error is systematic and tiny per step, \( \tfrac{1}{2}\dot\omega\,\Delta t^2 \), but it piles up between accelerometer corrections, and the datasheet \( Q \) knows nothing about it. NEES of 24 says the filter is twelve times overconfident in variance. Inflating the angle noise tenfold restores consistency and halves the error, which is the "tuning" fix. Integrating the *average* of consecutive samples (the trapezoidal rule) removes most of the model error: the error falls five times below the end-point filter and NEES sits near 2 with the unmodified datasheet \( Q \). Overshooting the inflation (× 1000) makes the filter underconfident and less accurate again.

`TiltKF` therefore integrates the trapezoidal average by default (`TiltParams.trapezoid`); `test_integration_rule_is_model_error_not_tuning` asserts all three conclusions. **The right rule depends on what a sample is.** Instantaneous samples (simulators, many SPI gyros read without averaging) want the trapezoidal rule. A sensor whose output is already an average over the output interval wants the end-point rule. Check your IMU's filter and FIFO settings, then decide from a logged run, not from a guess.

**Tested here:**

```python
import math
from sim_log import synthetic_tilt
from kf_linear import TiltKF, TiltParams
log, kf = synthetic_tilt(amplitudes=(0.0, 0.6, 0.0)), TiltKF(TiltParams())
for row in log.rows:
    kf.step(row["gyro_y"], row["acc_x"], row["acc_z"])
print(round(kf.bias, 5), round(log.truth_bias[-1][1], 5))     # -0.00286 -0.00291
```

## 4. The steady-state filter is a complementary filter with an integrator

With constant \( F, Q, H, R \), the covariance converges, and so does the gain, \( K \to [k_1, k_2]^\top \). The update then reads

$$
\theta \leftarrow \theta^- + k_1(z - \theta^-), \qquad b \leftarrow b + k_2(z - \theta^-)
$$

The first line is a complementary filter with \( \alpha = 1 - k_1 \). The second line is an integral controller that pushes the bias estimate until the angle error averages to zero. A firmware engineer can precompute \( k_1, k_2 \) offline and run a filter with no covariance at all, at the price of losing the gating statistics and the adaptation during start-up. Compute the steady-state gains of `TiltKF(TiltParams())` by iterating predict/update on a constant measurement, and compare the equivalent \( \tau \approx \Delta t(1-k_1)/k_1 \) with the 1 s you would have picked by hand.

## 5. Exercise

**Exercise / pseudocode** (CPU):

1. **Worked example.** Reproduce the table of Section 3 (the loop is in `test_filters.py`, `LinearFilter.tilt_run`). Plot or print the pitch error of the end-point and trapezoidal filters on the same time axis: where do they differ most?
2. **Guided variation.** Raise the motion amplitude to 1.2 rad/s and the frequency, and repeat. Does the end-point filter's NEES grow? Halve `dt` (400 Hz): which filter benefits more, and why?
3. **Independent transfer.** On the ESP32 (Lecture 10) log 60 s of real gyro and accelerometer data while you tilt the board by hand. Run both integration rules offline. Without ground truth, compare their NIS (Lecture 07) and decide which rule matches your sensor's configuration.

**Deliverable:** `tilt_report.md` with the reproduced table, the steady-state gains and equivalent \( \tau \), and your integration-rule decision with evidence. **Acceptance:** NEES values are reported with the number of samples they average, and the decision cites the sensor's filter configuration or the NIS comparison.

## Failure clinic and self-check

**Failure clinic:** \( P \) loses symmetry after thousands of short-form updates and the Cholesky factorization of \( S \) fails at minute 40. A NaN from a disconnected sensor enters the update and every later estimate is NaN. The gate threshold is set in standard deviations ("3σ") for a 3-D measurement, so it rejects about 1 good sample in 34, not 1 in 370 (the χ² 99.73% quantile for 3 degrees of freedom is 14.2, not 9).

1. **Why does the Joseph form matter if the gain is optimal?** Round-off makes the computed gain slightly suboptimal, and the short form then loses symmetry and definiteness; Joseph does not.
2. **NEES is 24 for two states. What does that mean in words?** The squared errors are about twelve times larger than the covariance claims: the filter is overconfident.
3. **Why does the trapezoidal rule help in this test and not necessarily on your robot?** The simulated gyro reports instantaneous rates. A gyro that averages over the sample interval already integrates correctly with the end-point rule.
4. **What does a 99.9% gate cost on good data?** 0.1% false rejections; at 200 Hz that is one rejected accelerometer update every 5 s on average, which is acceptable only because the gyro carries the attitude in between.

[Previous: Isaac Sim as the ground-truth generator](Lecture-03.md) · [Course index](README.md) · [Next: an EKF for a differential-drive robot](Lecture-05.md)
