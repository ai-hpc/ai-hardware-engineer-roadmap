# Lecture 07 — Is the Filter Telling the Truth?

Test whether a filter's covariance matches its actual error with NEES and NIS, read the result correctly, and tune by fixing the model rather than by turning knobs until a plot looks smooth.

**Prerequisites:** [Lectures 04–06](Lecture-04.md). **Effort:** reading 2 hours, exercise 3 hours. **Hardware:** CPU. **Roles:** state-estimation engineer, validation engineer.

**Misconception this lecture corrects:** "a lower error is always a better filter." A filter whose error is low but whose covariance is ten times too small will be trusted by a planner, a controller or a gate that should not trust it. The covariance is part of the output, and it has to be tested like the estimate.

## 1. Two statistics

| | NEES | NIS |
|---|---|---|
| Formula | \( \varepsilon = e^\top P^{-1} e \), \( e = x_{true} - \hat x \) | \( \nu = y^\top S^{-1} y \), \( y = z - H\hat x^- \) |
| Needs ground truth | yes (simulation, motion capture) | **no**: works on a real robot |
| Distribution if consistent | \( \chi^2_n \), mean \( n \) (state dimension) | \( \chi^2_m \), mean \( m \) (measurement dimension) |
| Tells you | whether \( P \) matches the real error | whether \( S \) matches the real innovations |

One run is noisy, so average. With \( M \) independent Monte Carlo runs, the run-averaged NEES at a time step satisfies \( M\bar\varepsilon \sim \chi^2_{Mn} \). The two-sided \( 1-\alpha \) band for the average is

$$
\left[\frac{\chi^2_{\alpha/2}(Mn)}{M},\; \frac{\chi^2_{1-\alpha/2}(Mn)}{M}\right]
$$

(`consistency.averaged_band`). Expect about \( 1-\alpha \) of time steps inside the band, not all of them. [`labs/consistency.py`](labs/consistency.py) computes chi-square quantiles with only the standard library: the regularized incomplete gamma function, inverted by bisection. The tests check it against table values (3.8415, 5.9915, 9.2103, 7.8147, 6.6349; 20.4832 and 3.2470 for 10 degrees of freedom).

## 2. The strict case first: truth from the filter's own model

If the truth is simulated with exactly the filter's discrete model and noise, a correct implementation *must* be consistent. Any failure is a bug, not a tuning problem. **Tested here:**

```python
from consistency import ConstantVelocity1D, averaged_band, fraction_inside, run_cv_monte_carlo
model, runs = ConstantVelocity1D(), 30
for q_scale in (1.0, 0.01, 100.0):
    nees_avg, nis_avg = run_cv_monte_carlo(model, runs, 150, seed=3, q_scale=q_scale)
    print(q_scale, round(sum(nees_avg) / 150, 2), round(fraction_inside(nees_avg, averaged_band(2, runs)), 2))
```

| Filter's \( Q \) | Mean NEES (2 states) | Steps inside 99% band | Reading |
|---|---|---|---|
| true \( Q \) | 2.03 | 97% | consistent (NIS mean 0.99 for 1-D measurements) |
| \( Q \times 0.01 \) | 92.8 | 5% | overconfident: errors far larger than \( P \) admits |
| \( Q \times 100 \) | 1.09 | 28% | underconfident: \( P \) much larger than the errors |

The planar EKF passes the same strict test on its own model (`simulate_model`): 20 runs of 250 steps, mean NEES 5.98 for 6 states, every step inside the 99% band. Run the strict test whenever you change filter code. It separates implementation bugs from modeling questions.

## 3. The realistic case: truth from a different model

Real robots do not follow the filter's random-walk model. `drive_nees(seeds)` runs the planar EKF on `synthetic_drive`, whose speed and yaw rate follow smooth first-order responses to a command profile, and averages NEES on \( [p_x, p_y, \theta] \). **Measured here** with 10 seeds (20–29): mean 1.7 against an ideal 3, 64% of steps inside the 99% band \( [1.38, 5.37] \), maximum 3.02. The filter is **conservative**: it never claims more confidence than it has, and is sometimes too modest. `test_never_overconfident_on_unmodelled_motion` asserts the upper half of that statement on three seeds, the half that matters for safety.

## 4. Reading the plot

| Pattern of averaged NEES or NIS | Usual cause | Fix the model first |
|---|---|---|
| Above the band everywhere | \( Q \) or \( R \) too small for reality; or a wrong Jacobian | Check sensor card units; strict test for bugs |
| Above the band during maneuvers only | model error grows with motion (integration rule, unmodelled dynamics) | Better integration (Lectures 04, 06); add the missing state |
| A slow upward trend | unmodelled bias or scale error | Add the bias state; calibrate scale |
| Isolated spikes | outliers (slip, multipath, a bad sample) | Gate (Lecture 04); find the source |
| Below the band | \( Q \) or \( R \) too large | Reduce the inflated term; you are losing accuracy and gating too loosely |

**\( Q \) is a model-error budget.** Sensor noise fixes \( R \) and part of \( Q \) (Lecture 02). The rest of \( Q \) has to cover what the model gets wrong, and it belongs in the states where the model is wrong. Lectures 04 and 06 measured the alternative: inflating \( Q \) restored consistency at two to three times the error of the filter whose integration rule was fixed.

## 5. NIS is your health monitor on hardware

On the real robot there is no ground truth, but every update produces an innovation. A running average of NIS over the last \( W \) updates has the band \( [\chi^2_{\alpha/2}(Wm), \chi^2_{1-\alpha/2}(Wm)]/W \). A firmware monitor that compares the window average with that band detects a loose wheel, a heated gyro or a wrong mounting during operation. The ESP32 firmware counts rejections (Lecture 10), and the capstone adds the windowed NIS monitor. Check whiteness too: for a consistent filter, normalized innovations are uncorrelated in time. A strong lag-1 autocorrelation means a slow error the model does not contain.

**Adaptive \( R \)** (scaling \( R \) up while NIS is high) is a legitimate tool for sensors whose quality changes, such as GNSS under trees. It also hides modeling errors if used everywhere. Log every adaptation, and require the strict test of Section 2 to pass with adaptation off.

## 6. Exercise

**Exercise / pseudocode** (CPU):

1. **Worked example.** Reproduce the Section 2 table, then plot (or print every 10th step of) the averaged NEES with its band for the three \( Q \) scales.
2. **Guided variation.** Run `drive_nees(range(20, 30))` with `sigma_a` reduced from 0.5 to 0.05. Does the filter become overconfident on realistic motion? Find the smallest `sigma_a` that keeps the maximum inside the band, and report the position RMSE at that value.
3. **Independent transfer.** On a real log (the ESP32 tilt log of Lecture 04, or your robot), compute windowed NIS for every sensor and its whiteness (lag-1 autocorrelation of normalized innovations). Decide which sensor model is wrong, and change the model, not just its number.

**Deliverable:** `consistency_report.md` with the NEES/NIS tables, the band computation shown once by hand, the `sigma_a` sweep and your real-log NIS analysis. **Acceptance:** every NEES/NIS number states \( M \), \( n \) or \( m \), the band and the fraction inside; every tuning change names the model error it budgets.

## Failure clinic and self-check

**Failure clinic:** NEES computed with an unwrapped heading error is enormous once the robot passes ±180°. NEES averaged over time instead of over runs makes correlated errors look like many independent samples. A team tunes \( R \) of the wheels until NEES fits, and the gate then accepts every slip. A filter is shipped after one smooth-looking run.

1. **Why must the strict test pass before any tuning?** With truth from the filter's own model, inconsistency can only be an implementation error.
2. **Mean NEES 1.7 for 3 states on realistic motion: good or bad?** Safe but conservative. Accuracy and gate sharpness are being given away; reduce the inflated \( Q \) carefully while watching the upper band.
3. **Which statistic can a deployed robot compute, and why?** NIS, because it needs only measurements and the filter's own prediction.
4. **NIS is consistent but NEES is not. Is that possible?** Yes. Errors in unobservable directions (yaw in Lecture 06) never appear in innovations; only ground truth reveals them.

[Previous: attitude in 3D](Lecture-06.md) · [Course index](README.md) · [Next: time](Lecture-08.md)
