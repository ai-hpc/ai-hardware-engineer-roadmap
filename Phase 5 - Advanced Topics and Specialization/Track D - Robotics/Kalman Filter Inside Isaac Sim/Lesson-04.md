# Lesson 04 — Update: A Measurement Arrives

Learn what the filter does when a measurement arrives, compute the jump at the first yellow dot by hand, and see how the filter learns the gyro bias and when it refuses a measurement.

**Effort:** 2 hours. **Hardware:** any laptop; Isaac Sim optional. **Code:** [`ekf_planar.py`](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/labs/ekf_planar.py) (`_update`, `update_gyro`, `update_wheels`, `update_fix`). **Theory in depth:** main course [Lecture 04](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/Lecture-04.md) and [Lecture 05](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/Lecture-05.md).

## 1. The update in five lines

A measurement \( z \) is modelled as \( z = Hx + \text{noise} \), where the noise has covariance \( R \). The update compares it with what the filter expected and moves the state part of the way:

$$
\begin{aligned}
y &= z - H\hat{x} && \text{innovation: the surprise} \\
S &= H P H^\top + R && \text{how big a surprise is normal} \\
K &= P H^\top S^{-1} && \text{gain: how far to move} \\
\hat{x} &\leftarrow \hat{x} + K y && \text{the blue line jumps} \\
P &\leftarrow (I - KH)\,P\,(I - KH)^\top + K R K^\top && \text{the ring shrinks (Joseph form)}
\end{aligned}
$$

In one dimension, with prior variance \( P \) and measurement variance \( R \), the gain is \( K = P/(P+R) \). It is a trust ratio. A confident filter (\( P \ll R \)) barely moves, and a doubtful filter (\( P \gg R \)) adopts the measurement. Either way the new variance, \( (1-K)P = PR/(P+R) \), is smaller than both \( P \) and \( R \).

## 2. Three measurements, three rates

| Measurement | Rate | Model \( z = Hx \) | Noise the filter assumes (\( \sqrt{R} \)) |
|---|---|---|---|
| Gyro | 200 Hz | \( z = \omega + b_g \) | 2.4 mrad/s |
| Wheels | 50 Hz | \( z = [v, \omega] \) | 1.2 mm/s; 0.0146 rad/s |
| Position fix | 1 Hz | \( z = [p_x, p_y] \) | 10 cm per axis |

Every 5 ms the filter predicts and takes a gyro update. Every fourth step it also takes a wheel update, and once a second a fix. All three are linear in the state, so only the predict step of this EKF needs a Jacobian.

## 3. The first fix, by hand

At \( t \) = 1.005 s the first yellow dot appears. The robot has stood still since the start, so the filter's position doubt is still the starting 10 cm (the ring line says 24.5 cm both at the start and just before the fix). The fix noise is also 10 cm:

$$
K = \frac{P}{P + R} = \frac{0.1^2}{0.1^2 + 0.1^2} = 0.5
$$

per axis, because the x and y errors are not yet correlated. With noise seed 1 this fix lies 5.7 cm from the true position. The estimate, still at the start, moves half of that, **2.8 cm**, toward the dot. The new standard deviation is \( 0.1/\sqrt{2} \) = 7.07 cm, so the ring drops from 24.5 cm to **17.3 cm**. Both numbers are on the window's ring line.

## 4. The gain over the drive

Measured gain on the x axis at each fix (noise seed 1), and how far the blue line jumped:

| Fix | 1 (1 s) | 2 (2 s) | 3 (3 s) | … | 18 (18 s) | 19 (19 s) | 20 (20 s) |
|---|---|---|---|---|---|---|---|
| Gain \( K_x \) | 0.50 | 0.33 | 0.25 | … | 0.19 | 0.19 | 0.17 |
| Jump | 2.8 cm | 3.7 cm | 3.7 cm | … | 1.6 cm | 2.6 cm | 1.9 cm |

The first gains, 1/2, 1/3 and 1/4, are a running mean. Because the starting doubt equals one fix's noise, the start counts as one measurement, and each new fix is averaged in with equal weight. That is the rule from the entry diagnostic: averaging \( n \) equal readings divides the standard deviation by \( \sqrt{n} \). Once the robot drives, its position doubt grows between fixes (Lesson 03). The gain then settles where that growth balances the shrinking at each fix, about 0.17–0.19 here. The jumps never stop: every fix carries 10 cm of fresh noise, and a fifth of it moves the estimate.

**In the window:** start the recorder with `--overlay-p0 0.001`. Told its start, the filter's position doubt before the first fix is 0.3 cm, so its gain is about 0.0009 and the blue line barely moves at any yellow dot.

## 5. How the filter learns the gyro bias

The gyro measures \( \omega + b_g \) and the wheels measure \( \omega \). Neither alone separates the bias from the turn rate, but together they do: the bias is the difference. That is why \( b_g \) is in the state, and why the wheels and the gyro are both *measurements* rather than one of them driving the motion model. Main course [Lecture 05](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/Lecture-05.md) explains why the other arrangement breaks the noise assumptions.

Measured estimate of the gyro-z bias (noise seed 1; the true bias starts at 0.0100 rad/s and random-walks to near 0.0101 by the end):

| Time | 1 s | 5 s | 10 s | 20 s |
|---|---|---|---|---|
| Estimate ± 1σ (rad/s) | 0.0065 ± 0.0021 | 0.0086 ± 0.0010 | 0.0098 ± 0.0007 | 0.0104 ± 0.0005 |

The doubt shrinks as evidence accumulates, and the truth stays within about one standard deviation of the estimate.

## 6. The gate: when the filter refuses a measurement

Before an update, the filter computes the *normalized innovation squared*, \( \text{NIS} = y^\top S^{-1} y \). It measures how surprising the measurement is in units of the expected surprise. If the filter's model is right, NIS follows a chi-square distribution with as many degrees of freedom as the measurement has components. The filter refuses a measurement whose NIS exceeds the 99.9% point: 10.83 for the gyro, 13.82 for the wheels and fixes. A slipping wheel is refused this way (main course Lecture 05, §4).

On the Isaac recording, over noise seeds 1–10, **51 wheel updates were refused**, yet the wheels did not slip. The cause is \( R \). The filter's wheel yaw-rate noise, 0.0146 rad/s, was computed for the synthetic robot's 16 cm track. On the Jetbot's 12 cm track the same encoder noise gives \( \sigma_\omega = r\sqrt{2}\,\sigma_{\text{wheel}}/b \) = 0.0197 rad/s. Honest measurements looked too surprising to a filter that expected less noise:

```python
from pathlib import Path
from ekf_planar import PlanarEKF, PlanarParams, apply, events_from_log, tuned, wheel_sigmas
from sim_log import NoiseSpec, add_noise, read_log

log = read_log(Path("data/isaac_jetbot_run.csv"), Path("data/isaac_jetbot_run.json"))
jetbot = tuned(PlanarParams(), sigma_wheel_w=wheel_sigmas(0.05, 0.0335, 0.1204)[1])
for name, params in (("default", PlanarParams()), ("Jetbot", jetbot)):
    rejected = 0
    for seed in range(1, 11):
        noisy = add_noise(log, NoiseSpec(), seed=seed)
        ekf = PlanarEKF(params)
        for event in events_from_log(noisy.rows, 0.0335, 0.1204):
            result = apply(ekf, event)
            rejected += result is not None and not result.accepted
    print(name, "wheel R sigma", round(params.sigma_wheel_w, 4), "rad/s; rejected updates:", rejected)
```

```text
default wheel R sigma 0.0146 rad/s; rejected updates: 51
Jetbot wheel R sigma 0.0197 rad/s; rejected updates: 2
```

A gate protects the filter only if \( R \) is right. Set too small, it throws away good data; set too large, it lets bad data through.

## 7. Exercise

1. Compute the gain of the second fix by hand. Assume the position doubt did not grow during the second standing second, and compare with the table.
2. Run `filter_tracks.py` with `--fix-rate 5`. Predict whether the late gain is larger or smaller than at 1 Hz, then explain the ring line it prints (measured: 4.5 cm at the end).
3. Run the gate snippet, then add a third row with `sigma_wheel_w=0.03`. Explain the result before you run it.

**Deliverable:** the hand calculation, both predictions with their measured values, and two sentences on what a gate needs in order to work.

## Self-check

1. **Why does the blue line jump at a yellow dot but not at a gyro sample?** The gyro measures turn rate, not position, and every 5 ms its surprises are small. A gyro update corrects mainly \( \omega \) and \( b_g \). It moves the position only through the small correlations that prediction builds between them, and that move is far too small to see.
2. **Why is the first gain exactly 0.5?** The prior position variance equals the fix variance, (10 cm)², and the robot has not moved, so nothing has added doubt.
3. **Why do the gains start at 1/2, 1/3, 1/4?** With no motion, the filter averages the fixes. The start counts as one reading, so the \( n \)-th fix gets weight \( 1/(n+1) \).
4. **The filter refused 51 good measurements. Was it wrong to?** Its decision was right for the model it was given. The model was wrong: \( R \) understated the Jetbot's yaw-rate noise. Fix the model, not the gate.

**Previous:** [Lesson 03](Lesson-03.md) · **Next:** [Lesson 05 — Is the Filter Honest?](Lesson-05.md).
