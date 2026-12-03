# Lesson 03 — Predict: Driving Blind

Learn what the filter believes about the robot, how it moves that belief forward in time, and why the blue ring grows whenever no position fix arrives.

**Effort:** 1.5 hours. **Hardware:** any laptop; Isaac Sim optional. **Code:** [`ekf_planar.py`](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/labs/ekf_planar.py), [`filter_tracks.py`](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/labs/filter_tracks.py). **Theory in depth:** main course [Lecture 05](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/Lecture-05.md).

## 1. What the filter believes

A Kalman filter keeps two things: a best guess, the *state* \( \hat{x} \), and how unsure it is about that guess, the *covariance* \( P \). The planar EKF behind the blue line keeps six numbers:

| State | Meaning | Unit | Measured directly? |
|---|---|---|---|
| \( p_x, p_y \) | Position in the world | m | Only by the 1 Hz fixes |
| \( \theta \) | Heading | rad | Never |
| \( v \) | Forward speed | m/s | By the wheels |
| \( \omega \) | Yaw rate | rad/s | By the wheels and the gyro |
| \( b_g \) | Gyro bias | rad/s | Never, only through the gyro−wheel difference |

\( P \) is a 6 × 6 matrix. Its diagonal holds the variance of each state, and its off-diagonal terms say how errors are linked: for example, "if my heading is off, my position is off too".

## 2. The predict step

Between measurements the filter assumes the robot keeps its speed and turn rate. Over one step \( \Delta t \) = 5 ms:

$$
p_x \leftarrow p_x + v\cos\theta\,\Delta t, \qquad p_y \leftarrow p_y + v\sin\theta\,\Delta t, \qquad \theta \leftarrow \theta + \omega\,\Delta t
$$

and \( v, \omega, b_g \) stay as they are. The real robot does not keep its speed: the profile changes it. The filter admits this through the *process noise* \( Q \), which adds doubt to \( v \), \( \omega \) and \( b_g \) at every step (`PlanarParams`: \( \sigma_a \) = 0.5 m/s²/√Hz, \( \sigma_\alpha \) = 1.0 rad/s²/√Hz, \( \sigma_{bw} \) = 10⁻⁴ rad/s²/√Hz).

The covariance moves forward as

$$
P \leftarrow F P F^\top + Q
$$

where \( F \) is the Jacobian of the motion model: how a small error in each state becomes an error one step later. Its most important entry links heading to position. A heading error \( \delta\theta \) moves the predicted position sideways by \( v\,\delta\theta\,\Delta t \) per step. The faster the robot drives with an uncertain heading, the faster its position doubt grows.

## 3. The blue ring

The ring is the set of positions \( p \) with

$$
(p - \hat{p})^\top P_{pp}^{-1} (p - \hat{p}) = 5.991
$$

where \( P_{pp} \) is the 2 × 2 position block of \( P \). For a 2-D Gaussian error, 95% of the probability lies inside this ellipse (5.991 is the 95% point of a chi-square distribution with 2 degrees of freedom). Along each principal axis the ring sits at \( \sqrt{5.991} = 2.45 \) standard deviations. That is wider than the familiar 1.96 in one dimension, because two independent errors are more likely to have one of them large.

At the start, the default `P0` gives every position axis a standard deviation of 10 cm, so the ring's radius is 2.45 × 10 = 24.5 cm. That is the first number on the window's ring line.

## 4. Driving blind, measured

Turn the fixes off, and the filter can only predict and use the wheels and the gyro:

```bash
python3 filter_tracks.py data/isaac_jetbot_run.csv data/isaac_jetbot_run.json --fix-rate 0
python3 filter_tracks.py data/isaac_jetbot_run.csv data/isaac_jetbot_run.json --fix-rate 0 --p0 0.001
```

| Time | 5 s | 10 s | 12 s | 15 s | 20 s |
|---|---|---|---|---|---|
| Distance from the start | 0.81 m | 2.00 m | 2.00 m | 1.95 m | 2.81 m |
| Ring, default `P0` (10 cm, 0.1 rad) | 31.5 cm | 54.6 cm | 54.7 cm | 53.5 cm | 72.9 cm |
| Ring, start known to 1 mm and 1 mrad | 1.6 cm | 2.2 cm | 2.2 cm | 3.0 cm | 4.7 cm |

The actual RMS position error in both runs is **1.7 cm**. The rings differ by a factor of 15 for the same estimate, and the reason is the initial heading. With the default `P0` the filter says it does not know its starting heading to better than 0.1 rad (5.7°). A heading error at the start rotates the whole path about the start point, so it moves the robot sideways by about \( \sigma_{\theta 0}\, d \), where \( d \) is the distance from the start. Adding the 10 cm starting position doubt:

$$
\text{ring} \approx 2.45\sqrt{\sigma_{p0}^2 + (\sigma_{\theta 0}\, d)^2} = 2.45\sqrt{0.1^2 + (0.1 \times 2.00)^2} = 54.7 \text{ cm at } 10 \text{ s}
$$

which matches the measured 54.6 cm. The same formula explains why the ring stays flat while the robot spins in place (10–12 s, \( d \) constant) and shrinks a little by 15 s, when the right arc brings the robot back closer to its start. When told its start, the filter's ring grows only from the wheel and gyro noise: 4.7 cm after 20 s.

## 5. Dead reckoning: the red line

The red line is the same EKF fed every wheel and gyro measurement but no fix. Two things make it good on this drive:

* **The wheels do not slip.** Lesson 02 measured wheel odometry within 0.1 mm/s of the truth.
* **The filter learns the gyro bias without fixes.** Both the gyro and the wheels measure the turn rate, so their difference is the bias (Lesson 04).

Measured RMS error of dead reckoning: **0.8 cm** with noise seed 1, **1.0 cm** averaged over seeds 1–10. On a real floor, wheel slip and a wrong wheel radius make dead reckoning drift without limit. That is the job of the fixes, and Lesson 05 returns to it.

**In the window:** start the recorder with `--overlay-fix-rate 0`. The blue and red lines coincide, and the ring only grows. Add `--overlay-p0 0.001` and the ring stays small around the robot.

## 6. Exercise

1. Run both commands of section 4. Copy the ring line of each and the RMS error line.
2. Check the formula of section 4 at 5 s and at 20 s, using the distances in the table. Which term dominates at 5 s, and which at 20 s?
3. Set `--p0 0.03` (3 cm and 0.03 rad) with `--fix-rate 0`. Predict the ring at 20 s with the formula before you run it, then compare.

**Deliverable:** your predictions, the measured values, and one sentence on what limits the formula, given that it ignores the wheel and gyro noise. (Measured for exercise 3: 22.3 cm against the formula's 21.9 cm. Adding the 4.7 cm that the noise alone produces, in quadrature, gives 22.4 cm.)

## Self-check

1. **Why does the ring grow faster while the robot drives than while it stands still?** Position doubt comes from heading doubt times distance travelled (the \( F \) entry \( v\,\delta\theta\,\Delta t \)), and from speed doubt times time. At standstill the wheels report \( v \approx 0 \) precisely, so little doubt reaches the position.
2. **Can the filter ever learn its heading here without fixes?** No. Nothing in the wheels or the gyro measures absolute heading; they measure only its rate. With fixes, the heading becomes observable through motion, because the direction of travel shows up in successive positions.
3. **Why is the ring drawn at 2.45σ and not 2σ?** In two dimensions a circle of radius 2σ contains only 86.5% of the probability (\( 1 - e^{-2} \)). The 95% ellipse sits at 2.45σ along each principal axis.
4. **Is a large ring a bad filter?** Not by itself. A ring that is honest about a poorly known start is correct. Lesson 05 asks whether the ring matches the actual errors.

**Previous:** [Lesson 02](Lesson-02.md) · **Next:** [Lesson 04 — Update: A Measurement Arrives](Lesson-04.md).
