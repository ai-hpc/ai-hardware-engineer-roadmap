# Lesson 06 — Which Way Is Down?

The planar filter assumed the floor is flat. Here you meet the filter that estimates the robot's 3-D attitude, see how it uses gravity, and measure how a driving robot fools it.

**Effort:** 1.5 hours. **Hardware:** any laptop. **Code:** [`eskf_attitude.py`](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/labs/eskf_attitude.py), [`filters_on_log.py`](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/labs/filters_on_log.py). **Theory in depth:** main course [Lecture 06](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/Lecture-06.md).

## 1. Gravity as a reference

The gyro measures how fast the robot rotates. Integrated over time it gives the attitude, but every bias and every noise sample accumulates, so the integral drifts. Something absolute has to correct it. For roll and pitch that something is gravity. A resting accelerometer reads +9.81 m/s² along whichever body axis points up (Lesson 02 measured 9.8065 in Isaac). The direction of that reading in the body frame says which way is down.

Gravity says nothing about heading: rotating the robot about the vertical does not change what the accelerometer reads. Without a compass or position fixes, the yaw uncertainty grows forever.

## 2. The attitude filter

The main course's *error-state* Kalman filter keeps the attitude as a quaternion \( q \) and the gyro bias \( b_g \). Its covariance describes small errors around them, three angles and three bias components, so it never has to handle a quaternion's unit-length constraint.

* **Predict** with every gyro sample: rotate \( q \) by \( (\omega_m - b_g)\Delta t \), using the average of two consecutive samples, and grow the covariance.
* **Update** with every accelerometer sample. The predicted reading is gravity rotated into the body frame, \( h(q) = R(q)^\top [0, 0, g] \), and the difference from the measured reading corrects roll, pitch and the bias.
* **Gate** each update. If the magnitude of the reading differs from \( g \) by more than 0.5 m/s², the robot is accelerating and the sample is skipped. The NIS test of Lesson 04 then runs as well.

## 3. The trap on a driving robot

An accelerometer cannot tell gravity from the robot's own acceleration. On a moving robot it reads gravity *plus* the push that speeds the robot up and turns it. The norm gate was meant to catch that, but a sideways acceleration \( a \) changes the magnitude only by \( \sqrt{g^2 + a^2} - g \approx a^2/(2g) \), at second order. Measured on the Isaac drive:

| Motion | Largest value | Change of \( \lvert a \rvert \) | Gate | Tilt if believed as gravity |
|---|---|---|---|---|
| Speeding up, leaving the spin (t = 12.0 s) | 1.16 m/s² | 69 mm/s² | 500 mm/s² | 118 mrad (6.8°) |
| Turning in the left arc (t = 8.9 s), \( v\omega \) | 0.072 m/s² | 0.3 mm/s² | 500 mm/s² | 7.3 mrad |

The gate does catch the accelerometer's short spikes, up to 2.0 m/s² in this recording. It misses the smooth accelerations of ordinary driving, so the filter reads them as a tilted gravity vector. It then tilts its estimate, and because tilt and gyro bias are linked in its covariance, wrong information spreads into the bias and the yaw.

## 4. The fix: subtract what the wheels know

The wheels know the robot's own acceleration. On level ground the specific force of the robot's motion, in the body frame, is

$$
a_{\text{motion}} = \left[\dot{v},\; v\,\omega,\; 0\right]
$$

where \( \dot v \) comes from the wheel speed (differenced over 10 samples, because one 5 ms difference is mostly noise) and \( \omega \) from the bias-corrected gyro. `WheelAcceleration` computes it, and the filter subtracts it before the gate (`update_accel(acc, linear=...)`). Measured with `filters_on_log.py` on three noise seeds:

```bash
python3 filters_on_log.py data/isaac_jetbot_run.csv data/isaac_jetbot_run.json --seeds 10
```

| Variant | Tilt error, RMS | \( \lvert \)yaw error\( \rvert \) / claimed σ |
|---|---|---|
| As is: the robot's acceleration treated as gravity | 4.9–5.2 mrad | 5.7–11.2 |
| Robot's acceleration subtracted (`WheelAcceleration`) | 0.84–0.98 mrad | 0.89–1.2 |
| Accelerometer skipped whenever the wheels report motion | 1.4–5.2 mrad | 0.35–5.8 |

The middle row is the fix. The tilt error drops five-fold, and the yaw error falls back to about one claimed standard deviation: the filter is honest again. Skipping updates while moving helps sometimes. But this drive is mostly moving, so the filter goes long stretches without any correction, and the results vary widely from run to run.

The second column is Lesson 05's honesty test applied to one state. A yaw error of 11 standard deviations means the filter claimed it knew its heading far better than it did.

## 5. Exercise

1. Compute \( v\omega \) for the right arc (0.36 m/s, −0.18 rad/s, the profile at speed scale 0.6) and the tilt it would cause if believed. Compare with the table.
2. Run `filters_on_log.py` with `--attitude-runs 5` and report the range of each variant. Did the ordering of the three variants change?
3. Read `WheelAcceleration` and say what it assumes about the IMU's position on the robot. What would break on a robot with the IMU 20 cm in front of the axle? (Hint: a point ahead of the axle also feels \( \dot\omega \times r \) and \( \omega^2 r \).)

**Deliverable:** your numbers, and two sentences on what a filter needs to know about the vehicle before it can trust an accelerometer.

## Self-check

1. **Why can gravity correct roll and pitch but not yaw?** Rotating about the vertical leaves the gravity direction in the body frame unchanged, so the accelerometer cannot see it.
2. **Why does the norm gate miss a 1 m/s² acceleration?** Adding a sideways 1 m/s² to 9.81 m/s² changes the magnitude by only about 0.05 m/s², ten times below the 0.5 m/s² gate.
3. **Why does a tilt error damage the yaw estimate?** The filter's covariance links tilt, bias and heading. False tilt corrections inject false information about the gyro bias, and the bias error integrates into heading.
4. **What do the wheels give the attitude filter that the gyro cannot?** The robot's forward acceleration and speed, \( \dot v \) and \( v \), so the robot's own motion can be removed from the accelerometer reading.

**Previous:** [Lesson 05](Lesson-05.md) · **Next:** [Lesson 07 — Experiments and Capstone](Lesson-07.md).
