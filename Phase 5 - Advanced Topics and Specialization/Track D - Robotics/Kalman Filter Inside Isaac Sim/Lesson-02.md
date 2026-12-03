# Lesson 02 — Truth and Sensors

Find out what the simulator knows, what the robot is allowed to measure, and how the noise in this course is made, then check all three in the recording yourself.

**Effort:** 1 hour. **Hardware:** any laptop; Isaac Sim optional. **Code:** [`isaac_record.py`](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/labs/isaac_record.py), [`sim_log.py`](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/labs/sim_log.py).

## 1. The truth

After every 5 ms physics step, the recorder asks PhysX where the Jetbot's chassis is: its position and its orientation as a quaternion. This *ground truth* is what makes a simulator valuable for estimation: you can measure the error of an estimate, not just look at it. A real robot never knows its true pose, which is the reason it needs a filter.

From consecutive poses the recorder also computes the true forward speed `gt_v` and the true yaw rate `gt_wz`, by central differences.

## 2. What the robot measures

| Sensor | Columns | How the recorder makes it | What it tells the filter |
|---|---|---|---|
| Accelerometer | `acc_x/y/z` | Isaac's IMU sensor on the chassis, read every step. It reports *specific force*: at rest, +9.81 m/s² along body z (the table pushes up) | Which way is down (Lesson 06) |
| Gyroscope | `gyro_x/y/z` | The body rotation between consecutive chassis orientations | How fast the robot turns |
| Wheel encoders | `wheel_l/r` | The wheel joint angles, differenced over each step, as an encoder counts ticks | Speed and turn rate of the body |
| Position fixes | `fix_valid`, `fix_t`, `fix_x/y` | Added later from the truth (section 3) | Where the robot is, roughly, once a second |

Two of these rows record a decision. Isaac's IMU has its own gyro output, and the wheel joints report velocities. With the PhysX TGS solver, though, a resting Jetbot reports a 0.093 rad/s pitch rate it never performs, and the wheel joint velocities carry the same artifact. A filter fed those would be told the robot turns while it stands still. Taking the rates from the pose and from the joint angles avoids the artifact. The main course's [Lecture 03](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/Lecture-03.md#3-recording-in-isaac-sim-6x) shows how that was found. Both choices can be switched back (`--gyro imu`, `--wheels velocity`) for Lesson 07.

From the two wheel rates \( \omega_l, \omega_r \) (rad/s), the wheel radius \( r \) and the track width \( b \), the body's speed and turn rate are

$$
v = r\,\frac{\omega_r + \omega_l}{2}, \qquad \omega = r\,\frac{\omega_r - \omega_l}{b}
$$

The Jetbot has \( r = 0.0335 \) m and \( b = 0.1204 \) m.

## 3. Ideal sensors, noise afterwards

The recorded sensors are perfect. `sim_log.add_noise` then makes a noisy copy, with a seed:

| Sensor | Noise in `NoiseSpec` | Per 5 ms sample |
|---|---|---|
| Gyroscope | white noise 1.7 × 10⁻⁴ rad/s/√Hz; a bias that starts at (0.004, −0.003, 0.010) rad/s and random-walks at 2 × 10⁻⁵ rad/s²/√Hz | \( 1.7\times10^{-4}/\sqrt{0.005} = 2.4 \) mrad/s |
| Accelerometer | white noise 2 × 10⁻³ m/s²/√Hz | 0.028 m/s² |
| Wheel encoders | 0.05 rad/s per wheel, per sample | 0.05 rad/s |
| Position fix | 10 cm per axis, 1 Hz, the first one at 1.005 s | 10 cm |

A noise *density* times \( 1/\sqrt{\Delta t} \) gives the standard deviation of one sample: faster sampling means noisier individual samples. The gyro bias is the term that matters most. A constant 0.010 rad/s error in the turn rate becomes a 12° heading error after 21 s if nothing corrects it.

**Is the scenery really harmless?** The recording made in the warehouse window and the one made headless have the same MD5, `e9b49ae0416036c0ecd5cbbcffc73a50`. Two mechanisms guarantee it. The recorder strips the physics from the warehouse before the simulation starts (3,303 physics schemas and prims in the 6.1 asset), and in the window an app update only renders: physics advances only when the recorder steps it.

## 4. Look at the data yourself

```python
from pathlib import Path
from statistics import fmean, median, pstdev
from ekf_planar import wheel_odometry
from sim_log import NoiseSpec, add_noise, read_log

log = read_log(Path("data/isaac_jetbot_run.csv"), Path("data/isaac_jetbot_run.json"))
rest = [row for row in log.rows if row["t"] < 2.0]                 # the profile starts with 2 s standing still
print(len(log.rows), "rows; at rest, median acc_z =", round(median(r["acc_z"] for r in rest), 4))
row = min(log.rows, key=lambda r: abs(r["t"] - 9.0))               # in the left arc
print("wheels:", [round(x, 4) for x in wheel_odometry(row["wheel_l"], row["wheel_r"], 0.0335, 0.1204)],
      "truth:", round(row["gt_v"], 4), round(row["gt_wz"], 4))
noisy = add_noise(log, NoiseSpec(), seed=1)
gz = [r["gyro_z"] for r in noisy.rows if r["t"] < 2.0]
print("noisy gyro_z at rest: mean", round(fmean(gz), 4), "std", round(pstdev(gz), 4))
```

Measured on the shipped recording:

```text
4200 rows; at rest, median acc_z = 9.8065
wheels: [0.2986, 0.2404] truth: 0.2987 0.2404
noisy gyro_z at rest: mean 0.0086 std 0.0023
```

* **9.8065 m/s² at rest** is Isaac's gravity (9.80665 m/s²), read as specific force.
* **The wheels match the truth to 0.1 mm/s.** Isaac's wheels do not slip on this drive, so wheel odometry is excellent. Remember this in Lesson 05.
* **The noisy gyro at rest** reads 0.0086 rad/s on average, with 2.3 mrad/s of scatter, close to the per-sample 2.4 mrad/s in the table. A robot at rest should read zero. Most of the mean is the 0.010 rad/s bias; the rest is a small real rotation while the robot settles, −0.0011 rad/s in the clean log. Standing still is when a filter can learn the bias (Lesson 04).

## 5. Exercise

1. Run the snippet. Then change the seed in `add_noise`, and explain which printed number changes and which does not.
2. Find the time in the log where `gt_wz` is largest. Which segment of the drive is it, and do the wheels agree?
3. Make a copy with `NoiseSpec(wheel_sigma=0.2)` (four times noisier encoders) and run `filter_tracks.filter_tracks` on it. Report the three RMS errors.

**Deliverable:** your printed numbers and one paragraph that explains them.

## Self-check

1. **What does an accelerometer lying still on a table read?** +g, about 9.81 m/s², along the axis pointing up. It measures specific force, the push of the table, not gravity itself; in free fall it would read zero.
2. **Why are the sensors recorded noise-free?** So that one simulation run serves any number of noise realizations and noise specifications, each reproducible from its seed.
3. **What can the wheel encoders not tell you?** Where the robot is. They measure how fast the wheels turn, so position from them alone is an integral that collects every small error (dead reckoning, Lesson 03), and they are wrong whenever a wheel slips.
4. **Why does a faster IMU give noisier samples?** The standard deviation of one sample is the noise density divided by \( \sqrt{\Delta t} \). Averaging fast samples recovers the same information.

**Previous:** [Lesson 01](Lesson-01.md) · **Next:** [Lesson 03 — Predict: Driving Blind](Lesson-03.md).
