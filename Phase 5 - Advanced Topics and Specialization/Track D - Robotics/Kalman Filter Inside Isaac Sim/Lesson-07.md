# Lesson 07 — Experiments and Capstone

Use everything so far to run your own experiments: change one thing, predict what the window will show, run it, and explain the result in terms of \( P \), \( Q \), \( R \) and \( K \).

**Effort:** 3–5 hours including the capstone. **Hardware:** any laptop; Isaac Sim for the recording experiments.

## 1. The knobs

| Where | Knob | What it changes |
|---|---|---|
| The recording (Isaac Sim) | `--speed-scale` | How fast the profile drives (default 0.6). The recorder refuses speeds the Jetbot's wheels cannot reach: above 0.647 the right arc needs more than 95% of their 720°/s limit |
| | `--gyro imu` | Use Isaac's raw IMU gyro, with the solver's resting-pitch artifact |
| | `--wheels velocity` | Use the wheel joint velocities, with the same artifact, instead of differenced angles |
| | `--env grid`, `--env none` | Plainer scenery. The recording does not change |
| The window | `--overlay-seed N` | The noise seed of the copy the drawn filters run on (default 1) |
| | `--overlay-fix-rate HZ` | Fixes per second in that copy (default 1; 0 = none) |
| | `--overlay-p0 S` | The drawn EKF's starting doubt, in m and rad (default 0.1) |
| The CPU | `filter_tracks.py --seed --fix-rate --p0` | The same three filters as the window, on any recording |
| | `filters_on_log.py --seeds M` | NEES over \( M \) seeds, the attitude filter variants |
| | `NoiseSpec(...)` in `add_noise` | Sensor noise: `wheel_sigma`, `fix_sigma`, gyro density and bias, and more |
| | `PlanarParams(...)`, `tuned(...)` | What the filter *assumes*: \( Q \) (`sigma_a`, `sigma_alpha`), \( R \) (`sigma_fix`, `sigma_wheel_w`, …) |

The last two rows are the most important pair in the course. `NoiseSpec` is the world. `PlanarParams` is the filter's model of the world. Most filter failures are a mismatch between the two.

## 2. The method

1. **Ask one question** that changes one knob.
2. **Write your prediction** before you run anything: which number moves, in which direction, and why, in terms of \( P \), \( Q \), \( R \), \( K \).
3. **Run at least 10 noise seeds** for any number you report. One seed can mislead (experiment C).
4. **Compare** the result with your prediction, and explain any difference by its mechanism.
5. **State a limit**: what your experiment does not show.

## 3. Four guided experiments

Make each prediction first. The measured results are below each one; read them only after you have run it.

**A. More fixes, or fewer.** Run `filter_tracks.py` on the shipped recording with `--fix-rate 0.2`, `1` and `5`.

| Fix rate | EKF RMS (seed 1) | Ring just before the first fix | Ring at the end |
|---|---|---|---|
| 0.2 Hz | 5.5 cm | 31.5 cm (at 5 s) | 18.3 cm |
| 1 Hz | 2.5 cm | 24.5 cm (at 1 s) | 10.1 cm |
| 5 Hz | 3.4 cm | 24.5 cm (at 0.2 s) | 4.5 cm |

More fixes always shrink the ring, but on this drive they never beat dead reckoning, because of `P0` (Lesson 05). At 0.2 Hz the robot is already moving when the first fix arrives, so the ring has grown to 31.5 cm and the filter adopts that fix even more strongly. Caution: changing the fix rate also changes the random draw, because fixes and sensor noise share one generator. Compare the three filters within one run, not one run with another.

**B. Tell the filter where it starts.** `--p0 0.001`: EKF 0.7 cm with seed 1, 1.0 cm averaged over seeds 1–10. That is dead reckoning's accuracy, plus the fixes' guarantee that the error stays bounded on a longer drive. In the window (`--overlay-p0 0.001`) the blue line stops jumping at the yellow dots.

**C. One seed is not a result.** `--seed 1`, `2` and `4`:

| Seed | EKF | Dead reckoning |
|---|---|---|
| 1 | 2.5 cm | 0.8 cm |
| 2 | 4.9 cm | 0.4 cm |
| 4 | 8.0 cm | 2.9 cm |

The EKF's error triples between seeds on the same drive. Report a mean and a range over at least 10 seeds.

**D. A sensor artifact makes the filter overconfident** (Isaac Sim). Record with `--wheels velocity`, then run `filters_on_log.py --seeds 20` on the recording. Measured (main course [Lecture 03](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/Lecture-03.md#5-add-noise-outside-the-simulator)):

| Wheel rates from | NEES mean | NEES max | Inside the band |
|---|---|---|---|
| Differenced joint angles (default) | 2.02 | 3.44 | 67% |
| Joint velocities (solver artifact) | 3.13 | 10.89 | 48% |

The artifact adds a small fake speed and turn rate. The filter takes them as signal and becomes overconfident, with NEES above the band. Its \( R \) says nothing about a bias it does not model. This is the most common way real filters fail: an unmodelled error source.

## 4. Capstone

Choose one question, or propose your own:

* What fix accuracy, with the filter's `sigma_fix` set to match, makes the EKF beat dead reckoning on this drive?
* Correct the Jetbot's wheel \( R \) (Lesson 04) and the starting doubt together. Is the filter honest at 20 seeds?
* Make the drive longer with `sim_log.synthetic_drive(profile=...)` and a repeated profile. At what length does dead reckoning's error pass the EKF's?
* Deliver the fixes late (`add_noise(..., fix_delay=0.3)`). What happens to the EKF, and does `ReplayEKF` (main course [Lecture 08](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/Lecture-08.md)) restore it?

**Deliverable:** a report of one to two pages containing:

1. the question and your written prediction, dated before the run;
2. a table over at least 10 seeds (mean and range), with the exact command or script for every number;
3. the mechanism, in terms of \( P \), \( Q \), \( R \) and \( K \);
4. one screenshot of the window that shows the effect, if you have Isaac Sim (`--overlay-*` options);
5. one limit of the experiment.

**Acceptance criteria:** someone else reproduces every number from your commands; the prediction was written first and is compared honestly, a wrong prediction being fine; the explanation names the mechanism, not just the outcome; at least one number tests the filter's honesty (NEES or the ring against the actual error), not only its accuracy.

## Self-check

1. **What is the difference between `NoiseSpec` and `PlanarParams`?** `NoiseSpec` sets the noise the world adds; `PlanarParams` sets the noise the filter assumes. Accuracy and honesty both depend on how well the second matches the first.
2. **Why compare the three filters within one run when changing the fix rate?** The fix rate changes the shared random sequence, so two runs see different sensor noise. Within one run, all three filters see the same data.
3. **A change makes the RMS error better but NEES worse. Is it an improvement?** Not by itself. The filter now claims the wrong uncertainty, and anything that uses its covariance (gates, planners, sensor fusion downstream) will be misled.
4. **Where do you go from here?** Part B of this course, from [Lesson 08](Lesson-08.md), gives the robot its own camera. The main course's [Lecture 08](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/Lecture-08.md) covers delayed measurements. [Lecture 09](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/Lecture-09.md) turns the same filter into portable C, and Lectures 10–11 run it on an ESP32 and a Jetson Orin Nano, where nothing knows the truth.

**Previous:** [Lesson 06](Lesson-06.md) · **Next:** [Lesson 08 — The Camera as a Sensor](Lesson-08.md), the start of Part B · **Back to the [course overview](README.md).**
