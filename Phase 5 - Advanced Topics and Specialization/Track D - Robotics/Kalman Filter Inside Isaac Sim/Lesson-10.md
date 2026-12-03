# Lesson 10 — Precise Is Not Honest

Lesson 09's camera EKF has an eighth of Part A's error over ten seeds. This lesson tests whether it is also honest. As first built it was not, and finding out why shows what a precise sensor does to a filter: it exposes every small error that a coarse sensor hid. Each cause is fixed where it lives: the motion model, the detector, and \( R \).

**Effort:** 2–3 hours. **Hardware:** any laptop. **Code:** [`visual_consistency.py`](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/labs/visual_consistency.py), [`ekf_planar.py`](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/labs/ekf_planar.py) (`process_noise`), [`visual_fixes.py`](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/labs/visual_fixes.py) (`board_in_picture`). **Background:** Lesson 05 (NEES and the band).

## 1. The verdict first

```bash
python3 visual_consistency.py data/isaac_jetbot_run.csv data/isaac_jetbot_run.json \
    --landmarks data/isaac_jetbot_run.landmarks.csv --camera data/isaac_jetbot_run.camera.json
```

```text
NEES on [px, py, θ] averaged over 10 seeds: ideal mean 3, 99% band [1.38, 5.37]
variant          detections   mean    max       at  inside      RMS
as first built          580   4.30  31.87  12.30 s     64%  0.59 cm
exact Q                 580   2.10   9.69   5.11 s     77%  0.56 cm
edge rule               567   1.98   5.22   9.61 s     76%  0.59 cm
Part B default          567   1.56   3.74   9.71 s     55%  0.60 cm
```

It takes about a minute. Each row adds one change to the row above, and the rest of the lesson explains them in order. The **RMS** column, the accuracy, hardly moves. Every problem in this lesson was invisible to accuracy.

Read the first row the way Lesson 05 taught you. The mean, 4.30, is above the ideal 3: the filter is overconfident on average. At 12.30 s the averaged NEES reaches 31.9. There the actual error is about \( \sqrt{31.9/3} \approx 3.3 \) times what the filter claims. A gate built on that covariance would start refusing good measurements, and a planner would trust a ring three times too small.

## 2. Cause 1: the filter turns the heading by the wrong rate

The first row's peak is at 12.30 s. The robot spins in place at 0.48 rad/s from about 9.3 s to 12.0 s. Then the spin stops and the robot drives off: between 12.0 and 12.4 s the yaw rate falls to zero.

Look at how the recording relates the yaw rate to the heading. Run this in the labs folder:

```python
import math
from pathlib import Path
from quat import yaw_of
from sim_log import read_log

rows = read_log(Path("data/isaac_jetbot_run.csv"), Path("data/isaac_jetbot_run.json")).rows
yaw = [yaw_of((r["gt_qw"], r["gt_qx"], r["gt_qy"], r["gt_qz"])) for r in rows]
old = mean = 0.0
for k in range(1, len(rows)):
    dt, turned = rows[k]["t"] - rows[k - 1]["t"], math.remainder(yaw[k] - yaw[k - 1], 2 * math.pi)
    old += turned - rows[k - 1]["gyro_z"] * dt                                  # the step's first rate
    mean += turned - (rows[k - 1]["gyro_z"] + rows[k]["gyro_z"]) / 2 * dt      # the mean of both rates
    if round(rows[k]["t"], 3) in (4.0, 8.0, 11.0, 14.0, 18.0):
        print(f"t {rows[k]['t']:4.1f} s  rate {rows[k]['gyro_z']:+.3f} rad/s  "
              f"yaw minus integral: first rate {1000 * old:+.3f} mrad, mean rate {1000 * mean:+.3f} mrad")
```

```text
t  4.0 s  rate -0.001 rad/s  yaw minus integral: first rate -0.000 mrad, mean rate -0.000 mrad
t  8.0 s  rate +0.239 rad/s  yaw minus integral: first rate +0.612 mrad, mean rate +0.012 mrad
t 11.0 s  rate +0.479 rad/s  yaw minus integral: first rate +1.229 mrad, mean rate +0.028 mrad
t 14.0 s  rate -0.181 rad/s  yaw minus integral: first rate -0.417 mrad, mean rate +0.032 mrad
t 18.0 s  rate -0.001 rad/s  yaw minus integral: first rate +0.020 mrad, mean rate +0.021 mrad
```

The gyro reports the rate *at* each sample instant. Between two samples, the heading turns by the mean of the two rates, the trapezoid rule: over the whole drive it stays within 0.03 mrad. Integrating each step's *first* rate instead leaves the heading behind by about \( \omega \Delta t / 2 \): 1.2 mrad at 0.48 rad/s. That is what the filter does.

**Why the filter uses the first rate.** Part A's \( Q \) is the first-order discretization (main course [Lecture 05](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/Lecture-05.md)): \( Q = \operatorname{diag}(0, 0, 0, \sigma_a^2 \Delta t, \sigma_\alpha^2 \Delta t, \sigma_{bw}^2 \Delta t) \). In it, the random change of the rate during a step does not touch the heading in that step. So when the gyro reports a new rate, the update corrects \( \omega \) but not \( \theta \), and the prediction \( \theta_k = \theta_{k-1} + \omega_{k-1} \Delta t \) integrates the step's first rate.

**What happens at 12.3 s.** During the spin the heading lags by 1.2 mrad, and the camera's bearings pull it forward by that much. When the spin stops, the lag disappears but the correction stays. For a moment the filter's heading is 1.2 mrad ahead, and its covariance knows nothing about it. Every board's bearing then disagrees with the filter in the same direction.

**Why Part A never saw it.** 1.2 mrad of heading error is 1.2 mm of position per metre driven, far below fixes with 10 cm of noise. Next to bearings with 0.24 mrad of noise, it is five times the noise.

**The fix: the exact discretization.** Van Loan's method integrates the noise over the step instead of adding it at the end:

$$
Q = \int_0^{\Delta t} \Phi(\tau)\, G Q_c G^\top \Phi(\tau)^\top \, d\tau
$$

For this model the integral has a closed form. The entries that matter here are

$$
Q_{\theta\theta} = \sigma_\alpha^2 \frac{\Delta t^3}{3}, \qquad Q_{\theta\omega} = \sigma_\alpha^2 \frac{\Delta t^2}{2}, \qquad Q_{\omega\omega} = \sigma_\alpha^2 \Delta t
$$

with the same pattern for position and speed along the heading. The cross term \( Q_{\theta\omega} \) is the key. When a gyro reading reveals that the rate changed by \( \delta\omega \), the update now also moves the heading by about \( Q_{\theta\omega}/Q_{\omega\omega} \cdot \delta\omega = (\Delta t/2)\, \delta\omega \), because within one step the new process noise dominates the rate's uncertainty. That is the trapezoid rule. It is `PlanarParams(exact_q=True)` in `ekf_planar.py`, and two tests pin it down:

* `test_exact_q_is_van_loans_integral` integrates the formula above numerically and compares it with the closed form;
* `test_exact_q_turns_the_heading_by_the_trapezoid_rule` ramps the rate to 0.5 rad/s. The first-order filter ends \( \omega \Delta t / 2 \) behind; the exact one ends within 5% of that from zero.

Part A keeps the first-order \( Q \) as its default, because the firmware's C code mirrors it. Lecture 05 leaves "the exact discretization (Van Loan's method)" as an exercise; this is the worked solution. Row 2 of the table shows the result: the mean drops from 4.30 to 2.10 and the 12.30 s peak is gone.

## 3. Cause 2: a sighting the detector should not have trusted

Row 2 has a new peak, 9.69 at 5.11 s. It is the same on every seed. Run `visual_consistency.camera_nees` with one seed at a time (`seeds=[s]`) on every detection (`read_visual(..., keep_cut=True)`), with `exact_q=True` and a bearing sigma of 0.0005:

```text
NEES at 5.11 s, seeds 1-10: 10.0 9.2 9.3 10.1 9.3 9.2 9.6 9.0 9.4 9.9
```

The seeds change only the gyro and wheel noise. The camera sightings are the same recording in every run. A peak that does not move with the seed comes from what all runs share: the camera data.

At 5.1 s, board 1 sits at the left edge of the picture with its white margin cut off: this is Lesson 08's second picture. That sighting is 14.4 cm short and 1.88 mrad off in bearing. The gate does not stop it: its NIS is 6.44, under the 13.82 gate. A gate catches gross errors. It cannot catch one that is merely three or four times larger than expected.

The fix belongs in the detector, not the filter. `visual_fixes.board_in_picture` keeps a sighting only when the whole board, white margin included, is inside the image. Sightings that fail the test stay in the CSV with `cut = 1`, and `landmarks.read_visual` leaves them out. On this drive that is 13 of 580 sightings. Row 3: the maximum falls to 5.22, inside the band.

## 4. Cause 3: one mistake, counted many times

Row 3 is inside the band, but only just: 5.22 against 5.37, at 9.61 s. Two things remain:

* **An outlier.** At 9.6 s, as the spin starts, board 1 is near the middle of the picture, but its bearing is off by 1.58 mrad, and by 0.85 mrad in the next frame. The rest of the drive has 0.24 mrad RMS.
* **Repeated pictures.** From 20.16 s the robot stands still, and the camera sees boards 2 and 5 another 18 times from the same place. Each picture repeats the same small errors. The filter counts them as 18 independent pieces of evidence and shrinks its covariance for each one.

The filter's \( R \) assumes independent errors, and neither of these is independent. Rows 1–3 use \( \sigma_\beta \) = 0.5 mrad, twice the measured spread. The Part B default, `landmarks.SIGMA_BEARING`, is 0.7 mrad. Row 4: maximum 3.74, never above the band, and an RMS of 0.60 cm instead of 0.59.

Why not stop at 0.5 mrad, which row 3 shows inside the band? A second recording of the same drive (not shipped, with different render noise) peaks at 5.64 with OpenCV 4.14 and 5.50 with OpenCV 4.6 at 0.5 mrad. Both are above the band. At 0.7 mrad they peak at 3.50 and 3.42. A filter tuned to the edge of honesty on one recording fails on the next.

Raising \( R \) is the bluntest remedy for correlated errors. Here it costs nothing, because the camera is far more precise than the task needs. Sharper remedies, each a good capstone:

* fuse a board again only after the robot has moved or turned enough to give it a new view;
* estimate a per-board bias as part of the state;
* keep the correlated part as a "consider" parameter: the Schmidt–Kalman filter.

## 5. What the four rows teach

* **Accuracy did not reveal any of the three causes.** The RMS stayed between 0.56 and 0.60 cm. Only NEES, which needs the truth, showed them.
* **A precise sensor audits the rest of the filter.** The half-step heading lag was in Part A all along. Ten-centimetre fixes hid it.
* **Fix each error where it lives.** The heading lag belongs to the motion model, the cut board to the detector, and the repeated pictures to \( R \). Inflating \( R \) alone would have hidden the first two causes, not removed them.

**Without IDs.** ArUco IDs made data association free (Lesson 08). Natural landmarks, such as corners, poles or features, have no IDs. Then the filter must decide which landmark a measurement belongs to, usually by its NIS: take the candidate with the smallest NIS below the gate, or test candidate pairings jointly (joint compatibility). A wrong association is a gross error that the gate may not catch, which is why markers are common where they can be placed.

## Exercises

1. **Twenty seeds.** Run `visual_consistency.py --seeds 20`. The band narrows to the 20-seed band. Do the conclusions hold?
2. **Accuracy hides it.** Run `filter_tracks.py` with `--landmarks`, `--camera` and `--q first-order`. Compare its RMS with the default run. What would you have concluded from RMS alone?
3. **Tune \( \sigma_\beta \).** Use `visual_consistency.camera_nees` with 0.3, 0.5, 0.7, 1.0 and 2.0 mrad on the edge-rule data. Plot NEES max and RMS against \( \sigma_\beta \). Where does the RMS start to suffer?
4. **Move before you look again.** Implement the first sharper remedy above: fuse a board again only after the robot has moved 5 cm or turned 20 mrad since that board's last accepted sighting. With \( \sigma_\beta \) = 0.5 mrad, is it honest? What does it cost in RMS?

## Self-check

1. **Why does a NEES peak that is identical on every seed point to the data?** The seeds change only the simulated gyro and wheel noise. Everything that does not change with the seed (the camera sightings, the drive, the filter's model) is shared by all runs, and so is a peak it causes.
2. **Why did Part A's filter not need the exact \( Q \)?** The heading lag it causes is 1.2 mrad at most here, about a millimetre of position per metre, far below fixes with 10 cm of noise.
3. **What does the gate catch, and what does it not?** It catches measurements far outside what the filter expects. A cut board's 1.9 mrad error with 0.5 mrad expected is within its NIS bound and goes through. Bad data must be caught before the filter where possible.
4. **The RMS was 0.59 cm in row 1 and 0.60 cm in row 4. What did the three fixes buy?** Honesty. The ring now means what it says, so the gate, a planner or another filter downstream can trust it. Lesson 05 called overconfidence the dangerous failure; this table is that failure, found and removed.

**Previous:** [Lesson 09](Lesson-09.md) · **Back to the [course overview](README.md).**
