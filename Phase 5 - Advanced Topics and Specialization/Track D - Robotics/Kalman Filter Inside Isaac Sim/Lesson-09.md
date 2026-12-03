# Lesson 09 — Camera Fixes in the EKF

Feed the camera's ranges and bearings into the planar EKF: write the measurement model, linearize it, watch the first camera frame settle the heading before the position, and compare the result with Part A's position fixes.

**Effort:** 2–3 hours. **Hardware:** any laptop; Isaac Sim for section 6. **Code:** [`landmarks.py`](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/labs/landmarks.py), [`filter_tracks.py`](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/labs/filter_tracks.py) `--landmarks`. **Theory in depth:** main course [Lecture 05](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/Lecture-05.md) (the planar EKF).

## 1. The measurement model

The state is Part A's: \( x = [p_x, p_y, \theta, v, \omega, b_g] \). The camera sits at \( o = (0.069, 0) \) m in the chassis frame, so for a heading \( \theta \) it is at

$$
c = p + R(\theta)\, o
$$

in the world. For a board at a known position \( L \), with \( d = L - c \), the camera measures

$$
z = h(x) = \begin{bmatrix} r \\ \beta \end{bmatrix} = \begin{bmatrix} \lVert d \rVert \\ \operatorname{atan2}(d_y, d_x) - \theta \end{bmatrix}
$$

`landmarks.range_bearing(x, board, offset)` is this function. Unlike Part A's position fix, \( h \) is nonlinear: an atan2, a square root, and the heading inside a rotation. The EKF linearizes it at the current estimate.

## 2. The Jacobian

With \( q = \lVert d \rVert^2 \), \( r = \sqrt{q} \), and \( c' = \partial c / \partial \theta = R'(\theta)\, o \), the camera's motion when the robot turns:

$$
H = \begin{bmatrix} -d_x / r & -d_y / r & -(d_x c'_x + d_y c'_y)/r & 0 & 0 & 0 \\ d_y / q & -d_x / q & (d_y c'_x - d_x c'_y)/q - 1 & 0 & 0 & 0 \end{bmatrix}
$$

`landmarks.jacobian` computes it, and `LandmarkTests.test_jacobian_matches_finite_differences` checks it against finite differences. Read the rows:

* **Range row.** Moving the robot toward the board shortens the range one for one; the heading enters only through the 6.9 cm camera offset.
* **Bearing row.** The heading entry is about \( -1 \): turning the robot 1 mrad left moves every board 1 mrad right in the picture. The position entries are about \( 1/r \): a sideways error of 10 cm changes the bearing to a board 4.7 m away by only 21 mrad.

That second row explains the first camera frame.

## 3. The update

`landmarks.update_landmark` is a standard EKF update with three details:

1. **Wrap the bearing innovation** into \( (-\pi, \pi] \). A board straight behind the robot can be measured at \( +179.9^\circ \) and predicted at \( -179.9^\circ \); the difference is 0.2°, not 359.8°. `test_gate_wrap_and_bad_input` puts a bearing across \( \pm\pi \) and checks it.
2. **Gate** on NIS with 2 degrees of freedom at 99.9% (13.82), exactly like the wheel and fix updates of Lesson 04.
3. **Joseph form** for the covariance, and wrap the heading again after the state correction.

The measurement noise \( R = \operatorname{diag}(\sigma_r^2, \sigma_\beta^2) \) comes from Lesson 08's measurements:

* \( \sigma_\beta \) = 0.7 mrad: three times the measured 0.24 mrad. Lesson 10 explains the margin.
* \( \sigma_r(r) \) = 1 cm + 1% of \( r \) + \( 0.23\,\text{cm} \times r^2 \) (\( r \) in m): a floor, the +1% bias, and the \( r^2 \) growth of a range that comes from apparent size. At 3 m that is 6.1 cm, generous next to the measured 3.9 cm RMS, because the bias is not noise.

Each sighting is one update. A frame with three boards gives three updates at the same time stamp, applied after that instant's gyro and wheel readings.

## 4. The first camera frame, step by step

Save this as `lesson09.py` in the labs folder and run `python3 lesson09.py`:

```python
"""Lesson 09: the first camera fixes, one at a time (seed 1, the window's EKF)."""
import math
from pathlib import Path

from ekf_planar import Event, PlanarEKF, PlanarParams, apply, default_p0, events_from_log
from filter_tracks import semi_major
from landmarks import SIGMA_BEARING, jacobian, read_visual, sigma_range, update_landmark
from sim_log import NoiseSpec, add_noise, read_log

log = read_log(Path("data/isaac_jetbot_run.csv"), Path("data/isaac_jetbot_run.json"))
detections, boards, offset = read_visual("data/isaac_jetbot_run.landmarks.csv", "data/isaac_jetbot_run.camera.json")
noisy, robot = add_noise(log, NoiseSpec(), seed=1, fix_rate=0.0), log.manifest["robot"]
sightings = [Event(d["t"], "landmark", (d["id"], d["range"], d["bearing"])) for d in detections]
events = sorted(events_from_log(noisy.rows, robot["wheel_radius"], robot["track_width"]) + sightings,
                key=lambda e: (e.t, e.kind == "landmark"))
ekf = PlanarEKF(PlanarParams(exact_q=True), p0=default_p0())


def show(label):
    p = ekf.P
    print(f"{label:30s} sd x {100 * math.sqrt(p[0][0]):4.1f} cm, y {100 * math.sqrt(p[1][1]):4.1f} cm, "
          f"heading {1000 * math.sqrt(p[2][2]):5.1f} mrad, ring {100 * semi_major(p[0][0], p[0][1], p[1][1]):4.1f} cm")


count = 0
for event in events:
    if event.kind != "landmark":
        apply(ekf, event)
        continue
    board, r, b = event.data
    if count == 0:
        show("before the first camera fix")
        h = jacobian(ekf.x, boards[board], offset)
        print(f"board {board} at {r:.2f} m, {math.degrees(b):+.1f} deg: H for (x, y, heading) =",
              [[round(v, 3) for v in row[:3]] for row in h])
    update_landmark(ekf, (r, b), boards[board], offset, sigma_range(r), SIGMA_BEARING)
    count += 1
    if count in (1, 2, 4, 30):
        show(f"after fix {count} (t {event.t:.1f} s, board {board})")
    if count == 30:
        break
```

```text
before the first camera fix    sd x 10.0 cm, y 10.0 cm, heading 100.0 mrad, ring 24.5 cm
board 1 at 4.74 m, +44.8 deg: H for (x, y, heading) = [[-0.709, -0.705, -0.049], [0.15, -0.151, -1.01]]
after fix 1 (t 0.1 s, board 1) sd x  8.6 cm, y  8.7 cm, heading  20.6 mrad, ring 24.0 cm
after fix 2 (t 0.1 s, board 0) sd x  6.5 cm, y  3.9 cm, heading  15.4 mrad, ring 18.4 cm
after fix 4 (t 0.2 s, board 0) sd x  5.4 cm, y  3.3 cm, heading  12.9 mrad, ring 15.5 cm
after fix 30 (t 1.5 s, board 0) sd x  2.5 cm, y  1.5 cm, heading   5.9 mrad, ring  7.1 cm
```

The filter starts with 10 cm of doubt on each axis and 100 mrad (5.7°) on the heading.

* **The first sighting** (board 1, 4.7 m away) cuts the heading doubt from 100 to 20.6 mrad but leaves the ring almost unchanged. The bearing row of \( H \) says why. A heading error of 100 mrad moves the predicted bearing by 100 mrad, but a position error of 10 cm moves it by only about 21 mrad. So the bearing mostly measures where the robot is *looking*. The range, with \( \sigma_r \) = 10.9 cm at that distance, adds little.
* **The second sighting in the same frame** (board 0, in another direction) is what starts the triangulation. Two lines of sight from known points cross at the robot, and the ring drops to 18.4 cm.
* **After that,** every frame adds two or three sightings from slightly different places, and the ring keeps shrinking.

## 5. The whole drive

```bash
python3 filter_tracks.py data/isaac_jetbot_run.csv data/isaac_jetbot_run.json \
    --landmarks data/isaac_jetbot_run.landmarks.csv --camera data/isaac_jetbot_run.camera.json
```

```text
camera fixes: 567 detections of 6 ArUco boards, 0 refused by the gate; noise seed 1 on the other sensors, EKF P0 sigma 0.1, exact process noise
RMS position error against the truth: dead reckoning 1.7 cm, EKF 0.6 cm, EKF told its start (1 mm, 1 mrad) 0.2 cm
EKF 95% position ellipse, longest radius: 24.5 cm at the start, 24.5 cm just before the first camera fix (t = 0.10 s), 24.0 cm just after it, 0.5 cm at the end
```

The camera sightings replace the position fixes; the gyro and wheels get the same seeded noise as in Part A. Dead reckoning reads 1.7 cm here, not Part A's 0.8 cm, only because no fixes are drawn from the noise generator, so the gyro and wheels get a different draw (Lesson 07, experiment A). "Exact process noise" is the subject of Lesson 10.

The ring, through the drive, with camera fixes and with Part A's position fixes (longest radius in cm, seed 1, at the track point nearest each time):

| Time | 0.1 s | 1 s | 2 s | 5 s | 10 s | 15 s | 20 s | end |
|---|---|---|---|---|---|---|---|---|
| Camera fixes | 18.4 | 8.5 | 6.2 | 3.4 | 1.3 | 0.3 | 0.5 | 0.5 |
| Position fixes (Part A) | 24.5 | 24.5 | 17.3 | 18.5 | 14.8 | 10.4 | 11.0 | 10.1 |

| Position RMS error | Seed 1 | Seeds 1–10 |
|---|---|---|
| EKF with position fixes (Part A) | 2.5 cm | 4.9 cm |
| EKF with camera fixes | 0.6 cm | 0.60 cm |

The camera turns the EKF from worse than dead reckoning (Part A's puzzle) into about three times better than it on seed 1, and its error over ten seeds is an eighth of Part A's. The ring at the end is 20 times smaller. The ring grows slightly after 15 s because the robot ends the drive seeing only boards 2 and 5, both on one side, which is weaker geometry than three boards around it. The 10-seed RMS comes from `visual_consistency.py` (Lesson 10).

## 6. In the window

```bash
<isaac-sim>/python.sh isaac_record.py --gui --camera --out run1
```

With `--camera`, the window draws the same EKF with camera fixes instead of position fixes. There are no yellow dots. During the replays, a yellow line runs from the EKF's position to each board the camera saw in its latest frame, magenta if the gate refused that sighting. Watch two things: the lines switch from one set of boards to another as the robot turns, and the blue ring, 24.5 cm across at the start, is down to 3.4 cm when the first turn begins (5 s) and under 2 cm by 10 s.

![The Isaac Sim window after a drive with --camera, seen from above: the true path, dead reckoning and the EKF are drawn on top of one another, because their centimetre differences vanish at this scale; two of the six boards stand on the rack face](images/window-camera-overview.jpg)

## Exercises

1. **Bearings only.** Pass `sigma_range(r) * 1000` instead of `sigma_range(r)` in `lesson09.py`, so the filter ignores the range. How do the first frame's numbers change? With which geometry can bearings alone fix a position?
2. **One board at a time.** Keep only board 0's sightings (`d["id"] == 0`). How fast does the ring shrink compared with all six boards, and in which direction does it stay longest?
3. **Gate.** Corrupt one sighting by adding 0.05 rad to its bearing. Does the gate refuse it? Compute its NIS by hand from \( S = H P H^\top + R \) at that moment.

## Self-check

1. **Why does the first bearing fix the heading before the position?** Its heading entry in \( H \) is about \( -1 \); its position entries are about \( 1/r \approx 0.2 \) per metre. With 100 mrad of heading doubt and 10 cm of position doubt, the heading dominates the predicted bearing's uncertainty, so the gain puts most of the correction into the heading.
2. **Why must the bearing innovation be wrapped?** Angles are periodic. Without the wrap, a board near \( \pm 180^\circ \) produces innovations near \( 2\pi \) that the gate refuses or the update applies as a huge, wrong turn.
3. **Why is the camera offset in the model at all, when it is only 6.9 cm?** Leaving it out moves the viewpoint by 6.9 cm. For a board 2 m away and off to the side, that changes the predicted bearing by up to 35 mrad, about 140 times the camera's 0.24 mrad of noise.
4. **What does "0 refused by the gate" tell you, and what does it not?** No sighting disagreed with the filter beyond the 99.9% gate. It does not tell you that the filter's uncertainty is honest. That is NEES, in Lesson 10.

**Previous:** [Lesson 08](Lesson-08.md) · **Next:** [Lesson 10 — Precise Is Not Honest](Lesson-10.md)
