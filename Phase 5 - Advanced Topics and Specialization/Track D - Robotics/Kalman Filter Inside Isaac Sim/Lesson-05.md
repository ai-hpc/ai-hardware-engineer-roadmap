# Lesson 05 — Is the Filter Honest?

Learn to test whether the ring tells the truth, and use the simulator's ground truth to find out why the blue line loses to the red one on this drive.

**Effort:** 2 hours. **Hardware:** any laptop. **Code:** [`filters_on_log.py`](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/labs/filters_on_log.py), [`consistency.py`](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/labs/consistency.py). **Theory in depth:** main course [Lecture 07](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/Lecture-07.md).

## 1. Two kinds of error

A filter reports an estimate and a covariance, a claim about how wrong the estimate is. In the simulator you also know the *actual* error, the truth minus the estimate. An honest filter is one whose actual errors look like draws from its own claimed distribution. Then the ring contains the robot about 95% of the time: not much less, which would be overconfidence, and not much more, which would be needless doubt.

Overconfidence is the dangerous failure. A filter sure of a wrong answer gates out the measurements that would correct it (Lesson 04), and a planner built on it drives into things. Needless doubt is the expensive failure: the filter follows noisy measurements more than it should.

## 2. NEES: the honesty number

For the position and heading error \( e = [e_x, e_y, e_\theta] \) and its covariance block \( P_3 \), the *normalized estimation error squared* is

$$
\text{NEES} = e^\top P_3^{-1} e
$$

If the filter is honest, NEES follows a chi-square distribution with 3 degrees of freedom: its average is 3. One run is noisy, so the test averages NEES at each time step over \( M \) runs with different noise seeds, and checks how often the average falls inside a band. For \( M = 10 \) at the 99% level, that band is [1.38, 5.37].

```bash
python3 filters_on_log.py data/isaac_jetbot_run.csv data/isaac_jetbot_run.json --seeds 10
```

```text
planar EKF, manifest geometry, 10 runs: NEES mean 1.63 (3 is ideal), max 2.96, 71% inside [1.38, 5.37]; position RMSE 0.049 m, yaw RMSE 1.58 deg; rejected {'wheels': 51, 'gyro': 0, 'fix': 0}
```

How to read it:

* **Mean 1.63, below 3.** The actual errors are smaller than the filter claims: it is doubtful, not overconfident. That is the safe direction.
* **71% inside the band.** The rest falls below the band, never above it (the maximum, 2.96, is under 5.37). The filter overstates its doubt at times. It never claims more confidence than it has.
* **51 wheel updates refused.** Lesson 04 traced this to a wrong \( R \).

## 3. Why the blue line loses to the red one

Lesson 01's surprise, over ten noise seeds: the EKF's position error is 4.9 cm RMS and dead reckoning's is 1.0 cm. Three settings could cause it. The simulator lets you test each one in isolation. Save this as `lesson05.py` in the labs folder and run `python3 lesson05.py`:

```python
import math
from pathlib import Path
from statistics import fmean
from ekf_planar import PlanarEKF, PlanarParams, apply, default_p0, events_from_log, tuned
from sim_log import NoiseSpec, add_noise, read_log

log = read_log(Path("data/isaac_jetbot_run.csv"), Path("data/isaac_jetbot_run.json"))
known = default_p0()
for i in range(3):
    known[i][i] = 1e-6                                       # start known to 1 mm and 1 mrad
variants = {"EKF as configured": (PlanarParams(), None, True),
            "told its start": (PlanarParams(), known, True),
            "Q / 100": (tuned(PlanarParams(), sigma_a=0.05, sigma_alpha=0.1), None, True),
            "dead reckoning": (PlanarParams(), None, False)}
for name, (params, p0, use_fixes) in variants.items():
    rms = []
    for seed in range(1, 11):
        noisy = add_noise(log, NoiseSpec(), seed=seed)
        ekf, truth, sq, n = PlanarEKF(params, p0=p0), {r["t"]: r for r in noisy.rows}, 0.0, 0
        for event in events_from_log(noisy.rows, 0.0335, 0.1204):
            if event.kind != "fix" or use_fixes:
                apply(ekf, event)
            if event.kind == "gyro":
                row = truth[event.t]
                sq += (ekf.x[0] - row["gt_x"]) ** 2 + (ekf.x[1] - row["gt_y"]) ** 2
                n += 1
        rms.append(math.sqrt(sq / n))
    print(f"{name:18s} RMS {100 * fmean(rms):.1f} cm (seeds 1-10: {100 * min(rms):.1f} to {100 * max(rms):.1f})")
```

```text
EKF as configured  RMS 4.9 cm (seeds 1-10: 2.5 to 8.0)
told its start     RMS 1.0 cm (seeds 1-10: 0.3 to 3.0)
Q / 100            RMS 6.6 cm (seeds 1-10: 2.5 to 14.2)
dead reckoning     RMS 1.0 cm (seeds 1-10: 0.4 to 2.9)
```

| Suspect | Test | Result | Verdict |
|---|---|---|---|
| Process noise \( Q \) too large, so the filter trusts fixes too much | \( \sigma_a, \sigma_\alpha \) ten times smaller | 6.6 cm, worse | Not the cause |
| Initial covariance \( P_0 \) too large | Told the start to 1 mm and 1 mrad | 1.0 cm, equal to dead reckoning | **The cause** |
| Wheel \( R \) wrong for the Jetbot | Lesson 04's \( \sigma_\omega \) = 0.0197 | NEES 1.63 → 1.60; refused updates 51 → 2; error unchanged | A real flaw, not this one |

The mechanism is Lesson 04's first fix. A 10 cm starting doubt gives the first noisy fix half the weight, and the next ones a third and a quarter. So the filter trades its exact knowledge of the start for an average of a few 10 cm fixes, and averaging 20 fixes still leaves about 10/√20 ≈ 2 cm of error. Dead reckoning keeps the exact start, and slip-free wheels keep it within 1 cm for 21 s.

Smaller \( Q \) made things worse because it also makes the filter slower to follow the profile's real changes in speed and turn rate. Each tuning parameter moves several things at once, which is why you test one at a time against ground truth.

## 4. When do the fixes pay?

Not on this drive: 21 s, perfect wheels, and a known start. Change one of those and the picture flips:

* **Noisy wheels.** Encoders four times noisier than the filter assumes (`NoiseSpec(wheel_sigma=0.2)`, Lesson 02): EKF 8.9 cm, dead reckoning 26.7 cm, seed 1. Told its start, though, the EKF gets *21.6 cm*. A filter that believes noisy wheels (its \( R \) still says 0.05 rad/s) and its own start ignores the fixes that would rescue it. That is \( R \) wrong in the other direction.
* **Wheel slip.** In the main course's [slip case](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/Lecture-05.md#4-a-slipping-wheel) a wheel reads 40% fast for a second. The gate refuses those updates, and the fixes hold the position.
* **Long drives.** Dead reckoning's error grows without bound; with fixes, the error stays bounded.

## 5. Exercise

1. Run `filters_on_log.py` with `--seeds 20`, then state in one sentence whether the filter is honest.
2. Add a variant to `lesson05.py` with both the known start and the Jetbot's wheel \( \sigma_\omega \). Predict its RMS before you run it.
3. Set `NoiseSpec(fix_sigma=0.02)` in `add_noise` (fixes five times better), but leave the filter's `sigma_fix` at 0.10. Does the EKF beat dead reckoning now? Is the filter still honest?

**Deliverable:** a table of your variants with the mean RMS and the range over seeds, and a verdict on each with its evidence.

## Self-check

1. **NEES mean 1.63 with 3 expected. Overconfident or doubtful?** Doubtful: the actual errors are smaller than the filter claims.
2. **Why average NEES over runs instead of using one run?** One run's NEES is a single draw from chi-square(3), too noisy to judge. Averaging \( M \) runs narrows the distribution enough to test.
3. **Why does telling the filter its start fix the error, when `P0` is just a starting value?** Because the early gains depend on it. A large `P0` makes the first fixes count heavily, and their noise stays in the estimate for a long time.
4. **Which failure would you rather ship: NEES 1.6 or NEES 8?** NEES 1.6. A doubtful filter loses some accuracy. An overconfident one rejects good data and hands wrong certainty to whatever acts on it.

**Previous:** [Lesson 04](Lesson-04.md) · **Next:** [Lesson 06 — Which Way Is Down?](Lesson-06.md).
