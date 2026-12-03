# Kalman Filter Inside Isaac Sim — Hands-on Course

<div class="course-identity robotics" markdown="1">
<div class="course-identity__icon">KF</div>
<div markdown="1">
<p class="course-identity__eyebrow">Phase 5 · Robotics · Hands-on Course</p>
<p class="course-identity__title">Watch a Kalman filter work inside Isaac Sim. A Jetbot drives in a warehouse, and every line, dot and ring in the window is one part of the filter that you learn to explain, change and test.</p>
<p class="course-identity__meta">7 lessons · Isaac Sim 6.1 window (tested on an RTX 4060 8 GB) · every exercise also runs on a laptop CPU</p>
</div>
</div>

**Checked: December 3, 2026.** Executed on Isaac Sim 6.1.0 (source build 6.1.0-rc.26), Windows 11, RTX 4060 8 GB. Versions and APIs are pinned in the [Source Register](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/Sources.md) of the main course.

This is the hands-on companion to [Kalman Filters from Isaac Sim to Firmware](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/README.md). That course builds a robot estimator end to end, from sensor models to ESP32 firmware. This one takes a single run in the Isaac Sim window apart. Each lesson starts from something you can see, explains the filter mechanism behind it, and ends with a measurement you make yourself. The lessons use the main course's lab code; nothing here is a separate implementation.

![The Isaac Sim window during a replay lap: the Jetbot, its true path (green), dead reckoning (red), the EKF estimate (blue) with its 95% position ring, and the position fixes received so far (yellow)](images/window-follow-lap.jpg)

**Prerequisites:**

* Python, and the meaning of a mean, a standard deviation and a matrix product.
* Helpful, not required: lessons 1–6 of the beginner [Kalman filter series](../../../Phase%203%20-%20Artificial%20Intelligence/Track%20A%20-%20Hardware%20and%20Edge%20AI/4.%20Sensor%20Fusion/kalman-filter/README.md). This course explains predict and update from the window, but it does not derive the Kalman filter from probability.
* For the Isaac Sim parts: a workstation that meets [Isaac Sim's requirements](../Isaac%20Sim%20and%20Isaac%20Lab/Compatibility.md). Without one, every exercise runs on the recording that ships with the labs.

**Entry diagnostic:** say what a robot's wheel encoders measure and what they cannot tell you about where the robot is; say why averaging four independent readings of the same quantity halves their standard deviation; say what a 95% confidence ellipse means. If two of these are uncertain, read the beginner series' lessons 1–3 first. Answers: Lessons 02, 04 and 03.

---

## Setup

All commands run from the main course's labs folder:

```bash
cd "Phase 5 - Advanced Topics and Specialization/Track D - Robotics/Kalman Filters from Isaac Sim to Firmware/labs"
```

**With Isaac Sim 6.1.** Start the recorder with Isaac Sim's own Python, from the workstation's desktop (a window started over SSH is invisible):

```bash
<isaac-sim>/python.sh isaac_record.py --gui --out run1          # Linux; python.bat on Windows
<isaac-sim>/python.sh isaac_record.py --gui --assets-root /data/isaac-6.1 --out run1   # assets from a local mirror
```

The window opens after about a minute and loads the warehouse. The robot drives 21 s of simulated time with the camera following it. Then the view shows the whole path with the filter drawn over it, and the drive replays until you close the window. The run writes `run1.csv` and `run1.json`, a clean recording that the CPU tools below accept.

**CPU only.** The labs ship the recording that this course was measured on, `data/isaac_jetbot_run.csv` and `.json` (Isaac Sim 6.1, Jetbot, MD5 `e9b49ae0416036c0ecd5cbbcffc73a50`):

```bash
python3 filter_tracks.py data/isaac_jetbot_run.csv data/isaac_jetbot_run.json        # what the window draws
python3 filters_on_log.py data/isaac_jetbot_run.csv data/isaac_jetbot_run.json --seeds 10   # the full report
python3 filter_tracks.py --synthetic                                                   # no recording at all
```

The filters use only the Python standard library.

## What the window shows

| You see | It is | Lessons |
|---|---|---|
| The Jetbot | The physics truth: PhysX moves the robot; the recorder reads its pose every 5 ms | 01, 02 |
| Green line | The true path of the chassis | 02 |
| Yellow dots | Position fixes: the true position plus 10 cm of noise, once a second | 02, 04 |
| Red line | Dead reckoning: the filter with wheels and gyro only | 03 |
| Blue line | The EKF's estimate of the position | 03, 04 |
| Blue ring | The EKF's 95% position uncertainty: it should contain the robot 95% of the time | 03, 04, 05 |
| Console lines starting `GUI:` | The error of each track against the truth and the size of the ring | 01, 05 |

---

## Lesson map

<div class="lecture-map" markdown>

| # | Lesson | You will be able to |
|---|---|---|
| 01 | [What You Are Watching](Lesson-01.md) | Trace one run from physics to pixels and say which parts happen inside Isaac Sim and which after |
| 02 | [Truth and Sensors](Lesson-02.md) | Say what each sensor measures in the simulator, how its noise is made, and check it in the recording |
| 03 | [Predict: Driving Blind](Lesson-03.md) | Explain the state, the motion model and why the ring grows between fixes |
| 04 | [Update: A Measurement Arrives](Lesson-04.md) | Compute the gain at the first fix by hand, explain every jump of the blue line, and read the gate |
| 05 | [Is the Filter Honest?](Lesson-05.md) | Measure consistency with NEES and diagnose wrong P0, Q and R from the numbers |
| 06 | [Which Way Is Down?](Lesson-06.md) | Explain how the attitude filter uses gravity and why a driving robot fools it |
| 07 | [Experiments and Capstone](Lesson-07.md) | Predict, run and explain your own filter experiment in the window and on the CPU |

</div>

## Measured here

Every number in the lessons was produced by a command in the lesson, on the shipped recording (noise seed 1 unless a range of seeds is stated):

| Quantity | Value | Command |
|---|---|---|
| Position RMS error, seed 1 | dead reckoning 0.8 cm; EKF 2.5 cm; EKF told its start 0.7 cm | `filter_tracks.py` |
| Position RMS error, seeds 1–10 | EKF 4.9 cm (2.5–8.0); dead reckoning 1.0 cm (0.4–2.9); told its start 1.0 cm | Lesson 05 |
| 95% ring, longest radius | 24.5 cm at the start; 17.3 cm after the first fix; 10.1 cm at the end | `filter_tracks.py` |
| Gain at fixes 1, 2, 3 and late | 0.50, 0.33, 0.25; about 0.17–0.19 | Lesson 04 |
| Gyro bias learned (truth 0.0100 rad/s) | 0.0065 ± 0.0021 at 1 s; 0.0098 ± 0.0007 at 10 s; 0.0104 ± 0.0005 at 20 s | Lesson 04 |
| NEES, 10 seeds | mean 1.63, max 2.96, 71% inside [1.38, 5.37] | `filters_on_log.py --seeds 10` |
| Wheel updates rejected by the gate, 10 seeds | 51 with the default wheel noise; 2 with the noise for the Jetbot's track | Lesson 04 |
| Attitude filter tilt error, 3 runs | 4.9–5.2 mrad as is; 0.84–0.98 mrad with the robot's own acceleration removed | `filters_on_log.py` |

**Executed, not run in CI:** the Isaac Sim window, on the machine named above. **Tested in CI:** the filters and `filter_tracks.py` (47 tests in the main course's labs).
