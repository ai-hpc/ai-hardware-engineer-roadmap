# Lesson 01 — What You Are Watching

Trace one run of the Isaac Sim window from the physics engine to the pixels, and learn which parts happen inside the simulator and which happen after it.

**Effort:** 45 minutes. **Hardware:** an Isaac Sim 6.1 workstation, or any laptop (CPU fallback below).

## 1. One run, end to end

Start the recorder with `--gui` (see the [course setup](README.md#setup)). Over the next few minutes the window goes through six stages:

1. **Isaac Sim starts and loads the scene.** The warehouse is scenery only: before the simulation starts, the recorder strips the physics from every file the warehouse is made of, so PhysX never sees a shelf or a wall. The robot drives on an invisible flat ground plane.
2. **The drive.** The Jetbot follows a fixed 21 s profile: stand still, drive straight, arc left, spin in place, arc right, drive straight, stop. Each wheel gets a velocity command through a 0.3 s lag, like a real motor controller.
3. **The recording.** PhysX steps every 5 ms. After each step the recorder reads the true chassis pose and the ideal sensors, giving 4200 rows of truth and sensor data. The camera follows the robot while it drives.
4. **The log.** When the drive ends, the recorder checks the data (the robot was upright, the gyro agrees with the true attitude, and more) and writes `run1.csv` and `run1.json`.
5. **The filter.** A seeded noisy copy of the log is made, with 1 Hz position fixes added. The planar EKF of the main course then runs on it three ways: as configured, told its exact start, and without the fixes. The window draws the result.
6. **The replays.** Until you close the window, the robot drives the same commands again, lap after lap, and the filter is redrawn as it was at each moment. Odd laps follow the robot; even laps show the whole path.

```mermaid
flowchart LR
    Physics["PhysX, 5 ms steps<br/>Jetbot in the warehouse"] --> Truth["Truth<br/>chassis pose"]
    Physics --> Sensors["Ideal sensors<br/>IMU, wheel angles"]
    Truth --> Log[("Clean log<br/>CSV + manifest")]
    Sensors --> Log
    Log --> Noise["add_noise, seeded<br/>+ 1 Hz position fixes"]
    Noise --> EKF["Planar EKF"]
    Noise --> DR["Dead reckoning<br/>(no fixes)"]
    EKF --> Window["Window overlay<br/>and replays"]
    DR --> Window
    Truth --> Window
```

## 2. Inside the simulator, and after it

The filter does not run inside PhysX. It runs in Python on the recorded log, after the drive, and the window draws it in step with the replayed robot. There are three reasons for this split:

* **One recording, many experiments.** Physics is the expensive part. One recording yields any number of noisy copies, one per noise seed. Lesson 05 needs ten of them to judge the filter.
* **Noise you can name.** The simulator's sensors are perfect. The noise is added afterwards from a written specification (`sim_log.NoiseSpec`), with a seed, so anyone can reproduce your result exactly.
* **The same filter as the hardware.** The filter code never imports Isaac Sim. The C version of the same filter runs on an ESP32 and a Jetson in the main course (Lectures 09–11).

Does a filter computed after the drive show what a live filter would do? Yes. A Kalman filter is *causal*: its estimate at time \( t \) uses only the measurements up to \( t \). Redrawing it "as it was at \( t \)" during a replay is exactly what an onboard filter would have shown at that moment.

## 3. Reading the window

![The window after the drive: the warehouse racks, the whole true path (green), dead reckoning (red), the EKF (blue) and the 20 position fixes (yellow)](images/window-after-drive.jpg)

| Element | Meaning |
|---|---|
| Green line | Where the robot really went (the chassis position from PhysX) |
| Yellow dots | Position fixes, like a GNSS or a camera system would give: the true position plus 10 cm of noise per axis, once a second |
| Red line | Dead reckoning: the same filter fed only the wheels and the gyro |
| Blue line | The EKF's position estimate, using everything |
| Blue ring | The EKF's own 95% uncertainty about its position |

During a replay, watch the blue ring:

* **Between fixes** the ring grows slowly: driving on wheels and gyro alone, the filter becomes less sure. That is the *predict* step, Lesson 03.
* **At each yellow dot** the blue line jumps toward the dot and the ring shrinks: a measurement arrived. That is the *update* step, Lesson 04.

The red line hugs the green one closely on this drive. It tracks the truth better than the blue line does. That surprise is Lesson 05.

## 4. Run it

In the window, or on the shipped recording without Isaac Sim:

```bash
python3 filter_tracks.py data/isaac_jetbot_run.csv data/isaac_jetbot_run.json
```

Both print the same lines (the window prefixes them with `GUI:`). Measured:

```text
noise seed 1, fixes at 1 Hz, EKF P0 sigma 0.1 (m and rad); 20 fixes
RMS position error against the truth: dead reckoning 0.8 cm, EKF 2.5 cm, EKF told its start (1 mm, 1 mrad) 0.7 cm
EKF 95% position ellipse, longest radius: 24.5 cm at the start, 24.5 cm just before the first fix (t = 1.00 s), 17.3 cm just after it, 10.1 cm at the end
```

Line 2 compares three filters on the same data. Line 3 tracks the blue ring. By the end of the course you will be able to explain every number on these lines.

## 5. Exercise

1. Run the window (or `filter_tracks.py`). During a replay lap that follows the robot, find the moment of the first fix (t = 1 s, while the robot still stands still). Describe what the blue dot and the ring do.
2. Count the yellow dots after the drive. Explain the number from the fix rate and the length of the drive. (Fixes start one period after the first sample.)
3. Name the stage in which noise enters the data. Then name the stage where you would change the noise to test a worse sensor without running PhysX again.

**Deliverable:** three short answers and a screenshot of the window during a replay.

## Self-check

1. **Is the blue line computed while PhysX runs?** No. It is computed from the log after the drive and redrawn in step with the replay. Because the filter is causal, the picture at time \( t \) is what an onboard filter would have shown at \( t \).
2. **Why can the same recording give a different blue line?** Each noise seed makes a different noisy copy. The truth is the same, but the measurements, and so the estimate, differ.
3. **Why are the shelves not obstacles?** The recorder removes the warehouse's physics before the simulation starts, so the recording is identical with or without the scenery. Lesson 02 shows how that is checked.
4. **Why 20 fixes in 21 s?** The first fix comes one second after the first sample, then one per second until t = 21 s.

**Next:** [Lesson 02 — Truth and Sensors](Lesson-02.md).
