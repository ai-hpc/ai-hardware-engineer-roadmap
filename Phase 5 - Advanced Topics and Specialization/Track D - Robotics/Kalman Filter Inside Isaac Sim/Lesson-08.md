# Lesson 08 — The Camera as a Sensor

Part B gives the filter a sensor that sees. The Jetbot carries a camera on its body. This lesson records what that camera sees during the drive, finds six marker boards in the pictures, and turns each sighting into a range and a bearing that you check against the truth.

**Effort:** 2 hours. **Hardware:** any laptop; Isaac Sim for section 1. **Code:** [`isaac_record.py`](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/labs/isaac_record.py) `--camera`, [`visual_fixes.py`](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/labs/visual_fixes.py) (needs OpenCV), [`landmarks.py`](../Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/labs/landmarks.py) (standard library). **Data:** `data/isaac_jetbot_run.camera.json` and `data/isaac_jetbot_run.landmarks.csv`, recorded on the same drive as Part A.

## 1. Record the drive with the camera

```bash
<isaac-sim>/python.sh isaac_record.py --camera --out run1          # no window needed
<isaac-sim>/python.sh isaac_record.py --gui --camera --out run1    # the window, with camera fixes (Lesson 09)
```

`--camera` adds four things to the recording:

* six marker boards around the drive, plain textured squares with no physics;
* a picture from the Jetbot's own camera every 0.1 s of the drive: 210 JPEG frames in `run1_camera/`;
* `run1.camera.json`: the camera's intrinsics, where it sits on the chassis, the board map, and the true camera pose for every frame;
* `run1.landmarks.csv`: what `visual_fixes.py` found in the frames, one row per marker sighting.

The sensor log does not change. A drive with the camera writes the same `run1.csv`, byte for byte (MD5 `e9b49ae0…`), as a drive without it. The boards have no physics, and a capture only renders: it does not advance the simulation. The shipped camera files come from such a run. The 22 MB of frames are not shipped; the two pictures below are.

## 2. The camera in numbers

The Jetbot's camera is a USD camera prim, `chassis/rgb_camera/jetbot_camera`. `camera.json` records what the filter needs to know about it:

| Property | Value | Where it comes from |
|---|---|---|
| Model | Pinhole, no lens distortion | the USD camera |
| Image | 1280 × 720 px, 10 frames per second | the recorder's render product |
| Focal length in pixels | \( f_x = f_y = 1280 \times 0.75 / 2.35 = 408.5 \) | focal length 0.75 over horizontal aperture 2.35 |
| Principal point | \( (c_x, c_y) = (640, 360) \) | the image centre |
| Field of view | 115° wide, 83° tall | \( 2\arctan(640/408.5) \) and \( 2\arctan(360/408.5) \) |
| Mount | 6.9 cm ahead of the chassis origin, 5.9 cm above it, pitched 20° down | `camera_in_chassis` |
| Lens height | 9.2 cm above the floor | the chassis origin is 3.4 cm up |

The 20° pitch puts the horizon at row \( v = 360 - 408.5 \tan 20^\circ = 211 \), and that is where it sits in the recorded frames. The view reaches from about 21° above the horizon to 61° below it, so the boards stand low, their centres 30 cm above the floor. The black band along the bottom of every frame is the Jetbot's own chassis.

## 3. The boards

| Board | Position (m) | Faces |
|---|---|---|
| 0 | (3.56, 1.26) | −x (180°) |
| 1 | (3.41, 3.32) | −140° |
| 2 | (1.41, 3.82) | −100° |
| 3 | (−0.95, 2.40) | +x (0°), on the rack |
| 4 | (−0.95, 4.00) | +x (0°), on the rack |
| 5 | (2.56, 4.03) | −120° |

Each board is 40 cm square: a 26.7 cm ArUco marker from the 4×4_50 dictionary inside a white margin. The marker's pattern encodes its ID, so the filter never has to guess which landmark it is looking at. This step, deciding which known landmark a measurement belongs to, is called *data association*; here the ID settles it. In real deployments it is often the hardest part, and Lesson 10 lists what to do without IDs.

The positions were chosen offline from the drive's path. Every frame of the drive has at least one usable board in it, and 203 of the 210 frames have two or more. The 7 frames with one board are at 4.7–5.3 s, while board 1 leaves the picture.

## 4. From pixels to a range and a bearing

For each frame, `visual_fixes.py`:

1. finds the markers and their four corners (`cv2.aruco`, with AprilTag corner refinement);
2. solves for each marker's position in the camera frame from its four corners and its known size (`cv2.solvePnP` with `SOLVEPNP_IPPE_SQUARE`, the solver for a flat square);
3. moves that position into the chassis frame with `camera_in_chassis`;
4. reports the **range** \( r \), the horizontal distance from the camera to the board's centre, and the **bearing** \( \beta \), the angle to the board measured counterclockwise from the robot's heading. Both are measured from the camera's position on the chassis, not from the chassis origin. The height is dropped: the planar filter has no use for it.

Each CSV row also carries the true range and bearing, computed from the camera's recorded pose, the same way the sensor log carries `gt_` columns. That lets you measure the camera's error before you choose the filter's \( R \).

**Timing matters.** A frame must show the robot where the log says it was at that instant. Read after a plain app update, Replicator's image annotator returns the *previous* capture. On the 4060 test machine that put the markers 30 px away from where the recorded pose projects them. The recorder therefore waits for each render with `rep.orchestrator.step(delta_time=0.0, pause_timeline=False)`, which renders without advancing the simulation. After that change the markers landed within 1.2 px (median) of where the pose projects them.

## 5. How good is a camera fix?

```bash
python3 landmarks.py data/isaac_jetbot_run.landmarks.csv data/isaac_jetbot_run.camera.json
```

```text
567 detections in 210 frames (2.70 per frame), markers [0, 1, 2, 3, 4, 5], 22-133 px across, 1.24-4.71 m away
bearing error: mean +0.07 mrad, RMS 0.24 mrad
range error: mean +2.73 cm, RMS 3.89 cm (1.10% of the range, RMS)
13 more cut by the image edge, not used: bearing error RMS 0.56 mrad, range error RMS 4.6 cm
```

* **The bearing is excellent.** 0.24 mrad is 0.014°, about a tenth of a pixel at the image centre. Fitting four corners of a marker 22–133 px across locates its centre far more precisely than one pixel. At 3 m, 0.24 mrad is 0.7 mm sideways.
* **The range is worse and biased.** The range comes from the marker's apparent size. For a 30 px marker, a size error of 0.3 px is already 1% of the range. The ranges also come out 2.7 cm long on average.
* **Compare Part A's position fixes:** 10 cm of noise on each axis, once a second. The camera's sightings are two orders of magnitude more precise, and there are 27 of them a second.

The corner refinement makes most of that difference. Measured on the same frames with `visual_fixes.py --no-refine`:

| Corners | Bearing error: mean, RMS | Range error: mean, RMS |
|---|---|---|
| AprilTag refinement (default) | +0.07, 0.24 mrad | +2.73 cm, 3.89 cm (1.10%) |
| Plain ArUco corners (`--no-refine`) | +0.77, 0.93 mrad | +8.97 cm, 10.68 cm (3.01%) |

Plain corners sit about half a pixel inside the black square. The marker looks smaller, so it seems farther away.

![A Jetbot camera frame at t = 12.3 s: boards 3 and 2 outlined in green with their measured range and bearing; board 4, farther away near the middle, is in view but was not found in this frame; the black band at the bottom is the robot's chassis](images/camera-frame-boards.jpg)

![A Jetbot camera frame at t = 5.1 s: board 0 outlined in green; board 1 at the left edge outlined in red because the image edge cuts its white border](images/camera-frame-edge.jpg)

The second picture shows the one detection rule that is not about the marker itself. At t = 5.1 s, board 1 sits at the left edge of the picture and the edge cuts off its white margin. The refinement needs that margin, and without it this sighting is 14.4 cm short (4.02 m against a true 4.16 m) and 1.88 mrad off in bearing. `visual_fixes.py` keeps such sightings in the CSV but marks them `cut = 1`, and the filter leaves them out. Lesson 10 shows what a single one of them does to the filter.

## Exercises

1. **Pixels to angles.** How many milliradians of bearing does one pixel represent at the image centre, and at column \( u = 40 \), near the left edge? Explain the difference.
2. **Per board.** Load `data/isaac_jetbot_run.landmarks.csv` with `csv.DictReader` and compute the bearing and range error per board and per range bin (under 2 m, 2–3.5 m, over 3.5 m). Which grows faster with range? Does that match `landmarks.sigma_range`?
3. **With Isaac Sim.** Record your own run with `--camera`. Then run `visual_fixes.py run1.camera.json --no-refine --out run1.raw.csv` and compare the two CSVs with `landmarks.py`.

## Self-check

1. **Why does a sighting of marker 3 always belong to board 3?** The ID is encoded in the marker's pattern, and the board map lists one board per ID. Data association is settled before the filter sees the measurement.
2. **Why is the range less precise than the bearing?** The bearing comes from where the marker's centre is, located from all four corners. The range comes from how big the marker looks, and a fraction of a pixel is a large fraction of a small marker's size.
3. **Why can the camera be added without changing the recording?** The boards have no physics and a capture only renders. The simulation steps exactly as before, and the CSV is identical byte for byte.
4. **The robot spins at 0.48 rad/s. What would a frame that is one capture late do to the bearings?** The previous capture is 0.1 s older: 0.48 × 0.1 = 48 mrad of bearing error, 200 times the camera's noise.
5. **Answer to exercise 1.** At the centre, \( 1/408.5 \) rad = 2.45 mrad per pixel. At \( u = 40 \) the bearing is \( \arctan((u - 640)/408.5) \), whose slope is \( 408.5/(408.5^2 + 600^2) \) = 0.78 mrad per pixel. A pinhole camera stretches the edges of a wide view, so each pixel there covers a smaller angle.

**Previous:** [Lesson 07](Lesson-07.md) · **Next:** [Lesson 09 — Camera Fixes in the EKF](Lesson-09.md)
