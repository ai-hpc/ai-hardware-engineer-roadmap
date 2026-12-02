# Lecture 11 — Jetson Orin Nano 8GB: Real-Time Linux, ROS 2 and the Isaac Bridge

Run the same filter core on a Jetson Orin Nano 8GB as a fixed-period Linux process and as a ROS 2 node fed live by Isaac Sim, and measure what decides its timing: the scheduler, not the arithmetic.

**Prerequisites:** [Lecture 09](Lecture-09.md), [Lecture 10](Lecture-10.md); [Orin Nano real-time Linux](../../../Phase%204%20-%20Track%20B%20-%20Nvidia%20Jetson/1.%20Nvidia%20Jetson%20Platform/Orin-Nano-RT-Linux-Deep-Dive/Guide.md); [Isaac course, Lecture 08](../Isaac%20Sim%20and%20Isaac%20Lab/Lecture-08.md) (ROS 2 bridge and clocks). **Effort:** reading 2 hours, exercise 4–6 hours with hardware. **Hardware:** Jetson Orin Nano 8GB developer kit; an Isaac Sim workstation for the live bridge; a PC for the CPU fallback. **Roles:** robotics software engineer (ROS 2), embedded Linux engineer, state-estimation engineer.

**Misconception this lecture corrects:** "the Jetson is so much faster than the ESP32 that timing is not a concern." The filter step takes microseconds on either. On a general-purpose Linux system the wake-up latency of an ordinary process can be milliseconds, which is a whole 200 Hz period. Speed and determinism are different properties.

## 1. Choose the software stack deliberately

Use the roadmap's [Jetson compatibility record](../../../Phase%204%20-%20Track%20B%20-%20Nvidia%20Jetson/Compatibility.md). As checked there on October 18, 2026, **JetPack 7.2.1** (Jetson Linux 39.2.1, Ubuntu 24.04, kernel 6.8) is the current release for Orin, so **ROS 2 Jazzy** installs natively from Ubuntu 24.04 packages. NVIDIA's download page now also lists Jetson Linux 39.2.2 / JetPack 7.2.2 ([Sources](Sources.md)); record the exact version you flash. An existing JetPack 6.2.x system (Ubuntu 22.04) pairs with Humble instead. The Orin Nano 8GB has a 6-core Arm Cortex-A78AE CPU (1.7 GHz in the "Super" configuration) and 8 GB of LPDDR5 shared with the GPU; the filter needs none of the GPU.

## 2. A fixed-period loop and what it measures

[`host/kf_rt_linux.c`](labs/firmware/host/kf_rt_linux.c) runs one planar-EKF step per period on a synthetic sensor stream:

* it sleeps with `clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, …)` to an absolute deadline, so the period does not drift with the work;
* it allocates every buffer before the loop and calls `mlockall` so that no page fault lands inside it;
* it requests `SCHED_FIFO`. Without the privilege the loop still runs, and the JSON summary says `SCHED_OTHER` together with the error, so a non-real-time result can never be mistaken for a real-time one;
* it reports wake-up latency (actual wake time minus deadline) and execution-time percentiles, overruns, and the final bias estimate as a sanity check.

**Tested here** (build and run; the CI test runs 300 short periods and checks only that the summary is well formed and the estimator converged, never a jitter threshold):

```bash
cd "$KF_COURSE/labs/firmware"
cc -std=c11 -O2 -Wall -Wextra -Werror -Wdouble-promotion -Ikf_core kf_core/kf_core.c host/kf_rt_linux.c -o kf_rt -lm
./kf_rt --period-us 5000 --iterations 2000
```

**Measured here, as an illustration of the failure mode, not a Jetson result:** a 4-vCPU virtual machine (AMD EPYC 9354P host) at a load average of about 16, unprivileged and therefore `SCHED_OTHER`:

| Metric | p50 | p99 | max |
|---|---|---|---|
| Execution time of one filter step | 3.1 µs | 5.2 µs | 342 µs |
| Wake-up latency | 76 µs | 5,748 µs | 14,004 µs |
| Overruns (latency + execution > 5 ms) | 26 of 2,000 periods | | |

The arithmetic used about 0.06% of the period. The scheduler, at the 99th percentile, used more than all of it. Now repeat on the Jetson and fill the table below. The [real-time Linux course](../../../Phase%204%20-%20Track%20B%20-%20Nvidia%20Jetson/1.%20Nvidia%20Jetson%20Platform/Orin-Nano-RT-Linux-Deep-Dive/Guide.md) covers the kernel options; this lecture needs only the measurements:

| Configuration on the Orin Nano | Latency p50 / p99 / max | Overruns |
|---|---|---|
| `SCHED_OTHER`, idle | | |
| `SCHED_OTHER`, under `stress-ng --cpu 6` | | |
| `SCHED_FIFO` 80 (via `sudo` or `CAP_SYS_NICE`), under the same load | | |
| `SCHED_FIFO` on an isolated core (`taskset`, `isolcpus` or a cpuset) | | |
| PREEMPT_RT kernel, if your BSP provides one, same load | | |

Report the kernel version, the power mode (`nvpmodel -q`) and whether clocks were locked (`jetson_clocks`) for every row. Unlocked frequency scaling changes execution time, and that change is part of the result.

## 3. Where the sensor data comes from

| Source | Path into the Jetson | Clock | Course material |
|---|---|---|---|
| IMU on the 40-pin header | Linux I²C (`/dev/i2c-N`, `ioctl(I2C_RDWR)`) | Jetson `CLOCK_MONOTONIC`, read time | [GPIO, SPI, I²C and CAN on the Orin Nano](../../../Phase%204%20-%20Track%20B%20-%20Nvidia%20Jetson/1.%20Nvidia%20Jetson%20Platform/Orin-Nano-GPIO-SPI-I2C-CAN/Guide.md) |
| ESP32 as a sensor hub | UART, `$KF` IMU frames stamped by the ESP32 | ESP32 `esp_timer`, mapped with offset and drift (Lecture 08) | Lecture 10 firmware, frames in the reverse direction |
| Isaac Sim, live | ROS 2 topics over the network | simulation time via `/clock` | Section 4 |

The sensor-hub design is common in robots: the microcontroller samples deterministically and stamps at the data-ready interrupt; Linux does the heavier fusion and planning. It moves the hard timing to the part that is good at it.

## 4. The ROS 2 node and the live Isaac bridge

[`jetson_ros2/src/kf_node.cpp`](labs/firmware/jetson_ros2/src/kf_node.cpp) wraps the same C core. It subscribes to `imu` (sensor_msgs/Imu), `joint_states` (wheel velocities) and `fix` (geometry_msgs/PointStamped), and publishes `kf/odom` (nav_msgs/Odometry with the filter's covariance) and `wheel_odom` (the wheel twist, so a second filter can consume the same information). It predicts between message header stamps, so it runs on simulation time when started with `use_sim_time:=true`. It drops and counts messages older than the last processed stamp: a growing counter means you need the replay of Lecture 08. Isaac Sim data is ideal, so the node can add seeded noise (`inject_gyro_noise_std`, `inject_wheel_noise_std`).

**Upstream documented, not built here** (ROS 2 Jazzy on the Jetson):

```bash
KF_CORE="$(realpath "$KF_COURSE/labs/firmware/kf_core")"          # resolve before changing directory
mkdir -p ~/kf_ws/src && cp -r "$KF_COURSE/labs/firmware/jetson_ros2" ~/kf_ws/src/kf_planar_ros
cd ~/kf_ws && colcon build --packages-select kf_planar_ros --cmake-args -DKF_CORE_DIR="$KF_CORE"
source install/setup.bash
ros2 run kf_planar_ros kf_node --ros-args -p use_sim_time:=true -p inject_gyro_noise_std:=0.0024
```

On the Isaac Sim workstation, publish `/clock`, the IMU and the joint states with the ROS 2 bridge (Isaac course, Lecture 08, which lists the node types and the 6.x changes), on the same `ROS_DOMAIN_ID` and network as the Jetson. Follow that lecture's clock rules: stamp everything from simulation time, and use system-time stamps only when you measure transport latency between two machines whose clocks you have synchronized.

## 5. A baseline to beat: `robot_localization`

`robot_localization` is the standard ROS 2 EKF/UKF package, maintained for Jazzy. [`config/robot_localization_ekf.yaml`](labs/firmware/jetson_ros2/config/robot_localization_ekf.yaml) configures its `ekf_node` in 2-D mode with the same information: forward speed and yaw rate from `wheel_odom`, and yaw rate from `imu`. Record both filters' outputs and Isaac Sim's ground-truth odometry in one bag, then compare:

| Metric | This course's node | `robot_localization` |
|---|---|---|
| Position RMSE against Isaac ground truth | | |
| NEES on \( [p_x, p_y, \theta] \) over seeded runs (Lecture 07) | | |
| Bias estimate after 60 s | | (no bias state: describe its behavior) |
| CPU time per message (`pidstat`), latency from IMU stamp to output | | |

Expect differences for structural reasons. `robot_localization` estimates a 15-state omnidirectional model with no gyro-bias state, and its process noise is a tuned matrix. Explain each difference with the models, not with "ours is better".

## 6. The firmware option on the Jetson itself

The Orin module also contains the **Sensor Processing Engine** (SPE), a Cortex-R5 running FreeRTOS from NVIDIA's Firmware Support Package. It is the Jetson's own place for deterministic sensor work, and the portable C core is the kind of code that runs there. The roadmap's [FSP course](../../../Phase%204%20-%20Track%20B%20-%20Nvidia%20Jetson/4.%20FSP%20%28Firmware%20Support%20Package%29%20Customization/Guide.md) documents the R35/R36 SPE flow and notes that an R39 (JetPack 7.2) SPE guide had not been confirmed at its review. Confirm vendor support for your BSP before planning on it.

## 7. Exercise

**Exercise / pseudocode** (Jetson; CPU fallback given):

1. **Worked example.** Build and run `kf_rt` on your PC and then on the Jetson. Fill the Section 2 table, at least the first three rows.
2. **Guided variation.** Run the ROS 2 node against a bag recorded from Isaac Sim (or the synthetic log published by a small rclpy script). Make the stale-message counter rise on purpose by delaying one topic, then fix it with a time-ordered buffer.
3. **Independent transfer.** Run the live loop: Isaac Sim on the workstation, both filters on the Jetson, and the comparison table of Section 5. **CPU fallback:** run `kf_rt` with and without background load on your PC and compare `SCHED_OTHER` with `SCHED_FIFO` (`sudo`); state which Jetson numbers remain unmeasured.

**Deliverable:** `jetson_report.md` with the latency table, the JetPack, kernel and power-mode record, the stale-message experiment and the `robot_localization` comparison. **Acceptance:** no latency number without its scheduling policy and load; the comparison explains every large difference with a model difference.

## Failure clinic and self-check

**Failure clinic:** the loop uses `usleep(5000)` and runs at 190 Hz with jitter. The `SCHED_FIFO` request fails silently in a container without the capability, and the report claims real-time numbers. `use_sim_time` is set on one node and not on the other, and TF lookups fail. A 2-ms clock offset between two machines is reported as transport latency.

1. **Execution takes 3 µs and the p99 latency is 5.7 ms. Which do you optimize?** The scheduling: priority, isolation, a real-time kernel. The arithmetic is already 0.06% of the period.
2. **Why allocate before the loop and call `mlockall`?** A page fault or allocator lock inside the loop is an unbounded delay.
3. **Why does the ROS 2 node predict between header stamps rather than on a timer?** The stamps carry the data's time; a timer would mix the Jetson's clock with simulation time.
4. **When does an ESP32 sensor hub beat reading the IMU directly from Linux?** When the sample timing must be deterministic and the Linux side cannot guarantee microsecond wake-ups.

[Previous: ESP32 firmware](Lecture-10.md) · [Course index](README.md) · [Next: capstone](Lecture-12.md)
