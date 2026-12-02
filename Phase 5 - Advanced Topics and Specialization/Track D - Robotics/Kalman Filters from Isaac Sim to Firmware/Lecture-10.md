# Lecture 10 — ESP32 Firmware: Fixed-Rate Loops, I²C Sensors and Hardware-in-the-Loop

Run the attitude filter at 200 Hz on an ESP32-S3 with a real IMU, measure cycles, jitter and missed periods, and run the planar filter in hardware-in-the-loop against replayed Isaac Sim logs.

**Prerequisites:** [Lecture 09](Lecture-09.md); the [Espressif track](../../../Phase%202%20-%20Embedded%20Systems/2.%20Embedded%20Software/Espressif/Guide.md) (ESP-IDF builds, FreeRTOS tasks). **Effort:** reading 2 hours, exercise 4–6 hours with hardware. **Hardware:** ESP32-S3 DevKit, an MPU-6050 breakout (or another 6-axis IMU), a 3.3 V USB-UART adapter for HIL. **Roles:** embedded firmware engineer, robotics hardware engineer.

**Misconception this lecture corrects:** "a 200 Hz loop is `while (1) { read(); filter(); vTaskDelay(5 ms); }`." With ESP-IDF's default 100 Hz FreeRTOS tick, a 5 ms delay is rounded to a tick. Every delay adds to the previous period's execution time, so the period drifts with the work and with every interrupt. A fixed-rate loop needs an absolute time source, a way to notice missed periods, and a time stamp tied to the sample.

**Status in this repository:** the firmware in [`labs/firmware/esp32_kf/`](labs/firmware/esp32_kf/main/app_main.c) is written against ESP-IDF 6.x APIs and has **not been built or flashed here**: the review machine has no ESP-IDF toolchain. Its filter core is the C code that Lecture 09 tests on the host. Treat every command below as upstream documented until you have run it.

## 1. The target

The ESP32-S3 has two Xtensa LX7 cores at up to 240 MHz, 512 KB of internal SRAM and a **single-precision** floating-point unit; modules add flash and optional PSRAM. Two consequences for this filter:

* float32 is the native type, and `-Wdouble-promotion` (set in the component's CMake file) keeps doubles out of the inner loop.
* The RISC-V ESP32-C3 and ESP32-C6 have no FPU, so the same code runs with software floating point at a fraction of the speed. Choose the S3 (or the FPU-equipped ESP32-P4) for float-heavy firmware, or measure before committing to a C-series part.

ESP-IDF 6.0 was released in March 2026, and the stable documentation pointed to 6.1 when this roadmap's Espressif material was reviewed (see [Sources](Sources.md)). The project uses the `i2c_master` driver (introduced in 5.2) and the per-driver component names `esp_driver_i2c` and `esp_driver_uart` (5.3 and later).

## 2. Firmware structure

```text
esp_timer (periodic, 5 ms, ESP_TIMER_TASK dispatch)        core 0, esp_timer task
   └─ on_tick(): xTaskNotifyGive(kf_task)
kf_task (priority 10, pinned to core 1)                     core 1
   ├─ ticks = ulTaskNotifyTake(pdTRUE, 50 ms)  → ticks > 1 means missed periods: count them
   ├─ mpu6050_read(): one 14-byte burst over I²C (accel, temp, gyro from the same sample)
   ├─ t = esp_timer_get_time() → dt from the previous read
   ├─ kf_att_predict(gyro, dt); kf_att_update_accel(acc)   (cycle-counted)
   └─ once per second: roll, pitch, bias, cycles avg/max, jitter max, overruns, errors, rejections
```

Why each choice:

* **`esp_timer` instead of `vTaskDelay`.** The high-resolution timer fires on an absolute 5 ms schedule independent of the tick rate, so the work never shifts the period.
* **Task notification, not work in the callback.** The `esp_timer` task runs every timer callback in the system. A blocking I²C read there would delay all of them. With `ESP_TIMER_TASK` dispatch the callback runs in a task, so it uses `xTaskNotifyGive`, not the `FromISR` variant.
* **`ulTaskNotifyTake(pdTRUE, …)` returns how many ticks accumulated.** More than one means the task missed periods. That count is the overrun metric.
* **Core 1.** Wi-Fi, Bluetooth and the `esp_timer` task default to core 0. Pinning the filter task to core 1 keeps radio bursts off its timeline.
* **One burst read.** Reading 14 bytes from `ACCEL_XOUT_H` in one transaction gives accelerometer and gyro values from the same internal sample. At 400 kHz the transfer is roughly 17 bytes of 9 bits each, about 0.4 ms of a 5 ms period, and it blocks the task. If you need the time, use an SPI IMU or read with DMA.
* **Stamp at the read.** The better design wires the IMU's data-ready pin to a GPIO interrupt and stamps there, so the stamp follows the sensor's own clock rather than the MCU timer. The two clocks drift by parts per million, which on a long run shows up as an MCU timer period that slowly slides against the sensor's sample period.

The sensor driver [`mpu6050.c`](labs/firmware/esp32_kf/main/mpu6050.c) selects ±2 g, ±250 °/s, the 44 Hz low-pass filter and a 200 Hz output rate, and converts to m/s² and rad/s. The MPU-6050 is an old part, and many breakout boards sold under that name carry a different chip: the driver prints a warning when `WHO_AM_I` is not 0x68. For a product, choose a current part (for example an SPI gyro-accelerometer with a FIFO) and keep this driver's structure.

## 3. Build, flash and read the numbers

**Upstream documented, not run here** (ESP-IDF 6.x, from `labs/firmware/esp32_kf`):

```bash
idf.py set-target esp32s3
idf.py menuconfig        # "Kalman filter firmware": input source, I2C pins, HIL UART pins and baud
idf.py build flash monitor
```

Record the once-per-second line for a still board and for a board you tilt by hand. Fill this table with your numbers; do not copy expected values into it:

| Quantity | Still | Tilting | Comment |
|---|---|---|---|
| Filter cycles, average / max | | | at 240 MHz, cycles / 240 = µs |
| Period jitter, max (µs) | | | read-to-read interval minus 5,000 µs |
| Overruns per minute | | | from `ulTaskNotifyTake` counts |
| I²C read errors per minute | | | |
| Rejected accelerometer updates per minute | | | 0.1% of 200 Hz is about 12 per minute even when nothing is wrong |
| Gyro bias after 60 s (rad/s) | | | compare with the Allan-variance estimate of Lecture 02 |

Then add load: enable Wi-Fi and start a scan, or run a busy task on core 0 and then on core 1. Report which change moves the jitter. Lecture 09's operation count predicts a filter step of a few thousand operations. If your measured cycles are far above a few microseconds' worth, look for software double precision, flash-cache misses or a debug build.

## 4. Hardware-in-the-loop with Isaac Sim logs

Set the input source to HIL in `menuconfig`. The same task then reads `$KF` frames from UART1 (921600 baud by default), runs the **planar** filter with the frame times, the simulator's clock, and answers every IMU frame with an `EST` frame. On the host:

```bash
python3 hil_host.py --port /dev/ttyUSB0 --baud 921600 --log run1.csv --manifest run1.json --pace 1.0
```

[`labs/hil_host.py`](labs/hil_host.py) replays a log recorded in Isaac Sim (Lecture 03) or generated synthetically, checks sequence numbers, measures the round-trip time from each IMU frame to its estimate, and compares the firmware's estimates with the Python reference fed the same frames. **Tested here** without hardware: `test_host_streams_a_log_and_matches_the_reference` runs the host script against a stand-in device on a pseudo-terminal (600 IMU frames, 600 estimates, agreement to the 9 printed digits).

Check the bandwidth before choosing a baud rate. **Measured on the synthetic log:** IMU frames average 102 bytes and wheel frames 46, so the host sends 22.7 KB/s; each `EST` reply is about 104 bytes, another 21 KB/s back. 921600 baud with 8N1 framing moves 92 KB/s each way, so the link is not the bottleneck; 115200 baud (11.5 KB/s) would be. If `EST` frames print without numbers, your C library build lacks floating-point `printf` support: check the formatting option of your ESP-IDF version's C library.

**What HIL proves and what it does not.** It proves that the firmware computes the reference's estimate from the reference's inputs, on the real processor, inside the real timing budget, over the real UART. It does not test the IMU driver, sensor timing, vibration or the sensor's own filter delay; the SENSOR mode measures those.

## 5. Exercise

**Exercise / pseudocode** (ESP32 hardware; a CPU fallback is given):

1. **Worked example.** Build and flash SENSOR mode. Fill the Section 3 table for a still board and for tilting.
2. **Guided variation.** Replace the `esp_timer` notification with `vTaskDelay(pdMS_TO_TICKS(5))` and measure the actual rate and jitter. Then move the task to core 0 and enable Wi-Fi. Explain each change with the structure diagram.
3. **Independent transfer.** Switch to HIL mode and replay a noisy Isaac Sim (or synthetic) log at `--pace 1.0`, then at `--pace 0` (as fast as possible). Report the round-trip p50/p99, the worst estimate difference against the reference, and the maximum replay speed before frames are lost. **CPU fallback:** run `test_hil_protocol` and the host Linux loop of Lecture 11 instead, and state which numbers remain unmeasured.

**Deliverable:** `esp32_report.md` with the filled table, the jitter experiment, the HIL comparison and the exact ESP-IDF version, target and sdkconfig differences from the defaults. **Acceptance:** every number states its conditions (core, radio state, mode), and the HIL comparison agrees with the reference to the printed precision or explains why not.

## Failure clinic and self-check

**Failure clinic:** the filter runs in the timer callback and an I²C timeout stalls every other timer in the system. `printf` of a float inside the 200 Hz loop takes longer than the filter and causes the jitter you are measuring. A clone IMU reports a different `WHO_AM_I` and a different register map, and the "gyro" values are temperature. The I²C pull-ups are the internal ones and the bus fails at 400 kHz with long wires.

1. **Why can't `vTaskDelay(5 ms)` give 200 Hz at the default tick rate?** The tick is 10 ms, and a relative delay adds the work time each period.
2. **What does `ulTaskNotifyTake` returning 3 mean?** Three timer periods elapsed since the task last ran: two were missed.
3. **Why does the HIL firmware use frame time instead of `esp_timer`?** The frames carry simulator time, the clock the ground truth is in; the MCU clock would add transport jitter as measurement error.
4. **The ESP32-C3 is cheaper. What do you check before using it for this firmware?** Cycles per filter step with software floating point, against the 5 ms budget and with margin.

[Previous: from Python to portable C](Lecture-09.md) · [Course index](README.md) · [Next: Jetson Orin Nano 8GB](Lecture-11.md)
