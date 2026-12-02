# Lecture 02 — Sensor Models You Can Defend

Turn datasheet numbers and a static recording into the per-sample noise values a filter uses, and know which sensor errors a Gaussian model does not cover.

**Prerequisites:** [Lecture 01](Lecture-01.md). **Effort:** reading 1.5 hours, exercise 2 hours (plus an optional 2-hour static recording). **Hardware:** CPU; optional ESP32 with an IMU for a real recording. **Roles:** state-estimation engineer, sensor and firmware engineer.

**Misconception this lecture corrects:** "R and Q are tuning knobs: start with 0.1 and adjust until it works." Most of R and part of Q come from the sensor, with units, and can be measured. Only the remainder, the model error, is tuned, and Lecture 07 shows how to tell when that tuning is wrong.

## 1. Densities, not standard deviations

IMU datasheets specify white noise as a **density** \( N \) with units of (sensor unit)/√Hz, for example a gyro at 0.01 °/s/√Hz or an accelerometer at 200 µg/√Hz. The standard deviation of one sample depends on the sampling period \( \Delta t \):

$$
\sigma_{\text{sample}} = \frac{N}{\sqrt{\Delta t}}
$$

The convention is Kalibr's and IEEE's, and it assumes the sensor's internal low-pass filter roughly matches the output rate. With \( N = 1.7\times10^{-4} \) rad/s/√Hz at 200 Hz: \( \sigma = 1.7\times10^{-4}/\sqrt{0.005} = 2.4\times10^{-3} \) rad/s per sample. Sampling the same sensor at 1 kHz gives \( 5.4\times10^{-3} \) per sample, but five times as many samples, so the integrated angle has the same noise. That is why the density, not the per-sample number, belongs in the model card.

A **bias random walk** with density \( K \) (rad/s²/√Hz, sometimes written rad/s/√s) moves the bias by a zero-mean step of standard deviation \( K\sqrt{\Delta t} \) per sample, so after time \( T \) the bias has wandered by \( K\sqrt{T} \). In the filter, the bias state gets process noise \( K^2\Delta t \) per step. [`labs/sensor_models.py`](labs/sensor_models.py) implements both conversions (`discrete_sigma`, `bias_step_sigma`) and a simulator (`simulate_axis`).

**Unit conversions you will need:** 1 °/s = 0.01745 rad/s. 1 g = 9.80665 m/s², so 200 µg/√Hz = 1.96×10⁻³ m/s²/√Hz. A datasheet "rms noise" over a stated bandwidth \( B \) converts to a density by dividing by \( \sqrt{B} \) (check which bandwidth the vendor uses).

## 2. Allan deviation: reading the model off a recording

Leave the sensor still for one to several hours and record one axis at a fixed rate. The overlapping Allan deviation averages the signal over clusters of length \( \tau \) and measures how much adjacent averages differ. Each noise type has its own slope on a log-log plot:

| Region | Slope | Read off | Filter parameter |
|---|---|---|---|
| White noise (angle random walk for a gyro) | −1/2 | \( N = \sigma(\tau)\sqrt{\tau} \), conventionally at \( \tau = 1 \) s | measurement or process noise density |
| Bias instability | 0 (the flat minimum) | the minimum value | no exact Gaussian-Markov equivalent; budget it in the bias walk |
| Rate random walk | +1/2 | \( K = \sigma(\tau)\sqrt{3/\tau} \) | bias random-walk density |

**Tested here** (from the `labs` directory; 10 minutes of simulated 200 Hz data with \( N = 1.7\times10^{-4} \), \( K = 2\times10^{-5} \)):

```python
import random
from sensor_models import AxisNoise, simulate_axis, allan_deviation, log_spaced_clusters, white_noise_density_from_adev
dt = 0.005
rates, _ = simulate_axis([0.0] * 120000, dt, AxisNoise(1.7e-4, 2.0e-5), random.Random(1))
adev = allan_deviation(rates, dt, log_spaced_clusters(len(rates), 10))
print(white_noise_density_from_adev(adev, 1.0))     # 1.706e-04
```

| \( \tau \) (s) | 0.005 | 0.060 | 0.665 | 7.67 | 26.0 | 88.4 | 300 |
|---|---|---|---|---|---|---|---|
| ADEV (rad/s) | 2.41e-3 | 6.95e-4 | 2.09e-4 | 7.19e-5 | 6.85e-5 | 1.13e-4 | 2.32e-4 |

The left side falls with slope −1/2 and gives back \( N \) within 0.4%. The right side rises with slope +1/2: \( K\sqrt{\tau/3} \) at 300 s is \( 2.0\times10^{-4} \), and the recording shows \( 2.3\times10^{-4} \). The longest clusters are averaged from few samples, so the right end is noisy; read \( K \) where at least ten clusters fit. The unit test `test_allan_deviation_recovers_white_noise_density` checks the recovered \( N \) and the −1/2 slopes.

## 3. Wheel encoders: quantization that telescopes

An encoder with \( n \) ticks per revolution on a wheel of radius \( r \) measures distance in steps of \( q = 2\pi r/n \). Speed is usually computed from tick differences per sample, and each speed sample carries a quantization error of up to one tick per period. Those errors **telescope**: summing the speeds gives the distance to within one tick, however long you drive (`test_encoder_speed_errors_telescope`). Consecutive speed errors are negatively correlated, which is the opposite of white noise. Treating them as white with variance \( q^2/(6\Delta t^2) \) overstates the error of integrated distance and understates sample-to-sample jitter. At low speed this matters, at cruise it rarely does.

The filter here uses wheel odometry as a measurement of body speed and yaw rate. Independent per-wheel speed noise \( \sigma_w \) (rad/s) maps to

$$
v = r\frac{\omega_r + \omega_l}{2}, \quad \omega = r\frac{\omega_r - \omega_l}{b}, \qquad
\sigma_v = \frac{r\sigma_w}{\sqrt{2}}, \quad \sigma_\omega = \frac{\sqrt{2}\, r\sigma_w}{b}
$$

(`wheel_odometry`, `wheel_sigmas`). With \( r = 0.033 \) m, \( b = 0.16 \) m and \( \sigma_w = 0.05 \) rad/s: \( \sigma_v = 1.2\times10^{-3} \) m/s and \( \sigma_\omega = 1.46\times10^{-2} \) rad/s. Wheel yaw rate is six times noisier per sample than this gyro, which is why the gyro carries yaw rate and the wheels mostly carry speed and bias information.

**Slip is not noise.** A wheel spinning on a wet floor reports a speed that is wrong by tens of percent for as long as it slips. No Gaussian \( R \) describes that; Lecture 05 rejects it with an innovation gate.

## 4. The accelerometer measures specific force

An accelerometer measures \( f = a - g \), the acceleration minus gravity, in its own axes. In a z-up world where gravity is \( g = (0, 0, -9.81) \): at rest it reads \( +9.81 \) on the up axis, and in free fall it reads zero. Isaac Sim's physics IMU reports the same quantity when its gravity reading is enabled ([Isaac course, Lecture 07](../Isaac%20Sim%20and%20Isaac%20Lab/Lecture-07.md)). A log whose resting z reading is \( -9.81 \) has the convention flipped. Lecture 03's validator catches that before a filter does.

Tilt from an accelerometer is valid only when the sensor is not accelerating. A robot braking at 2 m/s² tilts the measured "gravity" by \( \arctan(2/9.81) = 11.5° \). Lectures 04 and 06 reject or down-weight those readings.

## 5. Position fixes are rarely white

GNSS, ultra-wideband and visual fixes have errors that persist for seconds (multipath, a slowly drifting visual solution). Fused at 1 Hz as if independent, two consecutive fixes that share the same 30 cm error look like strong evidence, and the filter becomes overconfident. Either inflate \( R \) until NIS is consistent (Lecture 07), reduce the rate you fuse at, or model the correlated part as a state.

## 6. The sensor model card

| Sensor | Quantity | Value | Source | Per-sample at the used rate |
|---|---|---|---|---|
| Gyro | white noise density | e.g. 1.7×10⁻⁴ rad/s/√Hz | datasheet / your ADEV | 2.4×10⁻³ rad/s at 200 Hz |
| Gyro | bias random walk | e.g. 2×10⁻⁵ rad/s²/√Hz | ADEV right slope | 1.4×10⁻⁶ rad/s per step |
| Gyro | initial bias range | ± a few hundredths of a rad/s | datasheet "zero-rate offset" | state's initial variance |
| Accelerometer | white noise density | e.g. 2×10⁻³ m/s²/√Hz | datasheet / ADEV | 0.028 m/s² at 200 Hz |
| Wheel | speed noise, slip behavior | per wheel | measured on your floor | \( \sigma_v, \sigma_\omega \) above |
| Fix | standard deviation, correlation time | per system | measured against ground truth | inflated R if correlated |

The numbers above are the course's synthetic defaults (`NoiseSpec` in `sim_log.py`), chosen to be typical of current consumer MEMS parts. They are not the specification of a particular part: fill the card from your sensor's datasheet and your own recording.

## 7. Exercise

**Exercise / pseudocode** (CPU; optional ESP32):

1. **Worked example.** Run the Section 2 block. Change the record length to 1 minute and to 1 hour (simulated). How do the estimates of \( N \) and \( K \) change, and why?
2. **Guided variation.** Set `AxisNoise(1.7e-4, 0.0)` and confirm the right side no longer rises. Add a constant bias of 0.01 rad/s: does the Allan deviation change? (It should not: a constant cancels in the second difference. ADEV does not measure a fixed offset.)
3. **Independent transfer.** Record two hours of a still IMU (the Lecture 10 firmware can stream raw samples), compute the Allan deviation of each gyro axis, and fill the model card. Compare with the datasheet.

**Deliverable:** `sensor_model_card.md` with the table above filled, the ADEV table or plot, and the per-sample values your filter will use. **Acceptance:** every value has a unit and a source, the per-sample conversion is shown, and the datasheet/measurement disagreement (there usually is one) is explained.

## Failure clinic and self-check

**Failure clinic:** density used as a per-sample σ (the filter becomes 14× overconfident at 200 Hz). Degrees mixed with radians (57× wrong). A temperature change during the Allan recording adds a drift that looks like rate random walk. An accelerometer tilt fused during braking pulls the attitude by 10°.

1. **Doubling the IMU rate: what happens to the per-sample σ, and to the filter's heading noise?** σ grows by √2. Each sample counts half as long, so the integrated heading noise is unchanged.
2. **Why does a constant bias not show up in the Allan deviation?** The second difference of cluster averages cancels any constant.
3. **Wheels report σ_ω = 0.015 rad/s and the gyro 0.0024 rad/s per sample. Why fuse the wheel yaw rate at all?** The gyro has an unknown bias and the wheels do not; their disagreement is what makes the bias observable (Lecture 05).
4. **Two consecutive GNSS fixes share a 30 cm error. What does a white-noise model do with them?** It treats them as independent and shrinks the covariance by √2 too much; NIS rises above its band.

[Previous: the estimation contract](Lecture-01.md) · [Course index](README.md) · [Next: Isaac Sim as the ground-truth generator](Lecture-03.md)
