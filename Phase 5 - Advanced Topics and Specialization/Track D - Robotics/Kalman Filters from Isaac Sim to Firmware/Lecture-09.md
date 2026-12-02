# Lecture 09 — From Python to Portable C

Write the filters once in C that runs unchanged on an ESP32, a Jetson and a PC. Prove with one build that the logic matches the reference exactly, and with another that single precision is good enough.

**Prerequisites:** [Lectures 05–08](Lecture-05.md); C (pointers, structs, fixed-size arrays). **Effort:** reading 2 hours, exercise 3 hours. **Hardware:** CPU with a C compiler. **Roles:** embedded firmware engineer, state-estimation engineer.

**Misconception this lecture corrects:** "the port is correct if its output looks like the Python output." Two numbers that look alike can come from different logic with luckily similar results, and two numbers that differ in the fourth digit can come from identical logic in different precision. Separate the two questions and test each.

## 1. One core, three targets

[`labs/firmware/kf_core/`](labs/firmware/kf_core/kf_core.h) holds the planar EKF and the attitude ESKF in C11 under five rules:

1. **One scalar type,** `kf_real`: `float` by default; `-DKF_USE_DOUBLE` builds the identical source in double. Math functions and literals go through macros (`KF_SIN`, `KF_R(0.5)`), so neither build mixes precisions by accident. The float build compiles with `-Wdouble-promotion -Werror`, which turns every accidental `double` into a compile error. On the ESP32-S3 that matters: its FPU does single precision in hardware, and every stray double is a software-emulated operation.
2. **No dynamic memory and no I/O.** State, covariance and parameters live in a caller-owned struct: 208 bytes for the planar filter, 216 for the attitude filter (x86-64 sizes; check `sizeof` on your target).
3. **Every update returns a status** (`KF_OK`, `KF_GATED`, `KF_NON_FINITE`, `KF_DYNAMIC`, `KF_BAD_ARG`, `KF_SINGULAR`), and on any status other than `KF_OK` the state is left bit-for-bit unchanged.
4. **Gate thresholds are inputs.** The firmware does not compute chi-square quantiles; the host computes them once (`consistency.gate`) and passes them in the parameter struct.
5. **The same algorithm, step for step,** as the Python reference: Joseph form, symmetrization, trapezoidal gyro integration, reset Jacobian, angle wrapping with `remainder` (which is also what Python's `math.remainder` does).

[`kf_core/CMakeLists.txt`](labs/firmware/kf_core/CMakeLists.txt) registers the directory as an ESP-IDF component when `ESP_PLATFORM` is set and builds a static library otherwise. The ESP32 project pulls it in through `EXTRA_COMPONENT_DIRS`, and the ROS 2 package compiles the same file.

## 2. Two builds, two questions

The host harness [`host/kf_host.c`](labs/firmware/host/kf_host.c) reads commands (`pcfg`, `pinit`, `pred dt`, `gyr gz`, `whl v w`, `fix x y`, `acfg`, `apred`, `aacc`, dumps) on stdin, which the tests generate from the same synthetic logs the Python reference consumes. [`test_firmware_core.py`](labs/test_firmware_core.py) compiles it twice.

**Tested here** (from the `labs/firmware` directory):

```bash
cc -std=c11 -O2 -Wall -Wextra -Werror -Wdouble-promotion -Ikf_core \
   kf_core/kf_core.c kf_core/kf_frame.c host/kf_host.c -o kf_host -lm                 # firmware precision
cc -std=c11 -O2 -Wall -Wextra -Werror -DKF_USE_DOUBLE -Ikf_core \
   kf_core/kf_core.c kf_core/kf_frame.c host/kf_host.c -o kf_host_double -lm          # logic check
```

| Question | Build | Measured result (planar: slipping-wheel drive; attitude: tumbling board with a shake) |
|---|---|---|
| Is the C logic the reference logic? | double | states and covariances agree to about \( 10^{-9} \), i.e. round-off; every accept/reject decision identical |
| Is float32 good enough? | float | planar: worst state difference \( 2.5\times10^{-4}\,\sigma \); attitude: 0.05 σ (Mahalanobis), roll/pitch \( 1.3\times10^{-5} \) rad, **yaw \( 2.0\times10^{-4} \) rad**, bias 0.05 σ |

The tolerance is **physical, not arbitrary**: numerical error is judged against the uncertainty the filter itself reports. The planar test requires every state difference to stay below 1% of that state's standard deviation, and each covariance entry within 0.1% of the matching standard deviations. The yaw row is the instructive one. Round-off in roll and pitch is corrected by gravity at every update. Round-off in yaw is never corrected, because yaw is unobservable (Lecture 06), so it accumulates. It remains far below the yaw uncertainty, and the test asserts exactly that: the float32 drift is small in units of σ, and it lives in yaw.

## 3. Decisions must not flip

A gate compares a number with a threshold. If the reference computes NIS = 16.25 and float32 computes 16.28 against a threshold of 16.27, the two implementations take different branches and diverge. The fixtures therefore assert that no decision in the test data lies within 2% of a gate (or within \( 10^{-4} \) m/s² of the accelerometer-magnitude gate). The guard fired during development: with the original tilt seed, one NIS value landed 0.9% from the gate after the integration rule changed, so the fixture uses a seed whose decisions are all clear. On hardware, borderline decisions are normal and harmless. In a parity test they make the test flaky.

## 4. Numerical hazards in float32

* **Process noise below the covariance's resolution.** float32 resolves about one part in \( 2^{24} \approx 1.7\times10^7 \). The gyro-bias process noise per step here is \( (10^{-4})^2 \times 0.005 = 5\times10^{-11} \). Added to a bias variance of \( 10^{-6} \) it survives; added to \( 4\times10^{-4} \) it is partly rounded away. Compare \( Q_{ii}/P_{ii} \) with \( 6\times10^{-8} \) for your parameters. The parity test catches the symptom, a bias variance that collapses in float32 only.
* **Loss of symmetry and definiteness.** The Joseph form and symmetrization keep \( P \) symmetric and positive semi-definite in practice. Square-root and UD (Bierman–Thornton) filters factor \( P \) and keep it positive definite by construction, at a higher cost; use them when float32 parity fails for a well-conditioned reason.
* **Angles near ±π.** `remainderf` wraps exactly; a hand-written `while (a > pi) a -= 2*pi` loops forever on an infinite input.

## 5. Cost

A dense 6×6 product is 216 multiply-adds. The planar predict computes \( FPF^\top \) as two of them (432). A two-dimensional Joseph update costs about 700 more (\( PH^\top \), \( S \), \( K \), \( KH \), two 6×6 products, \( KRK^\top \)), and a one-dimensional one somewhat less. A 200 Hz cycle with a gyro update and a wheel update every fourth cycle is therefore a few thousand floating-point operations, a few hundred thousand per second. That is negligible for a 240 MHz core with a single-precision FPU, and it is the cycles of Lecture 10 that will confirm or refute the estimate. Exploiting structure (\( F \) is the identity plus five entries; \( H \) has one or two nonzeros per row) cuts the work by more than half. On x86-64 with GCC 13 the object code is 6.5 KB at `-Os`, and the deepest stack path, the accelerometer update calling the Joseph update, uses about 1.6 KB. Xtensa frame sizes differ, so measure on the target before sizing the FreeRTOS task stack.

## 6. Exercise

**Exercise / pseudocode** (CPU):

1. **Worked example.** Build both harnesses, run `python3 -m unittest test_firmware_core -v` from `labs`, and read the planar and attitude tolerance checks.
2. **Guided variation.** Introduce a deliberate bug in the C attitude reset (flip the sign of one \( G \) entry). Which test fails, double or float? Then remove `-Wdouble-promotion` and write `0.5 *` instead of `KF_R(0.5) *` in one place. What does the compiler say with the flag restored?
3. **Independent transfer.** Rewrite `kf_planar_predict` to exploit the sparsity of \( F \) and skip the dense products. Prove it with the double build (agreement to round-off with the reference) and the float build (tolerances unchanged), and count the multiply-adds before and after.

**Deliverable:** your sparse predict, both test runs, and `port_report.md` with the multiply-add counts, struct and stack sizes on your target, and the \( Q/P \) resolution check for your parameters. **Acceptance:** both builds pass, and every cost number states the compiler, flags and target.

## Failure clinic and self-check

**Failure clinic:** a `1.0` literal in float code promotes a whole expression to double and costs a software call on the ESP32 in the inner loop. A parity test with a fixed absolute tolerance of \( 10^{-6} \) fails on position after a long run and passes on a wrong bias. A decision near the gate flips on one compiler and not another, so CI is green on the laptop and red on the runner. A port reuses a stale gate threshold computed for a different measurement dimension.

1. **Why build the same source in double?** Agreement to round-off proves the logic is identical; any remaining float32 difference is then precision, not a bug.
2. **Why is the float32 tolerance stated in units of σ?** Numerical error matters only relative to the uncertainty the estimator reports; an absolute tolerance is too strict for some states and too loose for others.
3. **Why does yaw collect float32 round-off and roll does not?** Gravity corrects roll and pitch at every update; nothing corrects yaw.
4. **Why does the firmware receive gate thresholds instead of computing them?** They depend only on the measurement dimension and the chosen probability; computing an inverse chi-square on the MCU adds code and risk for a constant.

[Previous: time](Lecture-08.md) · [Course index](README.md) · [Next: ESP32 firmware](Lecture-10.md)
