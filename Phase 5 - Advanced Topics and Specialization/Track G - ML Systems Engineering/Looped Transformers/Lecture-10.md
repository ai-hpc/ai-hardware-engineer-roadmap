# Lecture 10 — A Looped Block in ESP32-S3 Firmware

Run a tiny looped transformer block on a microcontroller, prove the firmware computes what the reference computes, and measure the cost of a loop with the weights in flash, internal SRAM and PSRAM.

**Prerequisites:** [Lectures 01, 02 and 07](Lecture-01.md); the [Espressif track](../../../Phase%202%20-%20Embedded%20Systems/2.%20Embedded%20Software/Espressif/Guide.md). The ESP32 firmware lecture of the [Kalman course](../../Track%20D%20-%20Robotics/Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/Lecture-10.md) uses the same tooling. **Effort:** reading 1.5 hours, exercise 3–4 hours with hardware. **Hardware:** ESP32-S3 DevKit (a module with PSRAM for the third comparison). **Roles:** edge AI engineer, embedded firmware engineer.

**Misconception this lecture corrects:** "on a microcontroller, a looped model saves memory but every loop costs the same as a layer of a bigger model." The loop re-reads the same few kilobytes of weights. Where those kilobytes live, in internal SRAM, behind the flash cache or in external PSRAM, decides what a loop costs, and that is a property of the memory hierarchy you can measure directly.

**Status in this repository:** the C block and its parity tests are **tested here** on a host; the ESP32 benchmark in [`labs/firmware/looped_esp32/`](labs/firmware/looped_esp32/main/app_main.c) is **not built here** (no ESP-IDF on the review machine).

## 1. The firmware block

[`labs/firmware/looped_block/`](labs/firmware/looped_block/looped_block.h) is the float32 twin of [`tiny_looped.py`](labs/tiny_looped.py): one pre-norm block with multi-head causal attention and a SiLU MLP, looped with optional input injection and loop-boundary RMSNorm, and an optional early exit when the relative state change falls below a tolerance. It allocates nothing: the caller owns a workspace of four \( T \times d \) buffers. With \( d = 16 \), two heads, \( d_{ff} = 32 \) and \( T = 8 \) tokens, the weights are 2,096 parameters (8.4 KB) and the workspace is 2 KB of the 32 KB worst-case buffer.

`tiny_looped.export_c_header` writes the weights as `static const float` arrays. The committed [`looped_weights.h`](labs/firmware/looped_block/looped_weights.h) holds the seed-0 example block, and `test_committed_example_header_is_current` regenerates it and requires an identical file, so the firmware always benchmarks the tested weights.

**Tested here** ([`test_looped_firmware.py`](labs/test_looped_firmware.py)): the C block, compiled with `-Wall -Wextra -Werror -Wdouble-promotion`, matches the float64 reference within \( 10^{-4} \) relative for 1, 3, 4 and 8 loops with and without injection and loop norm, and stops at the same loop as the reference under an early-exit tolerance. Bad arguments (zero tokens, more loops than the workspace supports) are rejected.

## 2. Where the weights live

On the ESP32-S3 a `static const` array is placed in flash and read through the cache. The benchmark copies the same weights into internal SRAM and, if the module has PSRAM enabled, into PSRAM, then times 1 to 8 loops for each placement (best of five, in CPU cycles):

| Weights in | What a loop's weight reads hit | What to expect, qualitatively |
|---|---|---|
| Internal SRAM | on-chip memory at core speed | the floor: arithmetic dominates |
| Flash, through the cache | cache hits after the first loop, since 8.4 KB fits | close to SRAM once warm; the first call pays the misses |
| PSRAM, through the cache | cache hits if the working set fits the cache; external memory otherwise | close to SRAM for this small block; much slower for a block larger than the cache |

Record cycles per call and per loop for each placement:

| Placement | 1 loop | 2 | 4 | 8 | Cycles per loop (slope) |
|---|---|---|---|---|---|
| Flash (const) | | | | | |
| Internal SRAM | | | | | |
| PSRAM | | | | | |

The slope of cycles against loops is the cost of one loop; the intercept is the fixed cost. Then grow the block (\( d = 32, 48, 64 \)) until its weights exceed the cache, and watch the PSRAM and flash slopes leave the SRAM line. That point is where "looping is cheap" stops being true on this chip. It is the microcontroller version of the GPU's bandwidth ceiling in Lecture 07.

**Upstream documented, not run here** (from `labs/firmware/looped_esp32`):

```bash
idf.py set-target esp32s3
idf.py menuconfig      # enable PSRAM for your module if you want the third row
idf.py build flash monitor
```

## 3. Early exit on a microcontroller

The benchmark ends with one call allowed up to 32 loops and a tolerance of \( 10^{-3} \) on the relative state change. On a microcontroller, early exit is simple: there is one sequence, no batch and no shared KV cache to keep consistent, which are exactly the problems that make it hard on a GPU server (Lecture 05). The cost is variable latency: a firmware loop with a deadline must cap the number of loops, and you must know the worst case, not the average.

## 4. Tiny recursive reasoners, sized for this chip

TRM reports 45% on ARC-AGI-1 and 8% on ARC-AGI-2 with 7M parameters ([arXiv 2510.04871](https://arxiv.org/abs/2510.04871)); HRM uses 27M ([arXiv 2506.21734](https://arxiv.org/abs/2506.21734)). Size them against this chip before getting excited. 7M parameters are 28 MB in float32 and 7 MB in 8-bit. Neither fits the 512 KB of internal SRAM, and the 8-bit version fits only an 8 MB PSRAM module with little room to spare. Every recursion would stream the weights from external memory, which is the slow row of the table above. A useful microcontroller looped model is closer to tens of thousands of parameters than to millions, which is the scale of the course block and of the pointer chaser of Lecture 03 (52,744 parameters, 206 KB in float32, 52 KB in 8-bit).

## 5. Exercise

**Exercise / pseudocode** (host; ESP32 hardware for steps 2–3):

1. **Worked example.** Run `python3 -m unittest test_looped_firmware -v` from `labs`. Then change one weight in `looped_weights.h` by hand and watch the currency test fail.
2. **Guided variation.** Build and flash the benchmark; fill the table of Section 2. Repeat with `-Os` instead of performance optimization and explain the difference.
3. **Independent transfer.** Export the trained pointer-chasing model of Lecture 03 (or a smaller retrained one) to the C block's format, after adapting the C code to its LayerNorm, GELU and embedding layout. Run it on the ESP32-S3 and report accuracy against the PyTorch model on the same 200 examples, cycles per loop and the largest hop count that meets a 10 ms deadline.

**Deliverable:** `esp32_looped.md` with the parity output, the placement table, the block-size sweep and (for step 3) the deployed model's accuracy and timing. **Acceptance:** every cycle count states the placement, block size, optimization level and ESP-IDF version.

## Failure clinic and self-check

**Failure clinic:** the benchmark times the first call only, and flash cache misses are reported as the cost of a loop. The 32 KB workspace struct is declared as a local variable inside a task with a 4 KB stack. The exported header is regenerated with a different seed than the one tested. A deadline is met on average and missed whenever the early exit runs to its cap.

1. **Why does the flash-resident block approach SRAM speed after the first call?** Its 8.4 KB fits in the cache, so later loops hit the cache.
2. **What does the slope of cycles against loops measure?** The marginal cost of one loop, separated from fixed costs.
3. **Why is early exit easier on a microcontroller than on a GPU server?** There is one sequence and no batch or shared cache to keep consistent.
4. **Why is TRM not a microcontroller model as published?** Its 7M parameters exceed internal SRAM by more than an order of magnitude even in 8 bits.

[Previous: Ouro-1.4B on a Jetson Orin Nano 8GB](Lecture-09.md) · [Course index](README.md) · [Next: looped transformers as filters](Lecture-11.md)
