# Looped Transformers — Recurrent Depth from Theory to Edge Hardware

<div class="course-identity mlsys" markdown="1">
<div class="course-identity__icon">LOOP</div>
<div markdown="1">
<p class="course-identity__eyebrow">Phase 5 · ML Systems Engineering · Special Course</p>
<p class="course-identity__title">Understand models that reuse one block of layers many times per token: what the loops compute, how they are trained, and what they cost in memory, bandwidth and latency on a Jetson Orin Nano 8GB and an ESP32-S3.</p>
<p class="course-identity__meta">12 lectures · 19 tested CPU checks · cost model checked against Ouro-1.4B's published parameter count · float32 C block for microcontrollers · two measured PyTorch experiments</p>
</div>
</div>

**Sources checked: December 2, 2026.** Every paper, model revision and hardware figure is listed with its identifier in [Sources](Sources.md). This field publishes weekly; 2026 alone produced dozens of looped-model papers. Treat the frontier lecture as a dated reading map.

A **looped** (or recurrent-depth, or recursive) transformer stores a block of layers once and applies it several times per token, feeding each application's output into the next. The model gets the depth of a much larger network with the parameters of a small one, and it can choose to think longer at inference by running more loops. The idea is old (Universal Transformers, 2018; ALBERT's layer sharing, 2019). In 2025 and 2026 it scaled: Huginn-0125 (3.5B parameters, 800B tokens) unrolls a recurrent block at test time, and ByteDance's Ouro-1.4B and 2.6B run 24 or 48 shared layers four times per token. Tiny recursive models such as HRM and TRM solved hard puzzles with 27M and 7M parameters.

For a hardware engineer the interesting part is that looping **separates three budgets that are usually tied together**:

* **capacity** (bytes resident): weights shrink by up to the loop count, while a naive KV cache grows by it;
* **traffic** (bytes moved per generated token): every sequential loop re-reads the block's weights unless they stay on chip;
* **compute** (FLOPs per token): grows with effective depth.

Which budget binds depends on the hardware. On a microcontroller, a looped block that fits in SRAM is the cheapest way to buy depth. On a Jetson Orin Nano 8GB, the same loops quadruple the bytes per generated token. This course measures both cases.

**Layer mapping:** model architecture → training and inference runtime (loop scheduling, KV cache, batching, adaptive exit) → memory hierarchy and hardware (DRAM bandwidth, on-chip SRAM, microcontroller firmware).

**Role targets:** ML Systems Engineer · Inference Runtime Engineer · Edge AI Engineer · Research Engineer (model architecture).

**Prerequisites:**

* [Transformer Fundamentals](../../../Phase%203%20-%20Artificial%20Intelligence/1.%20Neural%20Networks/Transformer%20Fundamentals/Lecture-01.md): attention, residual streams, normalization, autoregressive decoding.
* The decode-bandwidth argument and the KV cache from [AI Inference Engineer 2026, Part 1](../AI%20Inference%20Engineer%202026/Part%201%20-%20Fundamentals/README.md).
* For Lecture 08: [Logprobs, Perplexity and KL Divergence](../Logprobs%2C%20Perplexity%20and%20KL%20Divergence/README.md) (quality gates for a modified model).
* For Lecture 10: the [Espressif track](../../../Phase%202%20-%20Embedded%20Systems/2.%20Embedded%20Software/Espressif/Guide.md). For Lecture 11: [Kalman Filters from Isaac Sim to Firmware](../../Track%20D%20-%20Robotics/Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/README.md), Lectures 04 and 07.

**Entry diagnostic:** compute the BF16 weight bytes of a 1.4B-parameter model; compute the KV cache bytes per token of a 24-layer model with 16 KV heads of dimension 128; explain why batch-1 decoding is usually bandwidth bound; and write one step of gradient descent for least squares. If two are uncertain, start with the prerequisites. Answers: Lectures 01, 06 and 03.

---

## Hardware tracks

| Track | Hardware | What you can do | Status in this repository |
|---|---|---|---|
| **CPU** | Any laptop | All standard-library labs (cost model, tiny looped block, loops-as-algorithms, exit distributions) and the C block's parity tests | Tested here: 19 checks, also run in CI |
| **CPU + PyTorch** | Any laptop, a few minutes per run | Pointer chasing (loops vs a stack) and in-context filtering against the Kalman filter | Run here once each on a CPU; scripts skip cleanly without PyTorch |
| **Jetson** | Jetson Orin Nano 8GB, JetPack 7.2.x | Lecture 09: Ouro-1.4B memory ledger, tokens/s and quality against loop count | Ledger computed here; on-device runs **not executed here** |
| **ESP32** | ESP32-S3 DevKit (PSRAM optional) | Lecture 10: cycles per loop with weights in flash, SRAM and PSRAM; early exit | Firmware provided, **not built here** |

---

## Lecture map

<div class="lecture-map" markdown>

| # | Lecture | Inspectable artifact |
|---|---|---|
| | **Part A — What looping is** | |
| 01 | [Why Loop? Depth, Parameters and Three Budgets](Lecture-01.md) | Capacity/traffic/compute table for a looped model on two targets (`labs/loop_cost.py`) |
| 02 | [Lineage and Anatomy of a Looped Block](Lecture-02.md) | Unroll-equivalence and causality tests on a tiny looped block (`labs/tiny_looped.py`) |
| 03 | [What Loops Can Compute](Lecture-03.md) | Looped linear attention = gradient descent, exact; pointer-chasing extrapolation (`labs/looped_algorithms.py`) |
| 04 | [Training Looped Models](Lecture-04.md) | Training plan with loop sampling, stability checks and a train/test loop sweep |
| 05 | [Adaptive Depth and Exit Gates](Lecture-05.md) | Exit-distribution analysis and the Boltzmann optimum (`labs/halting.py`) |
| | **Part B — Systems** | |
| 06 | [The KV Cache of a Looped Model](Lecture-06.md) | Capacity vs traffic per KV policy; exact vs approximate decoding |
| 07 | [Decode Speed: Bandwidth, Batching and Parallel Loops](Lecture-07.md) | Bytes-per-token bounds for sequential, resident and cross-loop-parallel decoding |
| 08 | [Retrofitting a Pretrained Model](Lecture-08.md) | Retrofit plan with a KL/perplexity quality gate and a compute budget |
| | **Part C — Hardware and applications** | |
| 09 | [Ouro-1.4B on a Jetson Orin Nano 8GB](Lecture-09.md) | Memory ledger, tokens/s and quality against loop count |
| 10 | [A Looped Block in ESP32-S3 Firmware](Lecture-10.md) | Cycles per loop by weight location; early exit; C/Python parity (`labs/firmware/`) |
| 11 | [Looped Transformers as Filters](Lecture-11.md) | In-context filtering scored against the exact Kalman filter (`labs/torch_looped_filter.py`) |
| 12 | [The 2026 Frontier and Capstone](Lecture-12.md) | Reading map with a claims checklist; a measured deployment report |

</div>

Labs and tests: [Laboratory guide](Lab-Guide.md). Every paper, model and pin: [Sources](Sources.md).

---

## Why this is a hardware-first course

* **Loops trade bytes for FLOPs, and the exchange rate depends on where the weights live.** Ouro-1.4B's four loops read about 10.9 GB per generated token from DRAM at batch 1, against 2.9 GB for a single pass. On a microcontroller, a 2,096-parameter block lives in SRAM and a loop costs only its arithmetic.
* **The KV cache can quietly cancel the parameter savings.** In Ouro's reference code every loop keeps its own cache, so four loops quadruple it: 3 GiB at a 4K context in BF16, more than the weights.
* **Adaptive depth is hard to serve.** A token that exits early leaves batches ragged and caches incomplete. The released reference code computes every loop and then picks one. Saving compute requires scheduler and kernel work, which is systems work.
* **Results are claims until measured.** One 2026 scaling study puts the value of a loop at roughly half a unique block at matched compute. The course separates what papers report, what this repository measured, and what you must measure on your hardware.

---

## What you ship

* **A three-budget table** for a looped model on your target: parameters, weight bytes, KV bytes by policy, bytes and FLOPs per token, and bandwidth-bound ceilings.
* **Exactness evidence**: looping equals a tied-weight stack, a per-loop KV cache equals full recomputation, a looped linear layer equals gradient descent.
* **A deployment report** for Ouro-1.4B on a Jetson Orin Nano 8GB (or a stated substitute): memory ledger, tokens/s and quality against loop count.
* **Firmware evidence**: the C block's parity tests and its cycles per loop on an ESP32-S3 for each weight location.
* **A frontier review** of one recent looped-model paper using the claims checklist of Lecture 12.

---

## Exit criteria

You are done when you can:

* compute, for any looped configuration, the weights, KV capacity, KV traffic and DRAM bytes per token, and say which budget binds on a given device
* show with a test that a loop is a tied-weight stack, and that sharing KV across loops changes the function
* explain why a looped linear-attention layer can implement gradient descent, and verify it to round-off
* derive the optimal exit distribution of an entropy-regularized depth objective and explain what the released Ouro code does at inference
* measure tokens/s and quality against loop count for a looped LM on an edge GPU, with a bandwidth bound beside each number
* run a looped block on a microcontroller and explain its cycles per loop from where its weights live

---

## References for the whole course

* [Sources](Sources.md): papers with arXiv identifiers and dates, model revisions, hardware figures, and every number measured here.
* [MLSys Deep Dives](../MLSys%20Deep%20Dives/README.md) and [GLM-5.3-Flash Architecture Mastery](../GLM-5.3-Flash%20Architecture%20Mastery/README.md): the same "architecture as a systems artifact" method applied to other model families.

**Companion course:** [Kalman Filters from Isaac Sim to Firmware](../../Track%20D%20-%20Robotics/Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/README.md) supplies the exact Kalman filter that Lecture 11 uses as the optimal reference.

---

## Next

* Start: [Lecture 01 — Why Loop?](Lecture-01.md)
* Back: [Track G — ML Systems Engineering Guide](../Guide.md)
