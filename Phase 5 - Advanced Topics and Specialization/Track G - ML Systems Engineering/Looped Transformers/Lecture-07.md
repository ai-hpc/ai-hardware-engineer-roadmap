# Lecture 07 — Decode Speed: Bandwidth, Batching and Parallel Loops

Bound the decode speed of a looped model from the bytes it moves, and compare the three ways to stop paying for every loop with a full weight read: keep the block on chip, batch, or run the loops of a step in parallel.

**Prerequisites:** [Lecture 06](Lecture-06.md); roofline reasoning. **Effort:** reading 2 hours, exercise 2 hours. **Hardware:** CPU (a GPU for the optional profiling). **Roles:** inference runtime engineer, ML systems engineer.

**Misconception this lecture corrects:** "loops are sequential, so latency is loops × per-loop latency, full stop." That holds for a straightforward implementation of a model trained for sequential loops. Training choices (cross-loop parallelism) and runtime choices (batching, on-chip residency, graph capture) change the constant a lot, and each has a cost in quality or flexibility.

## 1. Bytes per token, again

At batch 1, the time for one generated token is at least the bytes it moves divided by the sustained bandwidth. `loop_cost.decode_bytes_per_token` splits those bytes into weights, KV reads and KV writes:

$$
B_{token} \approx \underbrace{\ell_{once} W_{layer} + n_{reads} W_{block} + W_{head}}_{\text{weights}} \;+\; \underbrace{c \cdot n_{kv} \cdot b_{kv}}_{\text{KV reads}} \;+\; \text{KV writes}
$$

where \( n_{reads} \) is the number of times the block's weights come from DRAM per token: \( R \) for sequential loops, 1 with cross-loop parallelism, 0 if the block is resident on chip. For Ouro-1.4B at a 1K context the result is 2.87 GB per token with one loop and 10.87 GB with four: a ceiling of 35.5 against 9.4 tokens/s at the Orin Nano 8GB's 102 GB/s peak (Lecture 01). Prefill is different. It processes many tokens per weight read, becomes compute bound, and costs about \( R \) times the FLOPs of one pass.

## 2. Three ways around the weight re-read

| Approach | What changes | Cost |
|---|---|---|
| **Block resident on chip** | Weights stay in SRAM or cache across loops; \( n_{reads} = 0 \) | Only for blocks that fit: kilobytes on a microcontroller (Lecture 10), a few MB of GPU L2, not a 2.5 GB block (Ouro-1.4B's 1.23B shared parameters in BF16) |
| **Batching** | One weight read serves \( B \) tokens per loop; weight bytes per token fall as \( 1/B \) | Throughput, not latency; KV reads per token do not shrink; at large \( B \) compute binds and loops cost \( R\times \) FLOPs |
| **Cross-loop parallelism** | Loops of one step run in one pass; \( n_{reads} = 1 \) | Must be trained for; changes the model |

**Cross-loop parallelism.** The [Parallel Loop Transformer](https://arxiv.org/abs/2510.24824) (PLT) "breaks the sequential dependency by computing different loops for different tokens at the same time, all within a single pass", and shares the first loop's KV cache with later loops through gated sliding-window attention to keep memory near that of a non-looped model. The authors report accuracy close to a sequential looped model at almost no extra latency or memory compared with a standard transformer. Follow-ups qualify it. LoopCoder-v2 ([arXiv 2606.18023](https://arxiv.org/abs/2606.18023)) trained 7B PLT coders on 18T tokens, found the two-loop variant gave broad gains over the non-looped baseline, and notes that the cross-loop position offsets introduce a positional mismatch at each loop boundary. InfuseLoop ([arXiv 2611.22426](https://arxiv.org/abs/2611.22426)) reports that vanilla PLTs scale poorly with depth, with loss spikes and shrinking gains as loops are added. In the cost model, `cross_loop_parallel=True` sets \( n_{reads} = 1 \) and fuses the shared-cache reads, which brings the four-loop Ouro configuration back to the one-loop ceiling (`test_decode_traffic_bounds`). That is a bound for a model *trained* as a PLT, not a property of Ouro.

**Which part to loop.** A Meta study ([arXiv 2610.40325](https://arxiv.org/abs/2610.40325)) trained dense models up to 1B parameters and 32 loops. It reports that sequential looping slows autoregressive generation in proportion to the number of loops, that looping the full transformer gives the best quality at a fixed parameter budget, and that looping a middle block pays off better when training FLOPs are the constraint.

## 3. Costs the byte model leaves out

* **Kernel launches and synchronization.** Ouro's reference forward pass calls 96 decoder layers per token at four loops, each several kernels (norms, projections, attention, MLP). At a few microseconds of launch overhead each, that is milliseconds per token: an estimate, not a measurement. Profile it with Nsight Systems, and capture the fixed-depth decode step in a CUDA graph. Data-dependent exit (Lecture 05) defeats a single graph.
* **Activations and dequantization** at low precision, which add bytes and instructions per loop.
* **Sustained versus peak bandwidth.** The ceiling uses NVIDIA's peak figure; measure a sustained copy bandwidth on your device and recompute.

## 4. Speculative decoding with loops

A looped model contains its own cheap draft: the same weights run for fewer loops. Huginn's authors list speculative decoding among the savings their architecture allows ([arXiv 2502.05171](https://arxiv.org/abs/2502.05171)), and [LayerSkip](https://arxiv.org/abs/2404.16710) uses early exits of a stack for self-speculation. The arithmetic is the usual one: the speedup depends on how often the shallow draft's tokens are accepted by the full-depth model, which you must measure per task, and on whether the draft and verifier can share caches without the approximations of Lecture 06.

## 5. Exercise

**Exercise / pseudocode** (CPU; GPU optional):

1. **Worked example.** With `decode_bytes_per_token`, tabulate bytes per token and the ceiling for Ouro-1.4B at loops 1–4 for: sequential, block resident, and cross-loop parallel; at contexts 1K and 8K.
2. **Guided variation.** Add a batch dimension to the bound: weights divided by \( B \), KV reads per token unchanged. At what batch size does the four-loop model become compute bound on a device with a peak of \( F \) FLOP/s, as a formula in \( F \) and the bandwidth? Plug in numbers only from a source you cite.
3. **Independent transfer.** On any CUDA GPU, profile one decode step of a small looped model (the PyTorch model of `torch_looped_task.py` at 1, 4 and 16 loops). Report kernel count per step and the time with and without a CUDA graph.

**Deliverable:** `decode_speed.md` with the tables, the batch formula and the profile. **Acceptance:** every ceiling states the bandwidth used and its source; the profile states the GPU, driver and PyTorch versions.

## Failure clinic and self-check

**Failure clinic:** the four-loop model's ceiling is computed from parameter bytes once, not once per loop. A PLT speedup is attributed to an ordinary looped checkpoint. Batching is credited with lower latency. A CUDA graph is captured for four loops and replayed when the model should run three.

1. **Why does batching not fix latency for a single user?** Each token of that user still waits for all its sequential loops; batching only shares weight reads across users.
2. **What does cross-loop parallelism require at training time?** A model whose loop inputs come from earlier positions, so that one step's loops do not depend on each other.
3. **Why is a resident block realistic on a microcontroller and not for Ouro on an Orin Nano?** Ouro's block is about 2.5 GB in BF16; the microcontroller block is 8.4 KB.
4. **What does prefill cost with four loops?** About four times the FLOPs of one pass; it is compute bound, so that is roughly four times the time.

[Previous: the KV cache of a looped model](Lecture-06.md) · [Course index](README.md) · [Next: retrofitting a pretrained model](Lecture-08.md)
