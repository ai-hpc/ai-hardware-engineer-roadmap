# Lecture 12 — The 2026 Frontier and Capstone

Read the 2026 looped-model literature with a checklist that separates what was matched, measured and assumed, then ship a measured deployment report for one looped model on one target.

**Prerequisites:** Lectures 01–11. **Effort:** reading 3 hours; capstone 15–25 hours. **Hardware:** the track you choose. **Roles:** all of the course's roles; the capstone is a portfolio artifact.

**Misconception this lecture corrects:** "the newest paper's headline number is the state of the art." Looped-model papers compare under different budgets (stored parameters, FLOPs per token, training tokens, wall-clock), at different loop counts, with different cache policies, and most report no edge-hardware latency at all. A headline is a claim under its own conditions.

## 1. A claims checklist

Before you accept a looped-model result, write down the answers:

1. **What is matched?** Stored parameters, active FLOPs per token, training tokens, training FLOPs, or wall-clock? A loop "wins at matched parameters" and "loses at matched compute" in the same study (Lecture 01, Section 5).
2. **Loop count at training and at test.** Is there a loop sweep, below and above the training depth (Lecture 04)?
3. **KV policy.** Per loop, shared, or a fixed state; exact or an approximation the model was trained for (Lecture 06)? Is memory reported?
4. **Latency.** Measured or estimated; on which hardware, batch size and implementation (Lecture 07)?
5. **Adaptive exit.** Are the loops *used* reported, or the loops *computed* (Lecture 05)?
6. **Baselines.** A dense model of the same stored size trained on the same tokens; scratch versus retrofit (Lecture 08).
7. **Statistics and tasks.** Seeds, spread, and whether the tasks are iterative ones that favor loops (Lecture 03).
8. **Artifacts.** Code, weights and a revision you can pin.

## 2. A reading map of 2026

Titles, dates and arXiv identifiers were checked against the arXiv abstract pages on December 2, 2026. Each "claim" is the authors' own, from their abstract, and none was reproduced here.

| Date | Paper | Claim, as stated by the authors | Course lecture |
|---|---|---|---|
| 2026-04-13 | [A Mechanistic Analysis of Looped Reasoning Language Models](https://arxiv.org/abs/2604.11791) | Each layer of the cycle converges to a distinct fixed point; attention behavior stabilizes into stages | 02 |
| 2026-04-22 | [How Much Is One Recurrence Worth? Iso-Depth Scaling Laws](https://arxiv.org/abs/2604.21106) | Recurrence-equivalence exponent 0.46; at r = 4 a 410M looped model matches a 580M non-looped one, at higher compute | 01 |
| 2026-04-23 | [Hyperloop Transformers](https://arxiv.org/abs/2604.21254) | Begin, middle and end blocks with only the middle looped, plus hyper-connections, for memory-constrained (edge) deployment | 02, 10 |
| 2026-05-08 | [Memory-Efficient Looped Transformer (MELT)](https://arxiv.org/abs/2605.07721) | One gated KV cache per layer shared across loops decouples reasoning depth from memory | 06 |
| 2026-05-26 | [Stabilizing Recurrent Dynamics (STARS)](https://arxiv.org/abs/2605.26733) | Accuracy often peaks then collapses with more loops; Jacobian spectral-radius regularization restores stable scaling | 04 |
| 2026-06-16 | [LoopCoder-v2](https://arxiv.org/abs/2606.18023) | 7B parallel-loop coders on 18T tokens; two loops give broad gains; cross-loop offsets add a positional mismatch per loop boundary | 07 |
| 2026-06-16 | [Looped World Models](https://arxiv.org/abs/2606.18208) | First looped world models; up to 100× parameter efficiency with depth that adapts per prediction step | 11 |
| 2026-07-08 | [Adaptive Depth in Looped Transformers](https://arxiv.org/abs/2607.20519) | One exit distribution both selects the readout and weights training losses, which entangles them; studied on Ouro-1.4B and 2.6B | 05 |
| 2026-08-17 | [Looped Language Models Improve Compositional Tool Calling](https://arxiv.org/abs/2608.18171) | Multi-step tool-use accuracy generally rises with recurrent depth; adaptive inference trades compute better | 08 |
| 2026-08-18 | [Allocating Recurrent Compute in Looped Language Models](https://arxiv.org/abs/2608.18230) | Asks what should loop: repeating a Gated DeltaNet mixer while applying the FFN once (MixerLoop), at 15M and 110M parameters | 07 |
| 2026-09-28 | [Improving Test-Time Scaling with Adaptive Looped Transformers](https://arxiv.org/abs/2609.35748) | Looped models gain faster per doubling of decoding compute but trail the baseline at matched compute; many tokens do not benefit | 03, 05 |
| 2026-09-30 | [Closing the Loop: Practical Training Recipes](https://arxiv.org/abs/2610.00673) | A from-scratch pipeline at 310B tokens instead of 7.7T; a 1.4B looped model beats a parameter-matched dense model on the same data | 04 |
| 2026-10-16 | [Towards Looped Models Done Right, Part I](https://arxiv.org/abs/2610.23036) | The prelude–recurrent–coda sandwich consistently helps; input injection helps retrieval; random init and separate H/L states mixed or negative | 02 |
| 2026-10-22 | [Agreement rather than normalisation keeps depth reusable](https://arxiv.org/abs/2610.31943) | Removing Ouro's loop-boundary normalization collapses accuracy without exploding the state norm | 02, 04 |
| 2026-10-29 | [How to Loop Your Transformer](https://arxiv.org/abs/2610.40325) | Up to 1B parameters and 32 loops: looping the full model is best at fixed parameters, a middle block when training FLOPs bind; sequential loops slow decoding proportionally | 07 |
| 2026-11-04 | [Loopback Transformer](https://arxiv.org/abs/2611.07226) | Reads the individual updates of each application with a geometric-decay prior and learned allocation | 02 |
| 2026-11-17 | [InfuseLoop](https://arxiv.org/abs/2611.22426) | Vanilla parallel loop transformers scale poorly with depth; cross-trajectory latent injection helps | 07 |
| 2026-11-25 | [Scaling Looped MoE Language Models under Matched Budgets](https://arxiv.org/abs/2611.34276) | A single-pass core of 25–35% of the unrolled depth, with saved parameters moved into extra routed experts | 01 |
| 2026-11-25 | [Mixture-of-Loops Transformer](https://arxiv.org/abs/2611.34923) | Keys and values as memory across loops and depths; single-traversal decoding beyond the training loop horizon | 06 |

Use the checklist on one of them in the capstone. Expect several to disagree, and work out whether they disagree because they matched different budgets.

## 3. Capstone: a measured looped deployment

Choose one target, or both:

* **Edge GPU:** Ouro-1.4B (or another pinned looped LM) on a Jetson Orin Nano 8GB (Lecture 09).
* **Microcontroller:** a trained tiny looped model, such as the pointer chaser of Lecture 03 or the filter of Lecture 11, on an ESP32-S3 (Lecture 10).

Ship:

1. **The three-budget table** for your model and target, every input traced to a config or code line, the bound beside each number (Lecture 01).
2. **Exactness evidence:** the unroll and KV-cache tests for your implementation, and C/Python parity for a firmware target.
3. **A loop sweep** of quality and speed, below and above the training depth, with seeds and spread (Lecture 04).
4. **The deployment table** of Lecture 09 or 10, measured, with power mode or placement and the conditions stated.
5. **A paper review** of one 2026 paper from Section 2, using the checklist, ending with one experiment you would run to test its main claim on your target.

## 4. Grading rubric

| Criterion | Weak | Strong |
|---|---|---|
| Budgets | parameter count only | capacity, traffic and compute separated, with bounds and sources |
| Correctness | outputs look reasonable | unroll, cache and parity tests pass and are included |
| Loop sweep | one loop count | sweep across and beyond the training depth, with seeds and spread |
| Measurement | one tokens/s number | median and spread, power mode or placement, beside its bound |
| Literature | headline quoted | the checklist applied and an experiment proposed |
| Reproducibility | screenshots | versions, revisions, seeds and scripts; numbers regenerate |

## 5. Exercise

**Exercise / pseudocode:** build the capstone release described in Section 3. Start with the CPU parts (budgets, tests, a loop sweep on a small model), then add the target measurements. Mark anything you could not measure as "not measured" instead of estimating it.

**Deliverable:** `capstone/` containing the five items and a `README.md` mapping each to its evidence. **Acceptance:** every number states its conditions, and every claim from a paper is labeled as the authors' claim.

## Failure clinic and self-check

**Failure clinic:** a paper's FLOP-matched result is quoted as parameter-matched. A capstone reports a speedup from changing the exit threshold of a reference implementation that computes every loop. The loop sweep stops at the training depth. A tiny model's microcontroller timing is reported without the weights' placement.

1. **Two papers disagree about whether looping helps. What do you check first?** Which budget each matched: parameters, FLOPs or tokens.
2. **Why does a loop sweep belong in every looped-model result?** Behavior beyond the training depth ranges from steady improvement to collapse, and only a sweep shows which.
3. **What is the minimum evidence that a deployed looped model is the model you tested?** A pinned revision and an exactness or parity test on the deployed implementation.
4. **Which 2026 results bear directly on edge memory budgets?** MELT's constant-size KV state, Hyperloop's edge-motivated design, and the iso-depth scaling law that prices a loop.

[Previous: looped transformers as filters](Lecture-11.md) · [Course index](README.md)
