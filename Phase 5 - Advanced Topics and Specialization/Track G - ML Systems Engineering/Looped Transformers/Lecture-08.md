# Lecture 08 — Retrofitting a Pretrained Model

Plan the conversion of an existing pretrained transformer into a looped one: how to tie layers, what to train, and how to prove with a quality gate that the result is worth its compute.

**Prerequisites:** [Lecture 04](Lecture-04.md), [Lecture 07](Lecture-07.md); [Logprobs, Perplexity and KL Divergence](../Logprobs%2C%20Perplexity%20and%20KL%20Divergence/README.md). **Effort:** reading 2 hours, exercise 3 hours (planning and small-scale measurement). **Hardware:** CPU for the plan; a GPU for any real retrofit. **Roles:** research engineer, ML systems engineer.

**Misconception this lecture corrects:** "tie the layers of a pretrained model and you have a looped model with fewer parameters." Tying discards most of the trained weights and the behavior they encoded. A retrofit is a training project with a quality gate, and its result must beat simpler alternatives at the same compute, such as a smaller dense model or distillation.

## 1. Two published routes

**Recursive and Relaxed Recursive Transformers** ([arXiv 2410.20672](https://arxiv.org/abs/2410.20672)) initialize a block of shared layers from a pretrained model and repeat it in a loop, then relax the tying with depth-wise LoRA modules: each loop iteration gets its own low-rank correction on top of the shared weights. The authors report that recursive models built this way, for example a recursive Gemma 1B, outperform similar-sized pretrained models (TinyLlama 1.1B, Pythia 1B) and knowledge-distillation baselines. The same work pairs the recursion with continuous depth-wise batching and early exit for throughput (Lecture 05).

**Retrofitted recurrence** ([arXiv 2511.07384](https://arxiv.org/abs/2511.07384)) converts pretrained non-recurrent models into depth-recurrent ones with a curriculum that increases the number of recurrences over training. The authors report that this preserves performance while reducing total compute, and that on mathematics the converted models do better at a given compute budget than simply post-training the original model. A 2026 study ([arXiv 2608.18171](https://arxiv.org/abs/2608.18171)) evaluates native and retrofitted looped models on compositional tool calling (API-Bank, BFCL, NESTful) and reports that multi-step tool-use accuracy generally rises with recurrent depth, while adaptive inference gives a better accuracy-compute trade-off.

## 2. Decisions in a retrofit

| Decision | Options | What to measure |
|---|---|---|
| Which layers to share | all layers into one block; a middle block, keeping the first and last layers unique (prelude/coda) | quality after a fixed short budget for each option |
| How to initialize the shared block | copy a contiguous group of layers; combine corresponding layers of several groups | loss at step 0 and after the first thousand steps |
| How much to relax | none; depth-wise LoRA of rank \( r \) per loop; untied norms | parameters added against quality recovered |
| Loop schedule | fixed; curriculum of increasing loops | the loop sweep of Lecture 04 at the end |
| Data | the pretraining mixture; task data; distillation from the original model | KL to the original, task accuracy |

The memory arithmetic follows Lecture 01. Tying \( L \) layers into a block of \( k \) layers looped \( L/k \) times divides the stored layer weights by \( L/k \) and keeps the effective depth. Each LoRA of rank \( r \) on a \( d \times d \) projection adds \( 2dr \) parameters per projection per loop. With \( d = 2048 \) and \( r = 16 \) that is 65,536 parameters per projection per loop, small against the 4.2M of the projection itself.

## 3. The quality gate

A retrofit changes the model's distribution. Grade it the way the [quality-measurement course](../Logprobs%2C%20Perplexity%20and%20KL%20Divergence/README.md) grades a quantized model:

1. **Next-token KL to the original model** on held-out text, per token, with the masking rules of that course. It is the most sensitive single number.
2. **Perplexity** on held-out text, for comparability with the literature.
3. **Task accuracy** on the tasks you care about, with confidence intervals, at every loop count you intend to offer (the sweep of Lecture 04).
4. **Cost at equal quality:** compare against a dense model of the retrofit's stored size and against distillation into it, at the same training tokens. A retrofit that loses to a smaller dense model at equal compute is not worth shipping.

## 4. Exercise

**Exercise / pseudocode** (CPU plan; small GPU or CPU experiment optional):

1. **Worked example.** For a 24-layer pretrained model of your choice (state its config), write the plan for a 6-layer block looped 4 times with a 1-layer prelude and coda: which layers initialize the block, the LoRA rank, the stored parameters before and after, and the effective depth.
2. **Guided variation.** Change the plan to a 12-layer block looped twice. Recompute the stored parameters and the decode bytes per token with `loop_cost`, and state which plan you expect to keep more quality and why.
3. **Independent transfer.** At small scale (a model of tens of millions of parameters on a CPU or small GPU), retrofit by tying and briefly retraining, and report KL to the original and perplexity before and after, at 1, 2 and 4 loops.

**Deliverable:** `retrofit_plan.md` with the plans, the parameter and byte arithmetic and, if you ran it, the small-scale gate results. **Acceptance:** the plan names its quality gate and its equal-compute baseline before any training is run.

## Failure clinic and self-check

**Failure clinic:** a retrofit is compared with the original model rather than with a dense model of the same stored size. The LoRA parameters are left out of the "smaller model" claim. Perplexity improves while KL to the original grows, and the second number is not reported. The loop count used for evaluation differs from the one used for training.

1. **What does depth-wise LoRA relax?** The requirement that every loop applies exactly the same weights; each loop gets a small learned correction.
2. **Why is KL to the original model a better first gate than perplexity?** It measures, token by token, how much the retrofit changed the output distribution, and it is sensitive to small changes.
3. **What is the equal-compute baseline for a retrofit?** A dense model with the same stored parameters, or distillation into one, trained on the same tokens.
4. **Why consider a curriculum of loops?** Starting at fewer loops keeps the converted model close to the original while it learns to use more.

[Previous: decode speed](Lecture-07.md) · [Course index](README.md) · [Next: Ouro-1.4B on a Jetson Orin Nano 8GB](Lecture-09.md)
