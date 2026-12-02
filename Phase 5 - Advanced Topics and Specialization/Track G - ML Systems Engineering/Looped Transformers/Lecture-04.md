# Lecture 04 — Training Looped Models

Plan the training of a looped model: how many loops to run and backpropagate through, what it costs in activation memory, how to keep the iteration stable, and how to test whether loops beyond the training budget still help.

**Prerequisites:** [Lecture 03](Lecture-03.md); backpropagation through time; activation checkpointing. **Effort:** reading 2 hours, exercise 3 hours (PyTorch, CPU). **Hardware:** CPU; a GPU only for your own larger runs. **Roles:** research engineer, training systems engineer.

**Misconception this lecture corrects:** "train with four loops, then run eight at inference for free extra reasoning." A model gains from extra loops only if its iteration was trained to stay useful beyond the training depth. Several 2026 studies report the opposite by default: accuracy peaks at some depth and then collapses.

## 1. The training loop has three knobs

| Knob | Options | Cost and effect |
|---|---|---|
| Loops in the forward pass | fixed \( R \); sampled per batch; per token (Lecture 05) | Compute grows with the loops actually run. Sampling teaches the block to be useful at many depths (Huginn samples a random number of iterations per training step) |
| Loops backpropagated through | all; the last few (truncated backpropagation); one, with an implicit or one-step approximation (the DEQ view, also used by HRM) | Activation memory grows with the loops backpropagated through; truncation saves memory and biases the gradient |
| Where the loss is applied | final loop only; every loop (deep supervision); weighted by an exit distribution | Supervising intermediate loops teaches the model to have a usable answer early, which adaptive exit needs |

**Activation memory.** Storing activations for \( R \) loops of a \( k \)-layer block costs about as much as storing them for an \( Rk \)-layer model. A 4-loop model has the parameter memory of a small model and the activation memory of a large one. Checkpointing per loop (recompute the loop's internals in the backward pass) cuts it to one loop's worth plus a state per loop, for about one extra forward pass of compute. Budget it with the same arithmetic as any deep model, multiplied by the loops backpropagated through, not by the loops in the forward pass.

## 2. Recipes that worked, as reported

* **Huginn-0125** ([arXiv 2502.05171](https://arxiv.org/abs/2502.05171)): 3.5B parameters, 800B tokens, trained on AMD MI250X machines with a randomly sampled number of recurrent iterations per step. At inference it unrolls to arbitrary depth, and the authors report gains up to a computation load equivalent to 50B parameters.
* **Ouro** ([arXiv 2510.25741](https://arxiv.org/abs/2510.25741)): 1.4B and 2.6B models pretrained on 7.7T tokens in four stages, with an entropy-regularized exit objective. A two-stage gate training follows: jointly with the backbone, then the gate alone on a frozen backbone (Lecture 05).
* **A cheaper from-scratch recipe** ([arXiv 2610.00673](https://arxiv.org/abs/2610.00673)) reports reducing the budget from Ouro's 7.7T tokens to 310B while keeping strong reasoning, using pretraining followed by high-quality mid-training, learning-rate warmup and stronger exit-gate regularization. It also reports that its 1.4B looped model beats a parameter-matched dense model trained on the same data and tokens.
* **Tiny recursive models.** HRM ([arXiv 2506.21734](https://arxiv.org/abs/2506.21734)) couples two recurrent modules at different timescales and reaches its puzzle results with 27M parameters and about 1,000 training examples. TRM ([arXiv 2510.04871](https://arxiv.org/abs/2510.04871)) replaces them with one 2-layer network that repeatedly updates a latent state and then its answer, and reports 45% on ARC-AGI-1 and 8% on ARC-AGI-2 with 7M parameters. Both depend on supervising the answer across many refinement steps.

These are the authors' results with their compute; none was reproduced here.

## 3. Stability: what happens past the training depth

Treat the loop as a dynamical system \( h_{r+1} = f(h_r, x) \). If its Jacobian \( \partial f/\partial h \) has spectral radius below one near the trajectory, extra loops converge toward a fixed point and are harmless or helpful. If not, extra loops amplify differences and the state wanders off the distribution the coda was trained on. Reported 2026 observations:

* Looped LMs often show **a peak and then a collapse** in accuracy as test-time recurrence grows. [STARS, arXiv 2605.26733](https://arxiv.org/abs/2605.26733) attributes this to a trade-off between stability and effectiveness and regularizes the Jacobian spectral radius with random loop sampling, so that states approach asymptotically stable fixed points.
* **Agreement with the trained loop matters more than state norm.** [arXiv 2610.31943](https://arxiv.org/abs/2610.31943) reports that Ouro without its loop-boundary normalization fails even though the state norm stays within a factor of about 2. The model's head commits to a wrong answer, not to an exploding vector.
* **Loops that extrapolate exist when the task's step is uniform.** The pointer-chasing model of Lecture 03 ran 8 loops after training on at most 4, at 99.8% accuracy.

The lab block makes the contraction argument concrete: with a small weight scale its relative change per loop shrinks geometrically, and with a large one it does not settle (Lecture 02's exercise).

## 4. The evaluation every looped model needs

Sweep the loop count at test time, below and above the training budget, and report the accuracy curve, not one number. For each task:

| Loops at test | 1 | … | \( R_{train} \) | \( 2R_{train} \) | \( 4R_{train} \) |
|---|---|---|---|---|---|
| Accuracy (mean ± spread over seeds) | | | | | |
| Mean relative state change in the last loop | | | | | |

A curve that rises and plateaus means extra loops are safe to offer. A curve that peaks and falls means the deployment must cap the loops at the peak and say so. A shrinking state change with a falling accuracy means the iteration converges to the wrong fixed point.

## 5. Exercise

**Exercise / pseudocode** (CPU with PyTorch):

1. **Worked example.** Run `torch_looped_task.py --steps 1500` (about 6 minutes for the looped model on a 2-thread CPU budget here) and fill the table of Section 4 for 1–8 loops.
2. **Guided variation.** Change the training to a *fixed* 4 loops for every hop count (the model must learn to stop moving after \( k \) hops) and repeat the sweep. Then remove the loop-boundary norm. Which change hurts extrapolation more?
3. **Independent transfer.** Add per-loop activation checkpointing (`torch.utils.checkpoint`) to the looped model, and measure peak memory and step time with and without it at 4, 8 and 16 training loops. Compare with the arithmetic of Section 1.

**Deliverable:** `training_report.md` with the sweep tables for each variant, the memory and time measurements, and a one-paragraph recommendation for the loop schedule of your own model. **Acceptance:** every number states the seed, steps, batch size and hardware; the recommendation cites a measured curve.

## Failure clinic and self-check

**Failure clinic:** a model trained at exactly 4 loops is advertised as "scalable test-time compute" without a loop sweep. Truncated backpropagation through one loop makes training cheap and the early loops untrained. Activation memory is budgeted from the parameter count. A loss spike appears every time the sampled loop count is large, and the learning rate is blamed.

1. **Why does sampling the loop count during training help at inference?** The block learns to produce useful states at many depths, not only at one.
2. **What does truncated backpropagation through the last loops cost in quality?** Early loops receive no direct gradient through the loop, so their behavior is shaped only indirectly.
3. **The accuracy peaks at 6 loops and falls at 12. What do you ship?** A loop cap at the peak, measured per task, unless you retrain for stability.
4. **Why are the TRM and HRM numbers not comparable to LLM benchmark numbers?** They are task-specific models trained on small puzzle datasets, not general models.

[Previous: what loops can compute](Lecture-03.md) · [Course index](README.md) · [Next: adaptive depth and exit gates](Lecture-05.md)
