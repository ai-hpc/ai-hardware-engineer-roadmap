# Lecture 11 — Looped Transformers as Filters

Train a looped transformer to predict the next measurement of a linear system it has never seen, score it against the Kalman filter that knows the system, and read what that comparison can and cannot tell you.

**Prerequisites:** [Lecture 03](Lecture-03.md); [Kalman Filters from Isaac Sim to Firmware](../../Track%20D%20-%20Robotics/Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/README.md), Lectures 04 and 07. **Effort:** reading 2 hours, exercise 3 hours (PyTorch, CPU). **Hardware:** CPU with PyTorch. **Roles:** research engineer, state-estimation engineer, robot learning engineer.

**Misconception this lecture corrects:** "a learned filter that matches the Kalman filter's error can replace it." Error is half of a filter's output. A Kalman filter also reports a covariance, which gates outliers and feeds downstream decisions (the Kalman course's Lecture 07). A learned predictor that reports no uncertainty fails that half of the contract, however low its error.

## 1. Why a transformer can filter at all

Two lines of work make the question precise:

* **Representation.** [Goel and Bartlett (arXiv 2312.06937)](https://arxiv.org/abs/2312.06937) construct, for any observable linear time-invariant system, a causally masked transformer that implements the Kalman filter up to an additive error bounded uniformly in time. Their reduction: softmax attention can exactly represent a Nadaraya–Watson kernel smoother with a Gaussian kernel, and that smoother closely approximates the Kalman filter. They extend it to measurement-feedback control that approaches LQG performance.
* **Learning across systems.** [Balim et al. (arXiv 2308.08536)](https://arxiv.org/abs/2308.08536) train a transformer on many different systems and evaluate it on unseen ones. They report that it adapts in context and matches the Kalman filter's optimal performance on linear systems, shows promise on non-i.i.d. noise, time-varying and nonlinear (quadrotor) systems, and fails on two identified problem classes.

[KalmanNet (arXiv 2107.10043)](https://arxiv.org/abs/2107.10043) takes the opposite route: it keeps the Kalman filter's structure and learns only the gain with a recurrent network, for partially known dynamics. On the looped side, [Looped World Models (arXiv 2606.18208)](https://arxiv.org/abs/2606.18208) refine a latent environment state with a parameter-shared block and report up to 100× parameter efficiency for world modeling, with depth that adapts to each prediction step.

## 2. The experiment

[`labs/torch_looped_filter.py`](labs/torch_looped_filter.py) (optional, PyTorch) draws a **new random system for every training sequence**: two states with a rotation-and-scaling transition matrix (spectral radius between 0.80 and 0.98), one output, and process and measurement noise variances drawn over 1.5 decades each. The model sees \( y_1 \dots y_t \) and predicts \( y_{t+1} \). It never sees \( A, C, Q \) or \( R \), so it has to identify the system and filter at the same time. The reference is the Kalman filter that *knows* the system, the optimal one-step predictor, so the score is \( \text{MSE}_{model} / \text{MSE}_{Kalman} \) on 2,000 held-out systems: **1.0 is optimal**.

**Measured here** (torch 2.13.0 on a CPU, 1,500 steps of batch 64, 32-step sequences, seed 0; one run per model):

| Model | Parameters | Overall | At t = 1 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| Looped: 1 layer × 4 loops, input injection | 52,353 | **1.41** | 1.64 | 1.77 | 1.45 | 1.38 | **1.26** |
| 1 layer, run once | 52,353 | 2.31 | 1.68 | 2.20 | 2.45 | 2.41 | 2.49 |
| 4 distinct layers | 202,305 | 1.40 | 1.60 | 1.70 | 1.41 | 1.32 | 1.41 |
| Predict the last observation | 0 | 5.41 | | | | | |

How to read it:

* **Loops bought the same quality as four times the parameters.** The four-loop single layer matches the four-layer stack overall (1.41 against 1.40), with a quarter of the parameters and the same compute per token.
* **Only the deeper models improve with context.** Their ratio falls as the sequence grows, which is in-context system identification at work. The single pass stays flat near 2.4.
* **Nobody beats the informed filter at the start.** At \( t = 1 \) every model is about 1.6× worse than the Kalman filter, which already knows the system's statistics. With one observation there is nothing to identify.
* **This is far from optimal and far from conclusive.** The models are tiny and briefly trained (Balim et al. report matching the Kalman filter on linear systems with their own, larger setup), there is one seed per model, and the looped model's lead over the stack at \( t = 32 \) (1.26 against 1.41) is within what a second seed could reverse.

## 3. What the comparison cannot tell you

* **No covariance, no consistency test.** NEES and NIS need a predicted covariance. Add a variance head (predict \( \log\sigma^2 \) with a Gaussian negative log-likelihood) before claiming a filter, then test it with the chi-square bands of the Kalman course.
* **No guarantee off-distribution.** The Kalman filter is optimal for every linear-Gaussian system by construction; the learned predictor is good on systems like its training draws. Test outside the training ranges: spectral radius 0.99, noise variances outside the 1.5 decades, a different state dimension.
* **No contract for timing or failure.** The firmware filter of the Kalman course runs in microseconds, rejects NaN and gates outliers. A learned predictor has none of that until someone engineers it.

The right use of a learned filter is therefore narrow: when the model is unknown and cannot be identified separately, as the in-context setting assumes, or as a component (a learned gain, or a learned measurement model) inside a filter whose covariance logic stays explicit.

## 4. Exercise

**Exercise / pseudocode** (CPU with PyTorch):

1. **Worked example.** Run `torch_looped_filter.py --steps 1500` and reproduce the table. Then run two more seeds and report means and spreads; decide which of the bullet points of Section 2 survive.
2. **Guided variation.** Test the trained models on systems outside the training distribution (spectral radius 0.99, noise variances ten times larger). Which model degrades most, and does the looped model's advantage in context grow or shrink?
3. **Independent transfer.** Add a variance head and train with the Gaussian negative log-likelihood. Compute NIS on held-out systems, normalized by the predicted variance, and test it against the chi-square band of the Kalman course's `consistency.averaged_band`. Is the learned predictor consistent?

**Deliverable:** `learned_filter.md` with the reproduced table with seed spreads, the out-of-distribution test and the consistency result of the variance head. **Acceptance:** every number states seeds, steps and the evaluation systems; the conclusion separates error from consistency.

## Failure clinic and self-check

**Failure clinic:** the Kalman reference is given different initial-state statistics from the simulator and looks worse than it is. The learned model is evaluated on the training systems. A single seed's 0.15 difference is reported as an architectural advantage. A learned predictor ships without a variance and its outputs are fused as if certain.

1. **Why is the Kalman filter the right reference here?** For a known linear-Gaussian system it is the optimal one-step predictor, so the ratio measures distance from optimal.
2. **Why do the deep models improve along the sequence and the single pass does not?** Identifying the system from data needs computation over the context; one shallow pass cannot do enough of it.
3. **What does Goel and Bartlett's construction show, and what does it not?** That a transformer *can represent* a Kalman filter to bounded error, not that training will find that solution.
4. **What must a learned filter add before it can be gated like a Kalman filter?** A calibrated predicted covariance, tested with NIS.

[Previous: a looped block in ESP32-S3 firmware](Lecture-10.md) · [Course index](README.md) · [Next: the 2026 frontier and capstone](Lecture-12.md)
