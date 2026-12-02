# Lecture 05 — Adaptive Depth and Exit Gates

Derive the exit distribution that halting gates produce and the depth allocation an entropy-regularized objective prefers, and see why adaptive exit is easy to train and hard to serve.

**Prerequisites:** [Lecture 04](Lecture-04.md); expected values and entropy. **Effort:** reading 2 hours, exercise 2 hours. **Hardware:** CPU. **Roles:** research engineer, inference runtime engineer.

**Misconception this lecture corrects:** "a model with an exit gate saves compute on easy tokens." Ouro's released reference code runs every loop for every token and only then chooses which loop's output to use. A gate saves compute only if the runtime actually stops, and stopping some tokens early breaks the uniform batches and KV caches that fast inference depends on.

## 1. From gates to an exit distribution

After loop \( t \) a gate outputs \( \lambda_t = \sigma(g^\top h_t) \), the probability of exiting at \( t \) given that the model has not exited yet. The probability of exiting exactly at \( t \) is

$$
p_t = \lambda_t \prod_{j<t} (1 - \lambda_j), \qquad p_R = \prod_{j<R}(1 - \lambda_j)
$$

so the last loop takes the remaining mass and \( \sum_t p_t = 1 \). This is the recursion in ACT and PonderNet, and it is what Ouro's `OuroForCausalLM.forward` computes (revision `574fa66`). [`labs/halting.py`](labs/halting.py) implements it (`exit_distribution`), its inverse, and the expected number of loops \( \sum_t t\,p_t \). `test_exit_distribution_matches_the_reference_recursion` checks a hand-worked four-loop case.

**Inference rules.** Ouro's code offers two. `exit_at_step` uses a fixed loop's output. `exit_threshold` uses the first loop whose cumulative exit probability reaches a threshold \( q \), and its released config sets \( q = 1.0 \), which in practice selects the last loop. Both rules are applied *after* all `total_ut_steps` loops have been computed for every token. The model card notes that vLLM does not support adaptive exit and always runs the full loop count. The documented way to actually run fewer loops is to set `total_ut_steps` lower in the config, for every token.

## 2. What the training objective asks for

Training weights each loop's loss \( L_t \) by \( p_t \). Ouro adds an entropy bonus so that the gate does not collapse onto one loop early in training:

$$
\min_p \; \sum_t p_t L_t - \beta H(p), \qquad H(p) = -\sum_t p_t \log p_t
$$

Its minimizer over the probability simplex has a closed form. With a Lagrange multiplier for \( \sum_t p_t = 1 \), stationarity gives \( L_t + \beta(\log p_t + 1) + \mu = 0 \), so

$$
p_t^* = \frac{e^{-L_t/\beta}}{\sum_s e^{-L_s/\beta}}
$$

a **Boltzmann distribution over depths**. As \( \beta \to 0 \) it puts all mass on the loop with the lowest loss; as \( \beta \to \infty \) it becomes uniform. Since \( -H(p) = \mathrm{KL}(p \,\|\, \text{uniform}) - \log R \), the entropy bonus is the same as a KL penalty toward a uniform prior. PonderNet instead uses a KL penalty toward a truncated geometric prior \( p_k \propto \lambda_p(1-\lambda_p)^{k-1} \), which favors early exit by construction. `test_entropy_regularized_optimum_is_boltzmann` checks the closed form against 600 random perturbations at three values of \( \beta \), and checks both limits.

**Worked example, tested here** (loss per loop 2.1, 1.4, 1.2, 1.25; `optimal_exit_distribution` and `expected_loops`):

| \( \beta \) | Exit distribution \( p^* \) over loops 1–4 | Expected loops |
|---|---|---|
| 0.05 | 0.000, 0.013, 0.721, 0.265 | 3.25 |
| 0.3 | 0.021, 0.213, 0.415, 0.351 | 3.10 |
| 2.0 | 0.181, 0.257, 0.284, 0.277 | 2.66 |

At low \( \beta \) a loss difference of only 0.05 (1.20 against 1.25) still leaves about a quarter of the mass on the worse loop. At high \( \beta \) the gate still puts 18% of its mass on loop 1, whose loss is far worse than the others.

## 3. Why serving adaptive depth is hard

A batch of tokens that exit at different loops leaves three systems problems:

* **Ragged compute.** A GPU kernel runs the whole batch through a loop. Tokens that have exited idle unless the runtime compacts the batch every loop, which is what *continuous depth-wise batching* does: new work fills the slots of exited tokens ([Relaxed Recursive Transformers, arXiv 2410.20672](https://arxiv.org/abs/2410.20672); [Mixture-of-Recursions, arXiv 2507.10524](https://arxiv.org/abs/2507.10524)).
* **Missing keys and values.** With a per-loop cache, a token that exited at loop 2 has no loop-3 and loop-4 entries, but later tokens in loop 4 attend to them. Options are to copy the exited token's state forward (as early-exit LMs like [CALM](https://arxiv.org/abs/2207.07061) do), to attend only among tokens active at that depth (MoR's recursion-wise caching), or to share one loop's cache across depths (Lecture 06).
* **A gate is a branch.** Data-dependent control flow defeats CUDA graph capture and static shapes; the runtime needs depth buckets or padding.

MoR makes depth a routing decision: lightweight routers assign each token a recursion depth (in expert-choice or token-choice style), and attention runs only among tokens still active at a depth. [LayerSkip](https://arxiv.org/abs/2404.16710) trains early exits in an ordinary stack and uses them for self-speculative decoding.

## 4. Gates are harder to train than they look

A 2026 diagnosis ([arXiv 2607.20519](https://arxiv.org/abs/2607.20519)) points out that one exit distribution serves two roles: it is the stopping rule at inference and the weighting of per-loop losses in training. It thus shapes the trajectory it is supposed to read out. The authors study this on synthetic tasks and on Ouro-1.4B and 2.6B. Another study ([arXiv 2609.35748](https://arxiv.org/abs/2609.35748)) reports that many tokens gain nothing from extra iterations and trains a model to spend them where they help. Read both before trusting a gate's choice as a measure of difficulty.

## 5. Exercise

**Exercise / pseudocode** (CPU):

1. **Worked example.** Fill the Section 2 table exactly. Then compute the PonderNet-style optimum (minimize \( \sum_t p_t L_t + \beta\,\mathrm{KL}(p \,\|\, \text{geometric}) \)), which is \( p^* \propto q_t e^{-L_t/\beta} \), and compare the expected loops for \( \lambda_p = 0.5 \).
2. **Guided variation.** Given gate outputs \( \lambda = (0.3, 0.4, 0.5, 0.6) \), the exit distribution is (0.30, 0.28, 0.21, 0.21) and the threshold rule picks loops 1, 2, 4 and 4 for \( q = 0.1, 0.5, 0.9, 1.0 \). Verify that with `threshold_exit`, then state the compute Ouro's reference code actually spends in each case.
3. **Independent transfer.** Design the runtime for adaptive exit at batch 32 on one GPU: how you compact the batch, what you do about the missing keys and values, and how many CUDA graphs you capture. Estimate the compute saved if the exit distribution has an expected 2.6 of 4 loops.

**Deliverable:** `adaptive_depth.md` with the tables, the PonderNet comparison and the runtime design with its compute estimate. **Acceptance:** the closed form is derived in your own words, and the runtime design names what happens to every token's KV entries at every loop.

## Failure clinic and self-check

**Failure clinic:** "adaptive" inference is benchmarked with a reference implementation that computes every loop, and the speedup is reported from the expected depth. A gate trained with \( \beta \) too high always exits uniformly. Early exit is enabled under CUDA graphs that were captured for the full depth. The cache for exited tokens is left empty, and later tokens attend to zeros.

1. **Why does \( \beta \to \infty \) give a uniform exit distribution?** The entropy term dominates, and entropy is maximal for the uniform distribution.
2. **What does Ouro's `exit_threshold = 1.0` select, and what does it compute?** Usually the last loop; it computes all four loops either way.
3. **Why is adaptive depth a scheduling problem?** Tokens leave the batch at different loops, so keeping the hardware busy requires refilling and compacting batches by depth.
4. **What are the two jobs of one exit distribution during training?** Choosing the readout loop and weighting each loop's loss, which also shapes the trajectory.

[Previous: training looped models](Lecture-04.md) · [Course index](README.md) · [Next: the KV cache of a looped model](Lecture-06.md)
