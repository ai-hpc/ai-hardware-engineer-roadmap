# Lecture 03 — What Loops Can Compute

See looped transformers as iterated programs: construct one linear attention layer that performs exactly one gradient-descent step, show that looping it performs exactly \( K \) steps, and measure a learned looped model extrapolating to more steps than it was trained on.

**Prerequisites:** [Lecture 02](Lecture-02.md); gradient descent for least squares. **Effort:** reading 2.5 hours, exercise 2 hours (plus an optional 10-minute PyTorch run). **Hardware:** CPU. **Roles:** research engineer, ML systems engineer.

**Misconception this lecture corrects:** "looping is a parameter-saving trick that makes models slightly worse." For problems with an iterative solution, the loop is the right inductive bias. One loop can implement one step of an algorithm, and more loops at inference run more steps. For knowledge recall, loops add little; the claims of Section 4 say where each holds.

## 1. A layer that is a gradient-descent step

In-context linear regression: the prompt holds \( N \) examples \( (x_i, y_i) \) and a query \( x_q \); the model must output a prediction for \( y_q \). Gradient descent on \( L(w) = \frac{1}{2N}\sum_i (w^\top x_i - y_i)^2 \) from \( w_0 = 0 \) with step \( \eta \) is

$$
w_{k+1} = w_k + \frac{\eta}{N}\sum_i r_i^{(k)} x_i, \qquad r_i^{(k)} = y_i - w_k^\top x_i
$$

Store each training token's residual \( r_j \) in its "y channel", and \( s = -w_k^\top x_q \) in the query's. Substituting \( w_{k+1} \) shows that one update rule moves every token at once:

$$
y_j \leftarrow y_j - \frac{\eta}{N}\sum_{i=1}^{N} y_i\,(x_i^\top x_j)
$$

That is **one layer of linear self-attention**: queries and keys are the \( x \) parts, values are the y channels, keys range over the training tokens only (the query is masked out), the scale is \( -\eta/N \), and the result is added to the residual stream. By induction, after \( K \) applications the training tokens hold \( y_i - w_K^\top x_i \) and the query holds \( -w_K^\top x_q \). This construction is from [von Oswald et al.](https://arxiv.org/abs/2212.07677); [`labs/looped_algorithms.py`](labs/looped_algorithms.py) implements both sides.

**Tested here:**

```python
from looped_algorithms import make_regression, gd_predictions, looped_lsa_predictions, least_squares_prediction, max_stable_step
xs, ys, xq, _ = make_regression(20, 4, seed=5)
eta = 0.5 * max_stable_step(xs)                         # 2 / lambda_max(X^T X / N) is the stability limit
lsa = looped_lsa_predictions(xs, ys, xq, [eta] * 200)   # the same layer, looped 200 times
gd = gd_predictions(xs, ys, xq, [eta] * 200)
print(max(abs(a - b) for a, b in zip(lsa, gd)))         # 2.0e-15
```

| Step size | Error after 1 loop | 10 loops | 50 loops | 200 loops |
|---|---|---|---|---|
| \( 0.5 \times \) limit | 0.83 | \( 6.3\times10^{-4} \) | \( 9.4\times10^{-8} \) | \( 1.1\times10^{-15} \) |
| \( 0.8 \times \) limit | 0.38 | \( 5.0\times10^{-4} \) | \( 4.7\times10^{-13} \) | 0 |
| \( 1.1 \times \) limit | 0.08 | 0.79 | \( 1.2\times10^{3} \) | \( 8.8\times10^{14} \) |

The error is measured against the least-squares prediction. Three lessons are in the table:

* **More loops at inference keep helping** as long as the iteration converges. This is the clean version of "test-time compute by looping".
* **The same loop diverges** when the step exceeds the stability limit \( 2/\lambda_{max}(X^\top X/N) \). A learned looped model has a step size baked into its weights; inputs that change the curvature can push it past its limit. Lecture 04 returns to stability.
* **Weight sharing fixes the step.** A stack of different layers can implement a *schedule* of steps; `test_untied_layers_implement_a_step_schedule` checks that too. [Gatmiry et al.](https://arxiv.org/abs/2410.08292) prove that for linear looped transformers trained on in-context regression, the global minimizer implements multi-step *preconditioned* gradient descent, with a preconditioner adapted to the data.

The equality is to round-off (\( 2\times10^{-15} \)), not bit-for-bit, because attention sums in a different order from the explicit update. The tests use a relative tolerance of \( 10^{-10} \).

## 2. Further results, as reported

| Claim | Source | Evidence type |
|---|---|---|
| A constant number of layers, looped, emulates a small instruction-set computer; a 13-layer looped transformer runs a calculator, basic linear algebra and backpropagation-based in-context learning | [Giannou et al., arXiv 2301.13196](https://arxiv.org/abs/2301.13196) | construction |
| Looped transformers with input injection match standard transformers on in-context data-fitting problems with under 10% of the parameters | [Yang et al., arXiv 2311.12424](https://arxiv.org/abs/2311.12424) | experiments |
| Looping with an adaptive number of steps greatly improves length generalization on tasks with iterative RASP-L solutions | [Fan et al., arXiv 2409.15647](https://arxiv.org/abs/2409.15647) | experiments |
| A \( k \)-layer model looped \( L \) times nearly matches a \( kL \)-layer model on addition, \( p \)-hop induction and math, and can simulate \( T \) steps of chain of thought with \( T \) loops | [Saunshi et al., arXiv 2502.17416](https://arxiv.org/abs/2502.17416) | theory and experiments |
| Ouro's advantage comes from better knowledge *manipulation*, not more knowledge *capacity* | [Ouro, arXiv 2510.25741](https://arxiv.org/abs/2510.25741) | controlled experiments |

## 3. Measured here: pointer chasing beyond the training depth

[`labs/torch_looped_task.py`](labs/torch_looped_task.py) (optional, PyTorch) builds random permutations of 8 nodes, given as 8 edge tokens plus a query, and asks for the node reached after \( k \) hops. The **looped model** runs one shared block \( k \) times (one loop per hop, input injection and a loop-boundary norm) and is trained only on \( k \le 4 \). The **baseline** is a stack of 4 distinct blocks that receives \( k \) as an input token. Both were trained for 1,500 steps of batch 64 on a CPU (torch 2.13.0, seed 0); the evaluation draws 2,000 fresh permutations per hop count.

| Model | Parameters | Accuracy at k = 1, 2, 3, 4 (trained) | k = 5, 6, 7, 8 (never trained) |
|---|---|---|---|
| Looped, 1 block | 52,744 | 1.000, 1.000, 1.000, 1.000 | 1.000, 0.999, 0.997, 0.998 |
| Stack of 4 blocks | 202,696 | 1.000, 0.997, 0.437, 0.366 | not applicable |

The looped model learned one hop per loop and kept doing it for twice as many loops as it had ever run. In the same budget, the stack, with four times the parameters, did not learn three- and four-hop chasing at all. Read the result with its limits: one seed, a short budget, a task chosen because it has an iterative solution, and a looped model that is *told* how many loops to run. With longer training the stack may well learn the task in its range; it cannot run more layers than it has.

## 4. When loops do not help

Facts must be stored somewhere, and a loop adds no storage. Iso-parameter comparisons in Lecture 01 put a loop at roughly half a unique block in loss at matched compute. A 2026 study of post-trained looped models ([arXiv 2609.35748](https://arxiv.org/abs/2609.35748)) reports steeper accuracy gains per doubling of decoding compute, but lower accuracy than the non-looped baseline at matched compute, because many tokens do not benefit from extra iterations. Looping pays off where the problem is iterative and the memory budget is tight; elsewhere it is an expensive way to add depth.

## 5. Exercise

**Exercise / pseudocode** (CPU; PyTorch optional):

1. **Worked example.** Reproduce the Section 1 table. Then make the problem ill-conditioned (scale one input dimension by 10) and redo it: what happens to the number of loops needed?
2. **Guided variation.** Implement one Newton step for the same problem as a layer, which requires an inverse and is not linear attention. Explain why a looped *linear* attention layer is limited to (preconditioned) gradient methods.
3. **Independent transfer.** Run `torch_looped_task.py` with three seeds and `--train-hops 3`. Report accuracy at 1–8 hops for both models with mean and spread, and say whether the extrapolation result survives.

**Deliverable:** `loops_as_algorithms.md` with your tables and the seed-spread result. **Acceptance:** the identity is shown to round-off with the tolerance stated; the PyTorch results state seeds, steps, batch size and parameter counts.

## Failure clinic and self-check

**Failure clinic:** the query token is not masked from the keys, so its own y channel leaks into the update and the identity fails after the first loop. The step size is chosen above the stability limit and "more loops" makes the model worse. An extrapolation claim is made from one seed. A looped model is compared with a stack trained on different data.

1. **Why must the query be excluded from the keys?** Its y channel holds \( -w_k^\top x_q \), which is not a training residual; including it adds a term gradient descent does not have.
2. **What sets how many loops a looped GD layer needs?** The condition number of \( X^\top X/N \) and the step size, exactly as for gradient descent.
3. **Why can the looped pointer chaser run 8 hops when trained on 4?** It learned a step that is the same at every hop; the stack learned a fixed computation per layer.
4. **When is looping the wrong tool?** When the task is recall-heavy and memory is not the constraint: a loop adds computation, not storage.

[Previous: lineage and anatomy](Lecture-02.md) · [Course index](README.md) · [Next: training looped models](Lecture-04.md)
