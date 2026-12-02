# Lecture 02 — Lineage and Anatomy of a Looped Block

Trace looped transformers from Universal Transformers to Ouro, and take one block apart: input injection, prelude and coda, loop-boundary normalization, state initialization and causality.

**Prerequisites:** [Lecture 01](Lecture-01.md). **Effort:** reading 2 hours, exercise 1.5 hours. **Hardware:** CPU. **Roles:** research engineer, ML systems engineer.

**Misconception this lecture corrects:** "a looped model is a normal model with a `for` loop around the layers." The loop is the easy part. Whether the loop is stable, whether extra loops help, and whether the original input is still visible after twenty iterations all depend on small design choices that the `for` loop hides.

## 1. Lineage in five steps

| Year | Work | What it added |
|---|---|---|
| 2016 | [Adaptive Computation Time](https://arxiv.org/abs/1603.08983) (Graves) | A learned halting probability per step, and a ponder cost, for recurrent networks |
| 2018 | [Universal Transformers](https://arxiv.org/abs/1807.03819) (Dehghani et al.) | One transformer block applied recurrently over depth, with per-position ACT halting |
| 2019 | [ALBERT](https://arxiv.org/abs/1909.11942) (Lan et al.) | Cross-layer parameter sharing in a BERT-style model, to cut parameters |
| 2019 | [Deep Equilibrium Models](https://arxiv.org/abs/1909.01377) (Bai, Kolter, Koltun) | The limit of infinite looping: solve for the fixed point \( h^* = f(h^*, x) \) directly, and differentiate through it implicitly |
| 2021 | [PonderNet](https://arxiv.org/abs/2107.05407) (Banino et al.) | A probabilistic halting distribution with a geometric prior (Lecture 05) |

Then came reasoning. Looped transformers were shown to emulate programs (2023), learn iterative algorithms (2023–2024) and match deeper models on reasoning tasks (2025), all covered in Lecture 03. Scale followed: Huginn-0125 (3.5B parameters, 800B tokens, [arXiv 2502.05171](https://arxiv.org/abs/2502.05171)) and Ouro (1.4B and 2.6B, 7.7T tokens, [arXiv 2510.25741](https://arxiv.org/abs/2510.25741)).

## 2. Anatomy

**Input injection.** If the block sees only \( h_{r-1} \), the input must survive many applications of the same nonlinear map. Most designs feed it back every loop, either by adding the embedded input, \( h_r = f(h_{r-1} + e) \) (the looped transformers of [Yang et al.](https://arxiv.org/abs/2311.12424)), or by combining input and state through a learned adapter, as Huginn's recurrent block does. [`labs/tiny_looped.py`](labs/tiny_looped.py) implements the additive form (`inject=True`).

**Prelude, recurrent core, coda.** Huginn embeds through a prelude, iterates a recurrent block, and decodes through a coda. In the 3.5B model the input passes through 2 prelude layers, the 4-layer recurrent block \( r \) times, and 2 coda layers. The non-looped ends let the model enter and leave a latent space in which iteration is useful. A controlled 2026 study ([arXiv 2610.23036](https://arxiv.org/abs/2610.23036)) reports that this prelude–recurrent–coda sandwich consistently improves context extraction and reasoning, that input injection mainly helps knowledge retrieval and context use, and that random state initialization and separate high/low-level recurrent states give mixed or negative returns at its scale.

**Normalization at the loop boundary.** In Ouro's released code (`modeling_ouro.py`, revision `574fa66`), the hidden state is RMS-normalized after every full pass over the 24 layers, and that normalized state enters the next loop. Each layer also has four RMSNorms (input and output of attention and of the MLP). A 2026 paper ([arXiv 2610.31943](https://arxiv.org/abs/2610.31943)) reports that removing the loop-boundary normalization from the released Ouro weights takes them to zero accuracy on a balanced binary task, without the state norm exploding. Its explanation is agreement between the loop a model was trained with and the loop it is run with. The lab block has an optional loop-boundary norm (`loop_norm=True`).

**State initialization.** The state can start from the embedding (Ouro, the lab block) or from noise (Huginn initializes its recurrent state randomly, which makes the model robust to where iteration starts). This is a training decision with an inference consequence: a model trained from noise expects noise.

## 3. Two properties to test before anything else

**A loop is a tied-weight stack.** Running block \( p \) \( R \) times must give exactly the same numbers as a stack of \( R \) layers that all hold \( p \), and different numbers if the layers hold different weights. `test_looping_is_an_unrolled_stack_with_tied_weights` checks equality to the last bit for three combinations of injection and loop norm. This is the test that catches a loop that accidentally reuses a stale state, skips injection on the first iteration, or normalizes in a different place than the unrolled reference.

**Causality survives looping.** Each loop is causal, so the composition is causal. Perturb the last token: no earlier output may change (`test_attention_is_causal`). A loop implementation that caches keys and values incorrectly breaks this property silently, which is why Lecture 06 tests decoding against full recomputation.

**Tested here:**

```python
import random
from tiny_looped import random_block, looped_forward, unrolled_forward
rng = random.Random(1)
x = [[rng.gauss(0, 1) for _ in range(16)] for _ in range(6)]
p = random_block(d=16, heads=2, ff=32, seed=0)
looped, residuals = looped_forward(p, x, loops=4, inject=True, loop_norm=True)
print(looped == unrolled_forward([p] * 4, x, inject=True, loop_norm=True))      # True
print([round(r, 3) for r in residuals])                                        # relative change per loop
```

## 4. Fixed points and convergence

If the block is a contraction in its state, iterating it converges to a fixed point regardless of the start, which is the DEQ view. `random_block(..., scale=0.05)` makes a strongly contractive block: with injection and the loop norm, its relative change per loop falls below \( 10^{-6} \) within 30 loops (`test_contractive_block_converges_and_exits_early`). Trained looped LMs are not globally contractive. A 2026 mechanistic analysis ([arXiv 2604.11791](https://arxiv.org/abs/2604.11791)) reports that in many studied models each layer of the cycle converges to its own fixed point, so the block follows a stable *cyclic* trajectory and attention behavior settles into stages. Whether a model's loop converges, cycles or diverges decides whether running it longer than trained can help (Lecture 04).

## 5. Exercise

**Exercise / pseudocode** (CPU):

1. **Worked example.** Run the Section 3 block. Then break the equivalence on purpose: skip the injection on the first loop in `looped_forward` only, and watch the test fail.
2. **Guided variation.** With `scale` from 0.05 to 2.0, record the relative change at loop 30 with and without `loop_norm`. Where does the loop stop converging, and does the norm move that point?
3. **Independent transfer.** Read Ouro's `OuroModel.forward` at revision `574fa66` and draw the data flow of one token through all four loops, marking every normalization, where each loop's output is kept and where the exit gate reads. Compare with Huginn's block structure from its paper.

**Deliverable:** `anatomy.md` with your data-flow drawing, the convergence table and the broken-equivalence test output. **Acceptance:** the drawing names every norm and cache index in Ouro's forward pass, and the table states the seed and block size.

## Failure clinic and self-check

**Failure clinic:** the looped implementation normalizes before injection while the reference normalizes after, and the unrolled test catches it only if it exists. A model trained with loop-boundary norms is evaluated without them. Random state initialization is used at inference for a model trained from embeddings. Convergence is checked on the mean of the state, which hides one diverging token.

1. **What does input injection protect against?** Losing the input after many applications of the same map; the block always sees the original evidence.
2. **Why test bit-for-bit equality with the unrolled stack?** The two compute identical operations in identical order, so any difference is a bug, not round-off.
3. **What does a DEQ compute that a looped transformer approximates?** The fixed point of the block, reached by a solver rather than a fixed number of iterations.
4. **Why does the loop-boundary norm in Ouro matter at inference?** The released weights were trained with it; reported ablations remove it and accuracy collapses.

[Previous: why loop?](Lecture-01.md) · [Course index](README.md) · [Next: what loops can compute](Lecture-03.md)
