# Lecture 06 — The KV Cache of a Looped Model

Decide what a looped model caches during decoding. Keep one cache per loop (exact), share one loop's cache across loops (approximate) or keep a fixed-size state, and account for capacity and traffic separately.

**Prerequisites:** [Lecture 05](Lecture-05.md); the KV cache of an ordinary transformer. **Effort:** reading 2 hours, exercise 2 hours. **Hardware:** CPU. **Roles:** inference runtime engineer, ML systems engineer.

**Misconception this lecture corrects:** "sharing the KV cache across loops makes a looped model as cheap to decode as a normal one." Sharing cuts the bytes *stored*. Each loop still attends over the shared cache, so the bytes *read* per token stay the same unless the loops are fused into one pass. Sharing also changes the function the model computes, so it is a model change, not a cache optimization.

## 1. What exact decoding requires

At loop \( r \) and layer \( \ell \), the attention of the new token needs the keys and values that every earlier token produced *at the same loop and layer*. Exact decoding therefore keeps one cache per (loop, layer) pair. Ouro's reference code does exactly that: its cache index is `current_ut * num_hidden_layers + layer_idx`, with `max_cache_size = layers × total_ut_steps` (`modeling_ouro.py`, revision `574fa66`).

[`labs/tiny_looped.py`](labs/tiny_looped.py) has a token-by-token `LoopedDecoder` with two policies. `test_per_loop_kv_cache_is_exact_and_sharing_is_an_approximation` asserts:

* **per-loop**: decoding token by token reproduces the full-sequence looped forward pass to 12 decimal places;
* **shared-first**: every loop after the first attends to the *first* loop's keys and values for earlier tokens. Its outputs differ from the exact ones by more than \( 10^{-6} \) on the test block, it stores one third as many vectors at three loops, and at one loop it is identical to the exact model.

## 2. The policies in the literature

| Policy | What is cached | Exact? | Reported by |
|---|---|---|---|
| Per loop | K/V for every (loop, layer) | yes | Ouro reference code |
| Recursion-wise caching | per recursion step, only for tokens still active at that depth | yes, for its own routing | [Mixture-of-Recursions](https://arxiv.org/abs/2507.10524) |
| Recursive KV sharing | the first recursion's K/V, reused by later recursions | no | MoR: cuts memory and skips deeper-recursion work at prefill; may mismatch |
| First-loop KV + gated sliding-window attention | first loop's K/V globally, plus a local window per loop | no | [Parallel Loop Transformer](https://arxiv.org/abs/2510.24824) |
| One gated KV cache per layer, updated across loops | a fixed-size state per layer | no | [MELT](https://arxiv.org/abs/2605.07721), which decouples memory from reasoning depth |
| KV cache sharing at inference | caches shared across recurrence steps | no | [Huginn](https://arxiv.org/abs/2502.05171) lists it among the savings its architecture allows |
| K/V as memory across loops | keys and values from other loops and depths, read selectively | by design | [Mixture-of-Loops Transformer](https://arxiv.org/abs/2611.34923) |

MoR's own guidance is that recursion-wise caching is generally preferred when tokens are routed selectively, and recursive sharing when memory is the priority and prefill time dominates. Every non-exact row is trained or evaluated for the approximation. Applying one to a model trained with per-loop caches, such as Ouro, is an experiment that needs a quality gate (Lecture 08), not a drop-in optimization.

## 3. Capacity and traffic, computed

`loop_cost.kv_cache_bytes` counts bytes stored; `loop_cost.kv_read_bytes` counts bytes read to decode one token. For Ouro-1.4B in BF16 (16 KV heads of dimension 128, so 8 KiB per (layer, loop) entry):

| Policy at 4 loops | Stored per token | Stored at 4K tokens | Read per token at 1K context |
|---|---|---|---|
| Per loop | 96 entries, 768 KiB | 3.00 GiB | 0.81 GB |
| Shared (first loop) | 24 entries, 192 KiB | 0.75 GiB | 0.81 GB |
| Shared, loops fused in one pass | 24 entries, 192 KiB | 0.75 GiB | 0.20 GB |

`test_looping_scales_kv_capacity_but_sharing_does_not_save_traffic` asserts the first two columns' ratio and the equality of the reads. On an 8 GB device the capacity column decides the longest context you can serve; on any device the read column, together with the weights, decides the token rate. Grouped-query attention (fewer KV heads) shrinks both, and Ouro does not use it.

## 4. Exercise

**Exercise / pseudocode** (CPU):

1. **Worked example.** Reproduce the Section 3 table with `loop_cost`, then extend it to 8K, 16K and 32K tokens. At which context length does each policy stop fitting beside 2.87 GB of weights and a 2.5 GB reserve on an 8 GB device?
2. **Guided variation.** In `LoopedDecoder`, implement "last-step" caching (keep only the final loop's K/V for earlier tokens) and measure its output difference from the exact model at 2, 3 and 4 loops. Which approximation is closer here, first-loop or last-loop, and is that a property of this block or a general one?
3. **Independent transfer.** Read the MELT abstract and paper and write down its state-update equation. Compute its cache bytes for Ouro's dimensions, and state what it would take (training, not only inference) to use it with Ouro.

**Deliverable:** `kv_policies.md` with the extended capacity table, the last-step experiment and the MELT analysis. **Acceptance:** each policy is labeled exact or approximate with a test or a citation, and capacity and traffic are never merged into one number.

## Failure clinic and self-check

**Failure clinic:** a runtime allocates the KV cache for `num_hidden_layers` instead of `num_hidden_layers × total_ut_steps` and overwrites loop 1's entries with loop 2's. A memory saving from cache sharing is reported as a latency saving. Shared caching is enabled on a model trained without it and evaluated only on perplexity of short prompts.

1. **Why does exact decoding need one cache per loop?** At loop \( r \) the new token attends to what earlier tokens computed at loop \( r \), which differs from loop 1.
2. **Shared caching saves 75% of KV memory at four loops. Why not 75% of KV reads?** Each loop still reads the shared cache unless the loops run fused in one pass.
3. **When is shared caching exact?** With one loop, or for a model trained with it, for which it is simply the model's definition.
4. **What decides the maximum context on an Orin Nano 8GB for Ouro-1.4B?** The per-loop KV cache beside the weights and the system reserve, not the parameter count.

[Previous: adaptive depth](Lecture-05.md) · [Course index](README.md) · [Next: decode speed](Lecture-07.md)
