# Lecture 01 — Why Loop? Depth, Parameters and Three Budgets

Account for what looping buys and costs in capacity, traffic and compute, for one real looped model on an edge GPU and one tiny block on a microcontroller.

**Prerequisites:** the [course overview](README.md) prerequisites. **Effort:** reading 1.5 hours, exercise 1.5 hours. **Hardware:** CPU. **Roles:** ML systems engineer, edge AI engineer.

**Misconception this lecture corrects:** "a looped model is a small model, so it is cheap to run." It is small in *bytes stored*. In *bytes moved per token* it can be as expensive as the unrolled model it imitates, because each sequential loop reads the shared weights again. Which of the two matters depends on the memory hierarchy, and it is a calculation you can do before downloading anything.

## 1. The construction

A standard transformer applies \( L \) different layers once. A looped transformer applies a block of \( k \) shared layers \( R \) times. Many designs add a non-looped *prelude* before the loop and a *coda* after it:

$$
h_0 = \text{prelude}(x), \qquad h_{r} = \text{block}(h_{r-1}, x) \;\; (r = 1..R), \qquad y = \text{coda}(h_R)
$$

The effective depth is \( \ell_{pre} + Rk + \ell_{coda} \), while only \( \ell_{pre} + k + \ell_{coda} \) layers are stored. The block usually also receives the input again at every loop (*input injection*, Lecture 02). The number of loops can be fixed in training and inference, sampled during training, or chosen per token at inference (Lecture 05).

## 2. Three budgets

| Budget | Unit | What looping does to it |
|---|---|---|
| Capacity | bytes resident (weights + KV cache + activations) | weights fall by about \( R \); a per-loop KV cache *rises* by \( R \) |
| Traffic | bytes moved from DRAM per generated token | rises by about \( R \), unless the block stays on chip or several loops share one read |
| Compute | FLOPs per token | rises by about \( R \) |

Batch-1 decoding of a transformer does about 1 FLOP per byte of weights read in 16-bit precision: one multiply-add (2 FLOPs) per two-byte weight. `decode_flops_per_token` and `decode_bytes_per_token` give 1.0 FLOP/byte for Ouro-1.4B at any loop count. GPUs need tens to hundreds of FLOPs per byte to become compute bound, so **at batch 1 a looped LM is bandwidth bound**, and the bandwidth cost scales with the loop count. [`labs/loop_cost.py`](labs/loop_cost.py) computes all three budgets from a configuration and states each result as a lower bound, not a prediction.

## 3. A real model: Ouro-1.4B

ByteDance's Ouro-1.4B ([arXiv 2510.25741](https://arxiv.org/abs/2510.25741)) has 24 shared layers looped `total_ut_steps = 4` times. Its `config.json` at revision `574fa66` gives hidden size 2048, MLP width 5632, 16 attention heads and **16 key-value heads** (no grouped-query sharing), head dimension 128, vocabulary 49,152 and untied embeddings. The modeling code adds two details the config does not state: four RMSNorms per layer (a "sandwich" around attention and MLP) and an exit gate \( \text{Linear}(2048, 1) \). With them, `param_count(OURO_1_4B)` gives **1,434,652,673 parameters, exactly the count in the published safetensors metadata**; `test_ouro_parameter_count_matches_published_metadata` asserts it.

**Tested here:**

```python
from loop_cost import OURO_1_4B, ORIN_NANO_8GB_SUPER, decode_bytes_per_token, kv_cache_bytes, lower_bound_seconds
for loops in (1, 2, 3, 4):
    c = OURO_1_4B.with_loops(loops)
    moved = decode_bytes_per_token(c, context=1024)["total"]
    print(loops, kv_cache_bytes(c, 4096, "per_loop") / 2**30, moved / 1e9, 1 / lower_bound_seconds(moved, ORIN_NANO_8GB_SUPER))
```

| Loops \( R \) | Effective depth | KV cache at 4K tokens (per-loop, BF16) | DRAM bytes per token (1K context) | Ceiling at 102 GB/s |
|---|---|---|---|---|
| 1 | 24 | 0.75 GiB | 2.87 GB | 35.5 tokens/s |
| 2 | 48 | 1.50 GiB | 5.54 GB | 18.4 tokens/s |
| 3 | 72 | 2.25 GiB | 8.21 GB | 12.4 tokens/s |
| 4 (default) | 96 | 3.00 GiB | 10.87 GB | 9.4 tokens/s |

The weights are 2.87 GB (2.67 GiB) in BF16 at every loop count. The ceiling column divides bytes by the Orin Nano 8GB's **peak** bandwidth (NVIDIA's 102 GB/s figure for the Super configuration), so real throughput will be lower; Lecture 09 measures it. Two observations frame the whole course:

* At four loops the per-loop KV cache at 4K context is **larger than the weights**. On an 8 GB device shared with the operating system, that, not the parameter count, decides the usable context length.
* Each loop costs a full pass of weight traffic. Doubling the loops roughly halves the token rate. The parameter count did not change.

## 4. A tiny block: the microcontroller case

The course's firmware block (`random_block(d=16, heads=2, ff=32)`) has 2,096 parameters, 8.4 KB in float32, and fits many times over in the ESP32-S3's 512 KB of internal SRAM. There, a loop re-reads weights from SRAM at core speed, and **depth costs only arithmetic**: looping is the cheapest way to buy depth on a device whose binding constraint is capacity. Lecture 10 measures the same block with its weights in flash (through the cache), in SRAM and in PSRAM, and shows how the cost per loop changes with where the weights live.

## 5. What a loop is worth

Parameters are not the whole story: a loop is not as good as a new layer. A 2026 iso-depth scaling study ([arXiv 2604.21106](https://arxiv.org/abs/2604.21106)) fits a recurrence-equivalence exponent \( \varphi = 0.46 \): \( r \) loops of a block are worth about \( r^{0.46} \) blocks of unique parameters. The authors report that at \( r = 4 \) a 410M looped model matches a 580M non-looped one, at a higher training compute. Their finding is a claim from one study, not a law, and the reasons loops still win in some settings, such as algorithmic generalization (Lecture 03) and tiny memory budgets (Lecture 10), are the subject of this course.

## 6. Exercise

**Exercise / pseudocode** (CPU):

1. **Worked example.** Reproduce the Section 3 table. Then compute the same numbers for Ouro-2.6B (48 layers, otherwise the same dimensions) and decide which loop counts fit beside a 2.5 GB operating-system reserve on an 8 GB device at 4K context.
2. **Guided variation.** Change `kv_heads` to 4 (grouped-query attention) and recompute. Which budget moved, and by how much? Then set `block_resident=True` and explain why it is unrealistic for this model on an Orin Nano but realistic in Section 4.
3. **Independent transfer.** Pick a looped or recursive model from Sources (Huginn-0125, a Mixture-of-Recursions checkpoint or one of your own) and build its three-budget table from its config and code, not from a blog post.

**Deliverable:** `budgets.md` with the tables, every input traced to a config line or code line, and one paragraph naming the binding budget on each target. **Acceptance:** the parameter count matches the published one (or the difference is explained by a named module), and every ceiling is labeled as a bound with its bandwidth source.

## Failure clinic and self-check

**Failure clinic:** parameters are counted from the config alone and miss sandwich norms or a gate. The KV cache is computed for one loop when the implementation keeps one per loop. A tokens-per-second estimate divides by FLOPs instead of bytes at batch 1. Peak bandwidth is presented as sustained bandwidth.

1. **Why does Ouro's KV cache grow with the loop count?** Its reference code keeps a separate cache per (loop, layer): index = loop × 24 + layer.
2. **Why is batch-1 decoding bandwidth bound even with four loops?** Each loop does about 2 FLOPs per 2 bytes read; the GPU's ridge point is far higher.
3. **When is looping almost free?** When the block stays in on-chip memory across loops, as on a microcontroller with a small block in SRAM.
4. **What does \( \varphi = 0.46 \) say in words?** In that study, four loops of a block were worth about 1.9 unique blocks in validation loss at matched compute.

[Course index](README.md) · [Next: lineage and anatomy of a looped block](Lecture-02.md)
