# Looped Transformers — Source Register

[Course overview](README.md) · [Lab guide](Lab-Guide.md)

**Checked: December 2, 2026.** Every arXiv identifier and title below was checked against its arXiv abstract page on that date, and claims are quoted from the abstracts or from the cited code. Model facts come from the pinned Hugging Face revision. Results labeled **measured here** were produced by this repository's labs; no paper result was reproduced here.

## Models and code

| Item | Pin | Facts used | Lectures |
|---|---|---|---|
| [ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) | revision `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` (last modified 2026-01-18), Apache-2.0 | `config.json`: 24 layers, `total_ut_steps` 4, hidden 2048, MLP 5632, 16 heads, 16 KV heads, head dim 128, vocab 49,152, untied embeddings, `early_exit_threshold` 1.0, `transformers_version` 4.55.0; safetensors: 1,434,652,673 BF16 parameters, 2,869,336,434 bytes; `modeling_ouro.py`: four RMSNorms per layer, loop-boundary norm, per-(loop, layer) KV cache index, all loops computed in `forward`, exit pdf and threshold rule | 01, 02, 05, 06, 09 |
| [ByteDance/Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B) | current card on the check date | 48 layers, otherwise the same dimensions; the card credits a merged KV-cache fix for `transformers` ≥ 4.56.0 while also recommending < 4.56.0 | 09 |
| Ouro-1.4B model card | as above | vLLM serves the model without adaptive exit and always runs the full loop count; fewer loops via `config.total_ut_steps` | 05, 09 |
| [Huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125) | model card on the check date | 3.5B-parameter latent recurrent-depth model trained for 800B tokens on AMD MI250X; per-token adaptive compute is zero-shot, not trained | 02, 04 |

## Hardware

| Item | Figure | Source | Lectures |
|---|---|---|---|
| Jetson Orin Nano 8GB, Super configuration | 102 GB/s memory bandwidth (68 GB/s originally), up to 67 INT8 TOPS, 1,024 CUDA cores and 32 Tensor Cores, 1.7 GHz CPU | [NVIDIA developer kit page](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/) | 01, 07, 09 |
| JetPack for Orin | 7.2.1 / Jetson Linux 39.2.1 (roadmap record, 2026-10-18); 39.2.2 / 7.2.2 listed on NVIDIA's downloads page on the check date | [Jetson compatibility record](../../../Phase%204%20-%20Track%20B%20-%20Nvidia%20Jetson/Compatibility.md) | 09 |
| ESP32-S3 | dual-core Xtensa LX7 up to 240 MHz, 512 KB internal SRAM, single-precision FPU, optional PSRAM on modules | Espressif ESP32-S3 datasheet; ESP-IDF 6.x as in the [Kalman course sources](../../Track%20D%20-%20Robotics/Kalman%20Filters%20from%20Isaac%20Sim%20to%20Firmware/Sources.md) | 01, 10 |

## Papers: foundations (checked identifiers)

| Paper | arXiv | Used for | Lectures |
|---|---|---|---|
| Graves, Adaptive Computation Time for Recurrent Neural Networks | [1603.08983](https://arxiv.org/abs/1603.08983) | halting | 02, 05 |
| Dehghani et al., Universal Transformers | [1807.03819](https://arxiv.org/abs/1807.03819) | recurrent depth with ACT | 02 |
| Lan et al., ALBERT | [1909.11942](https://arxiv.org/abs/1909.11942) | cross-layer sharing | 02 |
| Bai, Kolter, Koltun, Deep Equilibrium Models | [1909.01377](https://arxiv.org/abs/1909.01377) | fixed points | 02, 04 |
| Banino et al., PonderNet | [2107.05407](https://arxiv.org/abs/2107.05407) | geometric halting prior | 02, 05 |
| Schuster et al., Confident Adaptive Language Modeling | [2207.07061](https://arxiv.org/abs/2207.07061) | early exit, state propagation | 05 |
| von Oswald et al., Transformers learn in-context by gradient descent | [2212.07677](https://arxiv.org/abs/2212.07677) | LSA = GD construction | 03 |
| Giannou et al., Looped Transformers as Programmable Computers | [2301.13196](https://arxiv.org/abs/2301.13196) | programs in loops | 03 |
| Ahn et al., Transformers learn to implement preconditioned gradient descent | [2306.00297](https://arxiv.org/abs/2306.00297) | learned GD | 03 |
| Mohtashami et al., CoTFormer | [2310.10845](https://arxiv.org/abs/2310.10845) | budget-adaptive depth | 05 |
| Yang et al., Looped Transformers are Better at Learning Learning Algorithms | [2311.12424](https://arxiv.org/abs/2311.12424) | input injection, <10% parameters | 02, 03 |
| Raposo et al., Mixture-of-Depths | [2404.02258](https://arxiv.org/abs/2404.02258) | token routing | 05 |
| Elhoushi et al., LayerSkip | [2404.16710](https://arxiv.org/abs/2404.16710) | early exit, self-speculation | 05, 07 |
| Fan et al., Looped Transformers for Length Generalization | [2409.15647](https://arxiv.org/abs/2409.15647) | adaptive steps | 03 |
| Gatmiry et al., Can Looped Transformers Learn Multi-step Gradient Descent? | [2410.08292](https://arxiv.org/abs/2410.08292) | learned preconditioned GD | 03 |
| Bae et al., Relaxed Recursive Transformers | [2410.20672](https://arxiv.org/abs/2410.20672) | retrofitting, depth-wise LoRA, depth-wise batching | 05, 07, 08 |
| Geiping et al., Scaling up Test-Time Compute with Latent Reasoning (Huginn) | [2502.05171](https://arxiv.org/abs/2502.05171) | prelude/recurrent/coda, KV sharing, speculation | 02, 04, 06, 07 |
| Saunshi et al., Reasoning with Latent Thoughts | [2502.17416](https://arxiv.org/abs/2502.17416) | loops as latent CoT | 03 |
| Wang et al., Hierarchical Reasoning Model | [2506.21734](https://arxiv.org/abs/2506.21734) | tiny recursive reasoning | 04, 10 |
| Bae et al., Mixture-of-Recursions | [2507.10524](https://arxiv.org/abs/2507.10524) | token routing, recursion-wise caching, KV sharing | 05, 06, 07 |
| Jolicoeur-Martineau, Less is More: Recursive Reasoning with Tiny Networks (TRM) | [2510.04871](https://arxiv.org/abs/2510.04871) | 7M parameters, 45% ARC-AGI-1, 8% ARC-AGI-2 | 04, 10 |
| Wu et al., Parallel Loop Transformer | [2510.24824](https://arxiv.org/abs/2510.24824) | cross-loop parallelism, shared KV with G-SWA | 06, 07 |
| Zhu et al., Scaling Latent Reasoning via Looped Language Models (Ouro) | [2510.25741](https://arxiv.org/abs/2510.25741) | LoopLM, entropy-regularized exit, 7.7T tokens | 01–09 |
| McLeish et al., Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence | [2511.07384](https://arxiv.org/abs/2511.07384) | retrofit curriculum | 08 |

## Papers: filtering

| Paper | arXiv | Used for |
|---|---|---|
| Revach et al., KalmanNet | [2107.10043](https://arxiv.org/abs/2107.10043) | learned gain inside a Kalman filter |
| Balim et al., Can Transformers Learn Optimal Filtering for Unknown Systems? | [2308.08536](https://arxiv.org/abs/2308.08536) | in-context filtering across systems |
| Goel and Bartlett, Can a Transformer Represent a Kalman Filter? | [2312.06937](https://arxiv.org/abs/2312.06937) | the Transformer Filter construction |
| Lu et al., Looped World Models | [2606.18208](https://arxiv.org/abs/2606.18208) | looped world models |

The 2026 frontier papers are listed with dates and claims in [Lecture 12](Lecture-12.md), all checked on the same date.

## Measured here

| Result | Value | Conditions | Lecture |
|---|---|---|---|
| Ouro-1.4B parameter count from the cost model | 1,434,652,673, equal to the safetensors metadata | `loop_cost.OURO_1_4B` | 01 |
| Ouro-1.4B bandwidth ceilings | 35.5 / 18.4 / 12.4 / 9.4 tokens/s for 1–4 loops | 1K context, BF16, 102 GB/s peak (a bound, not a measurement) | 01, 07, 09 |
| Looped LSA vs gradient descent | max difference \( 2.0\times10^{-15} \) over 200 loops | `make_regression(20, 4, seed=5)`, step 0.5 × limit | 03 |
| Pointer chasing, trained on ≤ 4 hops | looped (52,744 params): 1.000 to 4 hops, 0.998 at 8; stack of 4 (202,696): 0.437 and 0.366 at 3 and 4 | torch 2.13.0 CPU, 1,500 steps, batch 64, seed 0, one run | 03 |
| In-context filtering, MSE / Kalman | looped 1×4: 1.41 (1.26 at t = 32); 1 layer: 2.31; 4 layers: 1.40; last observation: 5.41 | torch 2.13.0 CPU, 1,500 steps, batch 64, 2,000 held-out systems, seed 0, one run | 11 |
| Exit distribution worked example | β = 0.05: (0.000, 0.013, 0.721, 0.265), E = 3.25 loops | `halting.optimal_exit_distribution` | 05 |

Lecture text, lab code, fixtures and the C block are original teaching material.
