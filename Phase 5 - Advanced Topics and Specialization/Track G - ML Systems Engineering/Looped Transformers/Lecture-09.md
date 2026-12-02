# Lecture 09 — Ouro-1.4B on a Jetson Orin Nano 8GB

Plan and measure a looped LM on an 8 GB edge GPU: a memory ledger before download, tokens per second and quality against the loop count, and every number beside its bandwidth bound.

**Prerequisites:** [Lectures 01, 06 and 07](Lecture-01.md); the [Jetson compatibility record](../../../Phase%204%20-%20Track%20B%20-%20Nvidia%20Jetson/Compatibility.md); [LLM optimization on Jetson](../../../Phase%204%20-%20Track%20B%20-%20Nvidia%20Jetson/5.%20Application%20Development/5.%20ML%20and%20AI/llm-optimization-jetson/Guide.md). **Effort:** reading 1.5 hours, exercise 4–6 hours on the device. **Hardware:** Jetson Orin Nano 8GB developer kit; a PC for the ledger. **Roles:** edge AI engineer, inference runtime engineer.

**Misconception this lecture corrects:** "a 1.4B model obviously fits and runs well on an 8 GB Jetson." The weights fit. With four loops and a per-loop KV cache, the context length and the token rate are set by the loops, not by the parameter count, and the reference implementation computes every loop even when its exit gate says it could stop.

**Status in this repository:** the ledger and bounds below are computed here; the model was **not run on a Jetson here**. Every on-device number in this lecture is yours to measure.

## 1. The pinned model

| Item | Value | Source |
|---|---|---|
| Repository and revision | `ByteDance/Ouro-1.4B` at `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` (last modified 2026-01-18), Apache-2.0 | Hugging Face API |
| Parameters | 1,434,652,673 in BF16 (safetensors metadata); `model.safetensors` is 2,869,336,434 bytes | Hugging Face API |
| Architecture | 24 layers × `total_ut_steps` = 4 loops, hidden 2048, MLP 5632, 16 heads and 16 KV heads of dimension 128, vocabulary 49,152, untied embeddings, `early_exit_threshold` 1.0 | `config.json` at the revision |
| Code | custom (`trust_remote_code`): `modeling_ouro.py`, per-loop KV cache, a loop-boundary norm, exit gate, all loops computed in `forward` | the file at the revision |
| Paper | [arXiv 2510.25741](https://arxiv.org/abs/2510.25741): Ouro 1.4B and 2.6B, trained on 7.7T tokens | |

The model card notes three operational facts. vLLM serves the model but does not support adaptive exit and always runs `total_ut_steps` loops. Fewer loops are selected by setting `config.total_ut_steps`. The card recommends `transformers` below 4.56.0 (4.54.1 or earlier), while the 2.6B card also credits a merged KV-cache fix for compatibility with 4.56.0 and later. Pin the version you test and record it; do not assume the latest works. Remote code runs with your privileges: read `modeling_ouro.py` at the pinned revision before you set `trust_remote_code=True`.

## 2. The memory ledger, before download

All in BF16, batch 1, computed with [`labs/loop_cost.py`](labs/loop_cost.py):

| Item | Bytes | Notes |
|---|---|---|
| Weights | 2.87 GB (2.67 GiB) | the same at any loop count |
| KV cache per token | 192 KiB × loops | 8 KiB per (layer, loop) entry; 768 KiB at four loops |
| KV cache at 2K tokens | 0.375 GiB × loops | 1.5 GiB at four loops |
| KV cache at 4K tokens | 0.75 GiB × loops | 3.0 GiB at four loops |
| CUDA context, allocator pools, activations | measure | read `torch.cuda.max_memory_reserved()` and `tegrastats` |
| Operating system and desktop | measure | the 8 GB is shared with the CPU; headless boot frees memory |

With a 2.5 GB reserve for the system and runtime, \( 8 - 2.5 - 2.87 \approx 2.6 \) GB is left for the cache and activations. That is about 3.3K tokens at four loops, or 13K at one loop: an estimate to replace with your measured reserve. **Ouro-2.6B** (48 layers, otherwise identical) has 5.34 GB of BF16 weights and needs 8-bit or 4-bit weights to leave room for any cache on this device.

## 3. The speed bound

Batch-1 decoding is bandwidth bound (Lecture 01). At NVIDIA's **peak** 102 GB/s for the Orin Nano 8GB in its Super configuration, the ceilings are 35.5, 18.4, 12.4 and 9.4 tokens/s for one to four loops at a 1K context. Measured throughput will be below the ceiling. How far below tells you what else costs time: kernel launches (96 decoder-layer calls per token at four loops), synchronization, dequantization, and sustained bandwidth below peak.

## 4. The measurement

**Exercise / pseudocode, not run here:**

```python
import time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
REV = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
tok = AutoTokenizer.from_pretrained("ByteDance/Ouro-1.4B", revision=REV, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("ByteDance/Ouro-1.4B", revision=REV, trust_remote_code=True,
                                             torch_dtype=torch.bfloat16).to("cuda").eval()
for loops in (1, 2, 3, 4):
    model.config.total_ut_steps = loops          # check that the inner model reads it; the card shows this setting
    model.model.total_ut_steps = loops           # OuroModel caches the value at construction in this revision
    ids = tok("A short, fixed prompt for every run.", return_tensors="pt").to("cuda")
    torch.cuda.synchronize(); t0 = time.perf_counter()
    out = model.generate(**ids, max_new_tokens=128, do_sample=False)
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    print(loops, (out.shape[1] - ids["input_ids"].shape[1]) / dt, torch.cuda.max_memory_allocated() / 2**30)
```

`OuroModel.__init__` stores `self.total_ut_steps` from the config when the model is built, which is why the sketch sets both attributes: confirm in the code at your revision which one `forward` reads. Then measure properly:

* **Speed:** separate prefill from decode (time the first token separately), repeat each run five times, report the median and spread, and fix the power mode (`nvpmodel -q`) and clocks (`jetson_clocks`).
* **Memory:** peak allocated and reserved memory from PyTorch, and system memory from `tegrastats`, at 512, 2K and 4K prompt lengths for each loop count.
* **Quality against loops:** the model was trained with four loops. On a fixed held-out text, compute the per-token KL divergence between the next-token distributions at 1, 2 and 3 loops and those at 4 loops ([quality-measurement course](../Logprobs%2C%20Perplexity%20and%20KL%20Divergence/README.md)), and exact-match accuracy on a small fixed set of arithmetic prompts.
* **Energy:** `tegrastats` input power during decode, then joules per token.

| Loops | Ceiling (tokens/s) | Measured decode (tokens/s) | Measured / ceiling | Peak memory at 2K | KL to 4 loops | Accuracy | J/token |
|---|---|---|---|---|---|---|---|
| 1 | 35.5 | | | | | | |
| 2 | 18.4 | | | | | | |
| 3 | 12.4 | | | | | | |
| 4 | 9.4 | | | | 0 | | |

## 5. Exercise

1. **Worked example.** Fill the ledger with your measured reserve and find the longest prompt that fits at each loop count; then confirm one of them on the device.
2. **Guided variation.** Fill the measurement table. Explain the measured/ceiling ratio with a profile (Nsight Systems on the Jetson) of one decode step: kernel count, launch gaps, and the largest kernels.
3. **Independent transfer.** Quantize the weights to 8 bits with a method your runtime supports and repeat the table at one and four loops. Each loop re-applies the quantized block: does the KL to the BF16 model grow with the loop count?

**Deliverable:** `ouro_on_orin_nano.md` with the pinned versions (JetPack, CUDA, PyTorch, transformers, model revision), the ledger, the table, the profile and the quantization result. **Acceptance:** every measured number has its ceiling beside it, its power mode, its repetition count and its spread.

## Failure clinic and self-check

**Failure clinic:** `exit_threshold` is lowered and the speed does not change, because every loop is still computed. `total_ut_steps` is changed in the config after the model was built, and the model keeps running four loops. The 4K-token run is killed by the out-of-memory killer and the failure is attributed to the weights. A token rate is quoted without the power mode.

1. **Why does lowering `exit_threshold` not make the reference model faster?** It selects which computed loop's output to use; all loops are computed first.
2. **What limits the context length at four loops on this device?** The per-loop KV cache, 3 GiB at 4K tokens in BF16, beside 2.87 GB of weights and the system reserve.
3. **Why compare quality against the four-loop model, not against the dataset?** The question is how much running fewer loops than trained changes the model, which KL measures directly.
4. **Why might 8-bit weights hurt a looped model more than a stack?** The same quantization error is applied at every loop and can compound through the iteration.

[Previous: retrofitting](Lecture-08.md) · [Course index](README.md) · [Next: a looped block in ESP32-S3 firmware](Lecture-10.md)
