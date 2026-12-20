# Measured Case Study: Low-Bit Qwen3-8B on One RTX 5090

**Collection:** [Hardware-Aware LLM Quantization](README.md) | **Pairs with:** [Module 01](Lecture-01.md) · [Module 05](Lecture-05.md) · [Module 08](Lecture-08.md) · [Module 12](Lecture-12.md)

About twenty quantization methods were applied to one dense 8B model and scored against one reference with one
KL-divergence protocol on one consumer Blackwell GPU. Use the measurements to practise reading quality, bytes,
speed and published claims together.

**Layer mapping:** numerical representation, kernel dispatch and runtime (L4–L6). **Roles:** inference systems,
model compression and GPU runtime engineering. **Prerequisites:** [Module 01](Lecture-01.md) (bytes and
rooflines), [Module 02](Lecture-02.md) (scales and storage), [Module 05](Lecture-05.md) (calibration),
[Module 08](Lecture-08.md) (KL, perplexity and top-1) and the
[masked quality-metrics lab](../Logprobs,%20Perplexity%20and%20KL%20Divergence/Lab-01-Masked-Quality-Metrics.md).
**After this:** [Module 12](Lecture-12.md) for the reproducibility record and the GPU route of the
[capstone](Lecture-13.md). **Effort:** 60–90 minutes to read; about 2 hours for exercises E1–E4, which need
only Python 3; the optional GPU reproduction (E5) has its own setup time and stopping rule.

## Evidence labels

| Label | Meaning on this page |
|---|---|
| **Measured here** | produced and scored by the course author on one rented RTX 5090, 8–10 December 2026 |
| **Third-party file, measured here** | a file someone else published, scored with the same protocol: GSQ, Unsloth, and community OmniQuant, AQLM and BiLLM checkpoints |
| **Style approximation** | a published idea implemented with our own code, not the official method: the QuIP-style and SpinQuant-style rows |
| **Analytical** | arithmetic on the measurements or on documentation and source code, with no run or profiler trace behind it |
| **Unverified claim** | a number from a source readers cannot check, used only as an audit exercise |

Every number comes from the run record [qwen3-8b-rtx5090-2026-12.json](labs/qwen3-8b-rtx5090-2026-12.json).
[qwen3_case_study.py](labs/qwen3_case_study.py) regenerates each table on this page from it, and the numbers
the prose quotes. The lab tests fail if a table or one of those numbers no longer matches the record. From
`labs/`, run `python3 qwen3_case_study.py --tables --check` to print them and check the page.

**Not measured:** downstream task accuracy, chat or reasoning behaviour, quality beyond context 512, serving
at batch > 1, other engines such as vLLM, power and DRAM counters. One model and English text only.

---

## 1. Why this case belongs in a hardware course

The course's 27B case uses publisher-reported numbers. This one was measured end to end, on the GPU class the
course targets (`sm_120`). It answers three hardware questions:

1. At batch 1, does a smaller file decode proportionally faster? No (§5).
2. Can the target runtime execute the format at all? Several cannot, according to their documentation or
   source code (§5.6).
3. Does the method fit on the GPU? Full quantization-aware training of all weights would not (analytical), and
   one method's documented recipe asks for an 80 GB card (§5.6).

It also asks one methodological question: should a published number be trusted before it is reproduced (§6)?

## 2. What was run

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5090, 32 GB GDDR7, driver 620.73.04, CUDA toolkit 13.0.88, one rented cloud instance |
| Power and clocks | one `nvidia-smi` snapshot on 10 December showed a 450 W power limit (the reference board is rated 575 W); clocks and power during the runs were not logged |
| Model | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) at `b968826d…`, the post-trained model; [Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base/tree/49e3418fbbbca6ecbdf9608b4d22e5a407081db4) at `49e3418f…` only for the claim audit in §6 |
| Runtime | llama.cpp as bundled in [MACaQ at `7bf8e76`](https://github.com/huawei-csl/MACaQ/tree/7bf8e7642d9f47536f552881e1c2e2afc15a6bba), built for CUDA architecture 120, for every llama.cpp row |
| Python stack | torch 2.11.0, transformers 4.57.6, llm-compressor 0.11.0, compressed-tensors 0.16.0 |
| Evaluation text | the wikitext-2 raw test set, sha256 in the record |
| Calibration, held-out and distillation text | three disjoint fineweb-edu `sample-10BT` document sets: [ids, assembly rule and sha256](labs/qwen3-8b-rtx5090-2026-12-doc-ids.json) |

**Third-party files.**
- The [GSQ](https://huggingface.co/ISTA-DASLab/Qwen3-8B-GGUF-GSQ/tree/5605b36840bc26d62b34a6adb518109f55c412d2)
  and [Unsloth](https://huggingface.co/unsloth/Qwen3-8B-GGUF/tree/a6adef130ffb23ddaf1a62fec9dced968c9bc482)
  GGUFs were fetched from `main`. Their sha256 was recorded at download and matches the Hub's hashes at the
  revisions linked here.
- The community OmniQuant, AQLM and BiLLM checkpoints are pinned by the revision recorded at download. The
  record lists each one.

**Not recorded:** the RCO, BiLLM and MACaQ-R code commits; the fineweb-edu dataset revision (the documents are
identified by id instead); GPU clocks.

## 3. One scoring protocol (tested here)

These commands ran at the pinned build:

```bash
# once: save the F16 reference over the first 100 chunks at context 512
llama-perplexity -m qwen3-8b-f16.gguf -f wiki.test.raw -c 512 -ngl 99 --chunks 100 --kl-divergence-base f16.kld
# for every candidate file
llama-perplexity -m candidate.gguf --kl-divergence-base f16.kld --kl-divergence -c 512 -ngl 99
llama-perplexity -m candidate.gguf -f wiki.test.raw -c 512 -ngl 99
llama-bench -m candidate.gguf -ngl 99 -p 512 -n 128 -r 3 -o json
```

**The metrics.**
- **KLD** (primary): mean KL(F16 ‖ candidate) in nats, over 100 chunks × 255 scored tokens = 25,500 positions.
  It measures how far the candidate's next-token distribution moves from the reference on identical prefixes,
  whatever the text.
- **Top-1:** how often the two models agree on the most likely token.
- **Perplexity:** over the whole wikitext-2 test set, and over held-out fineweb-edu text, at context 512.
- **Speed:** llama-bench prefill of 512 tokens and decode of 128 tokens, at batch 1 from an empty context. Its
  decode loop feeds tokens without sampling.

**Three scoring paths, one reference.** Methods that do not produce llama.cpp files were scored two other ways.
Each path's floor was measured with the decoder linears left unquantized:

| Scoring path | Used for | Floor row | Floor KLD |
|---|---|---|---:|
| native | llama.cpp, MACaQ, GSQ and Unsloth GGUF files | F16 reference | 0 (by construction) |
| exported | a method's dequantized linears written into an F16 GGUF template | Template: F16 linears, Q4_K embedding, Q6_K head | 0.0017 |
| in-process | a Python model on the same tokens, against llama.cpp's saved F16 logits | BF16, no quantization (path floor) | 0.000735 |

- The exporter writes a method's dequantized linears into an F16 GGUF template. That template keeps an imatrix
  Q4_K token embedding and a Q6_K output head, like the I-quant files. So the exported floor of 0.0017 is the
  cost of those two tensors, and every exported row includes it. A no-op round trip left all 399 tensors
  unchanged.
- GPTQ was scored on both the exported and the in-process path. The two agree within 0.0024 KLD at int3,
  0.0015 at int4 and 0.0085 at int2.
- Compare rows across paths only with these floors in mind.

**Calibration.**
- AWQ, GPTQ, the QuIP-style and SpinQuant-style rows, W8A8 SmoothQuant and GPTQ, and RCO used the same 128
  windows of 512 tokens from the calibration text. The RTN rows used none.
- llama.cpp's imatrix (used by the I-quant files, the mixes and the exporter template) and MACaQ's GGUF runs
  took 128 chunks of 512 tokens from the same text.
- BiLLM's loader took 128 samples of 512 tokens from it.
- MACaQ's W4A4 loader cut the same 92,661 tokens into 46 chunks of up to 2,048 tokens.
- Distillation trained on a separate document set (§7).
- Third-party files were calibrated by their publishers on data we do not know.

**Size.** `bpw (linears)` counts bits per weight over the 252 decoder linear layers. Asymmetric integers with
group 128, an fp16 scale and a b-bit zero point cost b + (16 + b)/128: 2.1406 for int2, 3.1484 for int3,
4.1563 for int4. MXFP4 costs 4 + 8/32 = 4.25. MACaQ's W4A4 stores extra vectors and reaches 4.2531. File size
also includes embeddings, the output head, norms and metadata (exercise E1).

**Uncertainty.**
- llama.cpp's ± treats the 25,500 scored tokens as independent, but tokens in one chunk are correlated.
- llama.cpp prints a running mean after each chunk, so per-chunk means can be recovered up to print rounding.
  The record stores them.
- Chunk-level standard errors are 1.3–4.5× llama.cpp's token-level ones (median 1.6×). For GSQ Q2_K, llama.cpp
  reports 0.0028 and the chunk-level estimate is 0.0044.
- The ratio shows how strongly errors cluster within chunks. It is largest for the broken int2 and ~1-bit files,
  and for four files where one chunk (98) is 3–6× the median KLD.
- Comparisons below therefore resample the 100 chunks in pairs (2,000 bootstrap resamples, fixed seed).
  Adjacent chunks can share an article, so even these intervals may be optimistic.

**Speed.**
- Each file ran three repetitions back to back. They were not interleaved with other files.
- Decode repetitions differ by at most 2.2%.
- Three MACaQ files rebuilt and benchmarked on another day decoded within 0.5% of the first run.
- The first prefill repetition was always 12.7–24.0% slower than the median. We did not investigate why, and
  report medians.

## 4. Results

### 4.1 Native llama.cpp files: quality, bytes and speed

Speeds are medians of three repetitions in tokens per second. "—" marks files that were not benchmarked.

| File | Producer | bpw (linears) | File GB | Embedding / head | KLD | Top-1 | Wikitext PPL | Prefill tok/s | Decode tok/s |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| F16 reference | control | 16.00 | 16.39 | F16 / F16 | 0 (reference) | 100.0% | 10.11 | 13,986 | 101.3 |
| Q8_0 | ours | 8.50 | 8.71 | Q8_0 / Q8_0 | 0.0019 | 97.8% | 10.14 | 14,752 | 173.0 |
| Q6_K | ours | 6.56 | 6.73 | Q6_K / Q6_K | 0.0063 | 96.4% | 10.18 | 11,246 | 198.6 |
| Q4_K_M (imatrix) | ours | 4.79 | 5.03 | Q4_K / Q6_K | 0.028 | 92.8% | 10.24 | — | — |
| MACaQ-R Q4_K_M | ours | 4.79 | 5.03 | Q4_K / Q6_K | 0.029 | 92.7% | 10.28 | — | — |
| IQ4_XS (imatrix) | ours | 4.25 | 4.56 | Q4_K / Q6_K | 0.038 | 92.0% | 10.26 | 15,421 | 283.9 |
| MACaQ IQ4_XS (2 sweeps) | ours | 4.25 | 4.56 | Q4_K / Q6_K | 0.025 | 93.4% | 10.26 | 13,759 | 241.9 |
| Q3_K_M (imatrix) | ours | 3.85 | 4.12 | Q3_K / Q6_K | 0.094 | 87.5% | 10.62 | 12,485 | 272.0 |
| Unsloth Q3_K_M | third-party file | 3.85 | 4.12 | Q3_K / Q6_K | 0.091 | 87.7% | 10.60 | 12,444 | 272.0 |
| GSQ Q3_K_M | third-party file | 3.85 | 4.12 | Q3_K / Q6_K | 0.050 | 91.0% | 10.44 | 12,484 | 271.8 |
| IQ3_XXS (imatrix) | ours | 3.06 | 3.53 | Q4_K / Q6_K | 0.189 | 82.2% | 11.10 | 15,132 | 322.3 |
| MACaQ IQ3_XXS (2 sweeps) | ours | 3.06 | 3.53 | Q4_K / Q6_K | 0.127 | 85.5% | 10.84 | 13,515 | 271.0 |
| Q2_K (imatrix) | ours | 2.95 | 3.28 | Q2_K / Q6_K | 0.242 | 80.1% | 11.27 | 10,535 | 304.9 |
| Unsloth Q2_K | third-party file | 2.95 | 3.28 | Q2_K / Q6_K | 0.239 | 79.8% | 11.34 | 10,514 | 304.1 |
| GSQ Q2_K | third-party file | 2.95 | 3.28 | Q2_K / Q6_K | 0.157 | 84.6% | 11.16 | 10,498 | 304.0 |
| IQ2_M (imatrix) | ours | 2.71 | 3.05 | IQ3_S / Q5_K | 0.283 | 78.6% | 11.59 | 9,674 | 332.2 |
| IQ2_XS (imatrix) | ours | 2.31 | 2.88 | Q4_K / Q6_K | 0.585 | 69.8% | 14.61 | 12,302 | 362.0 |
| MACaQ IQ2_XS (2 sweeps) | ours | 2.31 | 2.88 | Q4_K / Q6_K | 0.405 | 74.9% | 12.85 | 11,109 | 293.3 |
| MACaQ IQ2_XS (4 sweeps) | ours | 2.31 | 2.88 | Q4_K / Q6_K | 0.393 | 75.2% | 12.87 | 11,165 | 292.4 |
| IQ2_XXS (imatrix) | ours | 2.06 | 2.66 | Q4_K / Q6_K | 0.955 | 62.4% | 19.64 | 15,847 | 377.8 |
| MACaQ IQ2_XXS (2 sweeps) | ours | 2.06 | 2.66 | Q4_K / Q6_K | 0.634 | 68.4% | 15.14 | 14,058 | 309.8 |

### 4.2 Same format, different methods: asymmetric int, group 128

Cells read KLD / wikitext perplexity / top-1. QuIP-style rows were scored in-process (floor 0.000735). The
others are exported rows (floor 0.0017). OmniQuant's grid check of the stored weights failed, so its format is
assumed from the repository, not verified.

| Method | int2 (2.14 bpw) | int3 (3.15 bpw) | int4 (4.16 bpw) |
|---|---|---|---|
| RTN | 12.04 / 904,441 / 0.2% | 0.490 / 14.10 / 71.9% | 0.103 / 10.58 / 86.6% |
| AWQ | 7.89 / 15,240 / 4.1% | 0.313 / 12.27 / 77.2% | 0.066 / 10.56 / 89.4% |
| GPTQ | 2.33 / 72.65 / 42.1% | 0.246 / 11.65 / 80.6% | 0.056 / 10.49 / 90.6% |
| QuIP-style rotation + GPTQ (in-process) | 1.85 / 42.88 / 48.5% | 0.204 / 11.55 / 82.5% | 0.045 / 10.37 / 91.4% |
| OmniQuant (community checkpoint, format assumed) | 1.46 / 40.38 / 51.4% | 0.242 / 12.43 / 80.8% | — |
| KD: Block-AP only | 0.931 / 27.22 / 62.1% | 0.169 / 11.85 / 84.4% | — |
| KD: Block-AP + end-to-end | 0.586 / 15.72 / 67.9% | 0.135 / 10.51 / 85.3% | — |

### 4.3 Codebooks, mixed precision and ~1 bit

| Method | Producer | bpw (linears) | KLD | Wikitext PPL | Top-1 |
|---|---|---:|---:|---:|---:|
| AQLM 2-bit (community checkpoint) | third-party file | 2.31 | 0.461 | 14.20 | 73.7% |
| AQLM 3-bit (community checkpoint) | third-party file | 3.01 | 0.334 | 12.87 | 77.9% |
| RCO 2.5 bits | ours | 2.50 | 1.39 | 31.44 | 55.5% |
| RCO 2.75 bits | ours | 2.75 | 0.749 | 17.05 | 66.3% |
| RCO 3.0 bits | ours | 3.00 | 0.407 | 12.94 | 75.2% |
| RCO's GPTQ database, uniform 3-bit (control) | ours | 3.15 | 0.274 | 11.68 | 79.4% |
| BiLLM (our run) | ours | ~1.1 | 2.28 | 79.73 | 41.5% |
| BiLLM (community checkpoint) | third-party file | ~1.1 | 2.51 | 101.13 | 39.1% |

RCO picks 2, 3 or 4 bits per layer within a budget that includes the scales. At a 3.0-bit budget it averaged
2.85 code bits, with 28% of the weights at 2 bits, and scored 0.407. Files of about the same size did better:
IQ3_XXS at 3.06 bpw (0.189) and the 3-bit AQLM file at 3.01 (0.334). Its own uniform 3-bit database scores
0.274, but at 3.15 bpw, so that comparison is not at equal size.

### 4.4 Weights and activations (in-process)

| Method | Producer | Format | KLD | Wikitext PPL | Top-1 |
|---|---|---|---:|---:|---:|
| MACaQ W4A4 | ours | MXFP4 W4A4 | 0.114 | 10.88 | 86.3% |
| MACaQ W4A4, ablated | ours | MXFP4 W4A4 | 0.264 | 12.17 | 79.5% |
| MXFP4 RTN | ours | MXFP4 W4A4 | 0.237 | 11.43 | 80.4% |
| SpinQuant-style + MXFP4 | style approximation | MXFP4 W4A4 | 0.347 | 12.41 | 76.5% |
| SpinQuant-style rotations only | style approximation | BF16 | 0.0013 | 10.13 | 98.2% |
| W8A8 SmoothQuant | ours | int8 W8A8 | 0.044 | 9.97 | 90.5% |
| W8A8 RTN | ours | int8 W8A8 | 0.065 | 10.07 | 88.6% |
| W8A8 GPTQ | ours | int8 W8A8 | 0.065 | 10.09 | 88.8% |
| BF16, no quantization (path floor) | control | BF16 | 0.000735 | 10.11 | 98.5% |

MACaQ's W4A4 ran its backbone in float16 with TF32, as its command-line tool does. Its like-for-like control
is therefore the ablated row, not MXFP4 RTN (which ran in bf16).

### 4.5 Comparisons with intervals

Every row compares equal size and format, except the last, which crosses formats and scoring paths.

| Comparison | Baseline KLD | Candidate KLD | Change in KLD (95% interval) |
|---|---:|---:|---:|
| MACaQ vs imatrix IQ2_XXS | 0.955 | 0.634 | −33.7% (−38.4% to −27.0%) |
| MACaQ vs imatrix IQ2_XS | 0.585 | 0.405 | −30.8% (−34.2% to −26.7%) |
| MACaQ (4 sweeps) vs imatrix IQ2_XS | 0.585 | 0.393 | −32.8% (−35.1% to −30.1%) |
| MACaQ vs imatrix IQ3_XXS | 0.189 | 0.127 | −32.8% (−35.4% to −29.9%) |
| MACaQ vs imatrix IQ4_XS | 0.038 | 0.025 | −34.2% (−38.5% to −29.2%) |
| GSQ vs Unsloth Q2_K | 0.239 | 0.157 | −34.2% (−36.5% to −31.9%) |
| GSQ vs Unsloth Q3_K_M | 0.091 | 0.050 | −45.0% (−48.1% to −41.7%) |
| KD vs GPTQ int3 g128 | 0.246 | 0.135 | −45.0% (−46.8% to −43.2%) |
| KD vs GPTQ int2 g128 | 2.33 | 0.586 | −74.8% (−75.6% to −74.0%) |
| KD int3 (3.15 bpw, exported) vs MACaQ IQ3_XXS (3.06 bpw, native) | 0.127 | 0.135 | +6.6% (+2.9% to +10.4%) |

- **MACaQ:** at equal size and llama.cpp format it cut KLD by 31–34%. Every 95% interval lies between 26% and
  39%.
- **GSQ:** it kept exactly Unsloth's tensor-type layout and cut KLD by 34% at Q2_K and 45% at Q3_K_M.
- **Distillation (§7):** it cut GPTQ's KLD by 45% at int3 and 75% at int2.
- **Across formats:** KD int3 against MACaQ IQ3_XXS. KD's KLD is 6.6% (2.9% to 10.4%) higher, although its
  wikitext perplexity is the lower of the two (exercise E3).

### 4.6 What each method cost to produce

| Step | Time on the RTX 5090 |
|---|---:|
| imatrix (128 chunks of 512 tokens) | 52 s |
| llama.cpp IQ quantization, per file | 2.5–10.6 min |
| MACaQ GGUF, per file | 19.5–45.1 min |
| AWQ, per run | 4.2–4.3 min |
| GPTQ, per run | 8.3–8.5 min |
| QuIP-style rotation + GPTQ, per run | 69.6 min |
| BiLLM, our run | 61 min |
| KD teacher pass (shared by both bit widths) | 4.3 min |
| KD Block-AP, per bit width | 2.61–2.68 h |
| KD end-to-end, per bit width | 38.5–38.7 min |

MACaQ's GGUF runs peaked at 18.2 GiB of VRAM. Distillation's end-to-end stage peaked at 13.9 GiB.

## 5. What the speed numbers say (analytical)

### 5.1 Bytes per decoded token

- The F16 file is 16.39 GB and IQ2_XXS is 2.66 GB: 6.2× smaller, but only 3.7× faster at batch-1 decode.
- To compare bytes with speed, estimate the bytes read per token. That is the file minus the token-embedding
  table, which decoding only gathers one row of.
- That leaves 15.14 GB for F16 and 2.31 GB for IQ2_XXS. These are estimates, not DRAM counters; they ignore KV,
  activations and caches.
- The IQ2_XXS file keeps its output head at Q6_K (we set it by flag). That is 511 MB, or 22% of the bytes it
  streams per token.

### 5.2 One rate does not fit

Divide F16's streamed bytes by its decode time and you get 1,534 GB/s, or 86% of the 1,792 GB/s NVIDIA lists
for the RTX 5090. Use that single rate to predict every other plain file (Module 01: fit on one run, test on
the others). Predictions run +10% to +76% too fast, and the error grows as the files shrink.

### 5.3 Two terms do

A second term gives the model a per-token cost that does not scale with weight bytes:

```text
t_token ≈ streamed_bytes / R + t0
```

Fitted on F16 and IQ2_XXS only, R = 1,777 GB/s and t0 = 1.35 ms. That model predicts the other twelve plain
files within 7%:

| File | Streamed GB per token | Measured decode tok/s | One-rate model (error) | Two-term model (error) |
|---|---:|---:|---:|---:|
| F16 reference | 15.14 | 101.3 | fit point | fit point |
| Q8_0 | 8.05 | 173.0 | 191 (+10%) | 170 (−2%) |
| Q6_K | 6.22 | 198.6 | 247 (+24%) | 206 (+4%) |
| IQ4_XS (imatrix) | 4.21 | 283.9 | 365 (+28%) | 269 (−5%) |
| Q3_K_M (imatrix) | 3.86 | 272.0 | 398 (+46%) | 284 (+4%) |
| Unsloth Q3_K_M | 3.86 | 272.0 | 398 (+46%) | 284 (+4%) |
| GSQ Q3_K_M | 3.86 | 271.8 | 398 (+46%) | 284 (+5%) |
| IQ3_XXS (imatrix) | 3.18 | 322.3 | 483 (+50%) | 319 (−1%) |
| Q2_K (imatrix) | 3.08 | 304.9 | 499 (+63%) | 325 (+6%) |
| Unsloth Q2_K | 3.08 | 304.1 | 499 (+64%) | 325 (+7%) |
| GSQ Q2_K | 3.08 | 304.0 | 499 (+64%) | 325 (+7%) |
| IQ2_M (imatrix) | 2.78 | 332.2 | 551 (+66%) | 343 (+3%) |
| IQ2_XS (imatrix) | 2.53 | 362.0 | 608 (+68%) | 361 (0%) |
| IQ2_XXS (imatrix) | 2.31 | 377.8 | 665 (+76%) | fit point |

**How to read the fit.**
- R is a slope, not a measured bandwidth. It is close to the advertised peak, but that does not show the DRAM
  ran at 99% efficiency. Without a trace, t0 can't be split either.
- t0 bundles whatever does not grow with weight bytes:
  - kernel launches and synchronisation;
  - computing and returning the logits;
  - attention over a short context, norms and activations;
  - possibly dequantization work, which scales with the number of weights rather than their bytes.
- t0 is 14% of a token's time at F16 and 51% at IQ2_XXS.
- Extrapolated to zero weight bytes, the model caps decode near 742 tok/s on this stack. That is a model
  statement, not a measurement.

### 5.4 MACaQ adds a fixed cost per token

MACaQ's GGUFs keep weights in a rotated basis, and its bundled llama.cpp transforms activations at run time.
These timings use that default path. MACaQ also offers optional ahead-of-time compiled Triton kernels for the
transform (`macaq.py run --kernel-dir`), which were not tested. So the table shows the default path's cost, not
theirs.

| Format | Plain decode tok/s | MACaQ decode tok/s (default path) | Slowdown | Extra time per token |
|---|---:|---:|---:|---:|
| IQ2_XXS (2 sweeps) | 377.8 | 309.8 | 18.0% | 0.58 ms |
| IQ2_XS (2 sweeps) | 362.0 | 293.3 | 19.0% | 0.65 ms |
| IQ2_XS (4 sweeps) | 362.0 | 292.4 | 19.2% | 0.66 ms |
| IQ3_XXS (2 sweeps) | 322.3 | 271.0 | 15.9% | 0.59 ms |
| IQ4_XS (2 sweeps) | 283.9 | 241.9 | 14.8% | 0.61 ms |
| rotation only, F16 | 101.3 | 95.5 | 5.7% | 0.60 ms |

- The extra time is nearly constant: 0.58–0.66 ms per token, whatever the bit width.
- So it costs 15–19% at 2–4 bits, but only 6% (0.60 ms) on the F16 file with the rotation alone.
- The cost does not scale with bytes, which is why it matters more as files shrink.

### 5.5 Prefill does not follow bits

Prefill reuses each weight across 512 positions, so weight traffic stops being the main cost. Median prefill is
13,986 tok/s for F16, 15,847 for IQ2_XXS and 15,421 for IQ4_XS, but only 10,535 for Q2_K and 9,674 for IQ2_M.
The format's kernel path matters more than its bit count. The cause was not traced.

### 5.6 Equal layout, equal speed; and formats the target cannot run

- **GSQ's quality gain is free at run time (measured).** Its files keep exactly Unsloth's tensor-type layout.
  A byte-level check found all 399 tensor types identical and the 252 decoder linears changed, and decode speed
  is 304.0 tok/s against 304.1.
- **vLLM would reject our int2/int3 GPTQ checkpoints (analytical, from the source; not tested).** vLLM v0.35.0
  maps every GPTQ checkpoint to one loader whose type table holds only 4-bit and 8-bit symmetric entries
  ([source](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/quantization/auto_gptq.py#L107-L166),
  checked 20 December 2026). The distilled int2/int3 checkpoints were exported as asymmetric GPTQ v2, so that
  loader would refuse them; those weights would need another format for that engine.
- **MACaQ's GGUFs need MACaQ's patched llama.cpp,** which every llama.cpp row here used. A stock llama.cpp would not
  apply the activation transform; we did not test what it outputs. MACaQ's
  [docs at the pinned commit](https://github.com/huawei-csl/MACaQ/blob/7bf8e7642d9f47536f552881e1c2e2afc15a6bba/llamacpp/README.md)
  also describe the optional compiled kernels above.
- **MACaQ-R only refines K-quant codes in the original basis,** and its docs say the result loads in standard
  llama.cpp. Upstream supports a 27B dense model and MoE models. We enabled dense Qwen3-8B with a small patch
  (the architecture whitelist plus four guards in its refinement code), outside what its authors validated.
- **GSQ's own pipeline asks for a bigger card.** Its
  [README](https://github.com/IST-DASLab/GSQ/blob/03fc16484c369e3127225615d5e03e8d3a6043e3/README.md) lists one
  80 GB H100/A100 for an 8B model and says it was tested only on Hopper. We scored the published files instead.
- **Full quantization-aware training of all 8.2B weights would not fit in 32 GB (analytical).** BF16 weights
  and gradients plus fp32 AdamW moments already need about 98 GB before activations. §7 shows the variant that
  fits.

## 6. Audit a claim (Module 12 in practice)

**Claim (unverified):** "MACaQ at 2.75 bits on Qwen3-8B: KLD 0.00070, perplexity 7.49." It came from a survey
whose source is not public, so treat it as a hypothetical claim to audit. It is not attributed to MACaQ's
authors.

| Evidence, measured here | Value |
|---|---|
| MACaQ files on either side of 2.75 bits | IQ2_XS (4 sweeps) at 2.31 bpw: KLD 0.393; IQ3_XXS (2 sweeps) at 3.06 bpw: 0.127 |
| Best file from 2.5 to 3.0 bpw | GSQ Q2_K at 2.95 bpw: 0.157 |
| Q8_0, 8.5 bpw | 0.0019 |
| MACaQ rotation only, no quantization | 0.000431 |
| Unquantized BF16 in Python against llama.cpp's F16 | 0.000735 |
| Qwen3-8B F16 wikitext perplexity at context 512 / 2048 / 4096 / 8192 | 10.11 / 8.53 / 8.31 / 8.15 |
| Qwen3-8B-Base F16 wikitext perplexity at context 512 / 2048 / 4096 | 7.22 / 6.23 / 6.09 |

**Reading it.**
- A KLD of 0.00070 is below Q8_0's at 8.5 bits. It matches the floor of comparing an *unquantized* model across
  two runtimes.
- A perplexity of 7.49 sits near the Base model at context 512, not the post-trained model the claim names.
- Before trusting such a number, ask four questions: which model variant, which context length, which
  reference, and which runtime? This model's own F16 perplexity ranges from 6.09 to 10.11 across those choices
  alone.

**What would change the verdict:** a file and command that reproduce the number on the post-trained model at a
stated context; then a KLD against that model's own F16 that stays above the cross-runtime floor.

## 7. Distillation from the same parent (KD)

Full QAT would not fit, so the quantized copy was trained against its own BF16 weights in the
[EfficientQAT](https://arxiv.org/abs/2407.11062) style, never training the full model at once:

1. **Teacher pass, 4.3 minutes.** The parent's top-64 log-probs were cached for 4,160 windows of 512 tokens of
   the distillation text (1.1 GB), so no teacher sits in memory during training.
2. **Block-AP, 2.6–2.7 hours.** The 36 decoder blocks were trained in order. Each student block takes its input
   from the already quantized blocks and matches the parent block's output (MSE). The block's latent weights,
   scales and zero points train, with straight-through rounding.
3. **End-to-end, about 39 minutes.** Integer codes and zero points were frozen. Only the per-group scales train,
   on top-64 forward KL plus a bucket for the remaining mass. The checkpoint with the lowest exact validation KL
   is kept.

| Stage | int2 g128: KLD / PPL / top-1 | int3 g128: KLD / PPL / top-1 |
|---|---|---|
| RTN starting point | 12.04 / 904,441 / 0.2% | 0.490 / 14.10 / 71.9% |
| GPTQ | 2.33 / 72.65 / 42.1% | 0.246 / 11.65 / 80.6% |
| After Block-AP | 0.931 / 27.22 / 62.1% | 0.169 / 11.85 / 84.4% |
| After end-to-end | 0.586 / 15.72 / 67.9% | 0.135 / 10.51 / 85.3% |

**What it shows.**
- **The end-to-end stage adds a second gain:** 37% lower KLD at int2 and 20% at int3.
- **Convergence is uncertain at int2.** Validation KL fell from 0.543 to 0.356 and was still edging down when
  the cosine schedule ended (0.3570 → 0.3560 over the last 112 steps). Whether a longer run helps was not
  tested. At int3 it fell from 0.120 to 0.096 and moved by 0.00008 over the last 112 steps.
- **The comparison is not compute-matched.** KD used about 2.1M training tokens and 3.3–3.4 GPU-hours per bit
  width (the teacher pass is shared). GPTQ used 65,536 calibration tokens and 8.4 minutes.
- **KD's fineweb perplexity is in-domain,** because it trained on fineweb-edu. Use its KLD and wikitext numbers.
- **Unexplained:** per-block validation MSE jumped from 0.088 at layer 15 to 25.6 at layer 16 and stayed high
  through the last layers, far above most training batches. A few extreme-activation tokens may dominate those
  windows; this was not confirmed.

## 8. Engineering lessons that transfer

- **Score everything against one reference, and measure each path's floor first.** The no-op exporter round
  trip and the BF16 in-process row cost minutes and made comparisons across a dozen codebases trustworthy.
- **Run every new pipeline on a tiny model before the real one.** It caught a wrong test assumption: at
  initialization, the zero point's gradient is correctly zero in EfficientQAT's formulation. It also led to
  fused AdamW without a per-step host synchronisation, so the 8B Block-AP ran at 57.9 ms per step.
- **Have the plan reviewed before spending GPU time.** Reviews caught four problems:
  - RCO's launch script omits `--perchannel`;
  - RCO runs out of memory because gradient checkpointing is off in eval mode;
  - MACaQ-R rejects dense models;
  - GPTQModel refuses third-party asymmetric GPTQ v1 files, which cannot store a zero point of 0. The distilled
    checkpoints were written as GPTQ v2 instead.
- **Assume nothing about third-party code.**
  - Several official codebases (QuIP#, QTIP, SpinQuant, OmniQuant's training) do not support Qwen3 out of the
    box.
  - Defaults differ from papers. llm-compressor's SpinQuant path subtracts each embedding row's mean (a step from
    QuaRot), so its rotations alone score 0.0013 KLD against this path's floor of 0.000735.
  - Keep failed checks visible in the record: OmniQuant's format check failed, and its rows stay labelled.
- **On a rented GPU, idle hours and disk cost more than VRAM.**
  - The GPU sat idle for about 3 hours while a queue waited on a review, and 4.5 hours overnight with nothing
    queued. Queue the next job before waiting.
  - The 100 GB disk, not the 32 GB of VRAM, forced deleting scored files. Keep a rebuild manifest; files rebuilt
    later gave identical scores.

## 9. The Module 12 record, filled for one row

[Module 12](Lecture-12.md)'s template, filled for GSQ Q2_K. Unknown values stay null.

```yaml
status: measured
model_revision: Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218
quant_artifact_sha256: 2bc740416074ee7a7c26189d82d1b1c75274287ec70877c945a0548f2e561858  # ISTA-DASLab/Qwen3-8B-GGUF-GSQ/qwen3-8b-Q2_K.gguf
runtime_revision: llama.cpp bundled in huawei-csl/MACaQ@7bf8e7642d9f47536f552881e1c2e2afc15a6bba
device: NVIDIA GeForce RTX 5090 32 GB, driver 620.73.04, power limit 450 W in one snapshot, clocks not logged
workload_hash: 173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08  # wiki.test.raw
sampling: none (teacher-forced scoring; llama-bench decodes without sampling)
context_and_output_lengths: quality at context 512, 100 chunks of 255 scored tokens; speed pp512 and tg128
batch_and_concurrency: batch 1, one stream
target_drafter_and_K: null  # no speculative decoding
kv_and_recurrent_state_policy: f16 KV cache, llama-bench defaults; no recurrent state
calibration_ids_hash: null  # the publisher's calibration data is not known
quality_gate_and_mask: null  # no gate was declared before the run; KLD over scored positions only
raw_results_path: labs/qwen3-8b-rtx5090-2026-12.json  # row gsq-Q2_K
latency_interval: decode 304.0 tok/s, median of 3 back-to-back runs (303.1–306.0)
quality_results: {kld: 0.157, kld_chunk_se: 0.0044, top1: 84.6%, wikitext_ppl: 11.16}
estimated_traffic_bytes: 3.078e+09  # per token: file minus token embedding
measured_dram_bytes: null
limitations: [one model, English text only, no task accuracy, three sequential timing runs]
```

## 10. Exercises

**E1 — byte ledger (paper, 15 minutes).** Derive the 3.601 GB of an exported int3 g128 row from its parts. Then
explain why its linears cost 3.15 bits per weight but the file costs 3.52 bits per parameter.
*Answer:*
- The linears take 2.734 GB (6,945,767,424 weights × 3.1484 / 8 bytes).
- The Q4_K token embedding takes 0.350 GB, the Q6_K output head 0.511 GB, the F32 norms 1.2 MB and the GGUF
  metadata (vocabulary and merges) 6.0 MB.
- Together that is 3.601 GB.
- The embedding and head hold 15% of the parameters at 4.5 and 6.56 bits, which lifts the file average.

**E2 — speed model (Python, 30 minutes).** From the record:
1. Fit one rate on F16 and predict the other plain files.
2. Fit `t = bytes/R + t0` on F16 and IQ2_XXS.
3. Explain the residual pattern, then predict MACaQ IQ3_XXS before looking.

*Answer:* (1) Every prediction is too fast, and more so as the files shrink (§5.2). (2) The §5.3 values, which
hold on the other twelve files within the error stated there. (3) A cost that does not scale with weight bytes:
about half of IQ2_XXS's time per token. The two-term model over-predicts MACaQ IQ3_XXS by its constant extra cost
per token (§5.4).

**E3 — metrics and slices (Python, 30 minutes).**
1. At about 3.1 bpw, rank KD int3, MACaQ IQ3_XXS and IQ3_XXS by KLD and then by wikitext perplexity, and
   explain the disagreement.
2. Compare Q3_K_M (imatrix) with Unsloth Q3_K_M chunk by chunk.

*Answer:*
- **The rankings disagree:** KD has the best perplexity, 10.51 against 10.84, but MACaQ has the lower KLD
  (KD is 6.6% higher).
- **Why KLD is primary here:** perplexity scores one text, and it can move for reasons unrelated to fidelity:
  W8A8 SmoothQuant reaches 9.97, below F16's own 10.11, with no training at all. KLD measures fidelity to the
  parent on the same prefixes. Why KD's perplexity is lower while its KLD is higher was not investigated.
- **One chunk is the whole gap:** chunk 98 alone carries 100% of the 0.0036 mean difference (0.52 against
  0.16); the other 99 chunks cancel. A mean can be one slice, so look at the tail before ranking.

**E4 — audit a claim (paper, 20 minutes).** A new post says: "3.0-bit method X on Qwen3-8B: KLD 0.0015,
wikitext perplexity 6.9." List what you would ask for, and which measured values make you suspicious.
*Answer:*
- **The KLD is implausible at 3 bits:** 0.0015 is below Q8_0's 0.0019. Ask for the reference, the runtime and
  the floor of their scoring path.
- **The perplexity points to another variant or context:** 6.9 is below the post-trained model's own F16 at
  every measured context (10.11 / 8.53 / 8.31 / 8.15 from 512 to 8192), but near the Base model at longer
  context (7.22 / 6.23 / 6.09). Ask which model and which context.

**E5 — optional GPU reproduction (setup 30–60 minutes; run 20–40 minutes).**
- **The task:** on a GPU with at least 24 GB, make an F16 GGUF from the pinned checkpoint, then Q8_0 and
  Q4_K_M files. Score them with the §3 commands at `--chunks 20`.
- **Disk:** the KLD reference costs 77.5 MB per chunk because the vocabulary has 151,936 entries (7.75 GB for
  100 chunks). Budget about 48 GB in all for the checkpoint, the F16 file, two candidates and a 20-chunk
  reference.
- **Expected values:** Q8_0 should land near 0.002 and Q4_K_M near 0.03; your own imatrix and llama.cpp build
  will move them a little.
- **Stopping rule:** if either is several times larger, stop and check context, chunk count, reference file and
  model revision before running more.
- **Reduced variant:** Qwen3-0.6B on a CPU runs the same commands. It uses the same 77.5 MB per chunk for the
  reference, because the vocabulary is the same. It practises the protocol but cannot validate the 8B numbers
  or RTX 5090 speeds.

## 11. Exit criteria

- Explain with the record why a 6.2× smaller file is only 3.7× faster. Name what the fixed term t0 is not
  proven to be.
- Recompute one equal-format comparison with a paired chunk-level interval. Say why tokens are the wrong
  resampling unit.
- Audit a claim using the four questions and at least two measured floors.
- Name three rows on this page you would not use for a deployment decision, and why. Examples: OmniQuant's
  unverified format, the "-style" rows, and anything that rests on one model and English text alone.
- GPU route: reproduce one row within the stated tolerance, or document what differed.

## Sources

- **Methods:**
  - GPTQ ([2210.17323](https://arxiv.org/abs/2210.17323)), AWQ ([2306.00978](https://arxiv.org/abs/2306.00978)),
    SmoothQuant ([2211.10438](https://arxiv.org/abs/2211.10438)), OmniQuant ([2308.13137](https://arxiv.org/abs/2308.13137));
  - QuIP ([2307.13304](https://arxiv.org/abs/2307.13304)), QuaRot ([2404.00456](https://arxiv.org/abs/2404.00456)),
    SpinQuant ([2405.16406](https://arxiv.org/abs/2405.16406)), AQLM ([2401.06118](https://arxiv.org/abs/2401.06118));
  - BiLLM ([2402.04291](https://arxiv.org/abs/2402.04291)), RCO ([2605.00649](https://arxiv.org/abs/2605.00649),
    [code](https://github.com/IST-DASLab/RCO)), GSQ ([2604.18556](https://arxiv.org/abs/2604.18556)),
    MACaQ ([2611.10649](https://arxiv.org/abs/2611.10649));
  - EfficientQAT ([2407.11062](https://arxiv.org/abs/2407.11062)), and microscaling formats
    ([2310.10537](https://arxiv.org/abs/2310.10537)).
- **Tools:** the [llama.cpp perplexity and KLD documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md)
  describes the current release; the scored build is the one pinned in §2. Also
  [llm-compressor](https://github.com/vllm-project/llm-compressor).
- **Files and checkpoints:** every third-party file, with its revision, is in the run record.
