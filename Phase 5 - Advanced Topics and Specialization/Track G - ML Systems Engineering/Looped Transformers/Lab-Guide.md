# Looped transformers laboratory guide

[Course overview](README.md) · [Capstone](Lecture-12.md) · [Sources](Sources.md)

The labs make the course's claims checkable on a CPU: a cost model for the three budgets, a tiny looped block with exactness tests, a looped layer that provably performs gradient descent, the mathematics of exit gates, and a float32 C version of the block for microcontrollers. They use only Python's standard library and a C11 compiler, download nothing and run in this roadmap's CI. Two optional PyTorch experiments produce the measured results quoted in Lectures 03 and 11 and skip cleanly without PyTorch. The ESP32 benchmark and the Jetson deployment are labeled **not executed here**.

## What is implemented and tested here

| File | Implemented behavior | What it does not establish |
|---|---|---|
| [loop_cost.py](labs/loop_cost.py) | Parameters (exact for Ouro-1.4B), weight bytes, KV capacity and KV traffic per policy, DRAM bytes and FLOPs per token, bandwidth bounds, capacity check, Ouro-1.4B's pinned configuration | Measured latency; kernel overheads; sustained bandwidth |
| [tiny_looped.py](labs/tiny_looped.py) | Pre-norm block with multi-head causal attention and SiLU MLP, looping with injection and loop norm, residuals and early exit, a token-by-token decoder with per-loop or shared-first KV caches, C header export | Behavior of trained large models |
| [looped_algorithms.py](labs/looped_algorithms.py) | In-context least squares, gradient descent, the linear self-attention layer that performs one GD step, least squares, the stability limit | That training finds this solution (see Gatmiry et al.) |
| [halting.py](labs/halting.py) | Exit distributions from gates (Ouro/PonderNet recursion), expected loops, threshold exit, entropy, KL, geometric prior, the Boltzmann optimum | How a trained gate behaves |
| [firmware/looped_block/](labs/firmware/looped_block/looped_block.h) | The float32 C block (no allocation), host harness, committed example weights | Cycle counts on an ESP32 |
| [test_looped.py](labs/test_looped.py), [test_looped_firmware.py](labs/test_looped_firmware.py) | 19 tests: Ouro's published parameter count, capacity vs traffic, unroll equivalence, causality, exact vs approximate KV decoding, convergence and early exit, LSA = GD to round-off, step schedules, divergence, halting identities and the Boltzmann optimum, C/Python parity, early-exit agreement, header currency, bad arguments | Hardware performance |
| [torch_looped_task.py](labs/torch_looped_task.py), [torch_looped_filter.py](labs/torch_looped_filter.py), [test_torch_optional.py](labs/test_torch_optional.py) | Optional PyTorch experiments (pointer chasing; in-context filtering against the Kalman filter) and their smoke tests | Results beyond one seed and a short CPU budget |

**Not executed here:** [firmware/looped_esp32/](labs/firmware/looped_esp32/main/app_main.c) (ESP-IDF 6.x benchmark) and the Ouro-1.4B measurements of Lecture 09.

**Local validation:** on December 2, 2026 the 19 standard-library tests passed with Python 3.12.3 and GCC 13.3 in about 2 seconds. The two PyTorch smoke tests passed with torch 2.13.0 (CPU) and skip without it. The full experiments ran once each on a CPU at low priority. Their configurations and results are saved by the scripts with `--out`, and the numbers are quoted with those configurations in Lectures 03 and 11.

## Run from the repository root

These commands are **tested here**.

```bash
LOOP_COURSE='Phase 5 - Advanced Topics and Specialization/Track G - ML Systems Engineering/Looped Transformers'
python3 -m unittest discover -s "$LOOP_COURSE/labs" -p 'test_*.py' -v
```

The optional experiments (a few minutes each on a CPU):

```bash
cd "$LOOP_COURSE/labs"
python3 torch_looped_task.py --steps 1500 --batch 64 --threads 2 --out results_task.json
python3 torch_looped_filter.py --steps 1500 --batch 64 --threads 2 --out results_filter.json
```

## How the labs map to lectures

| Lecture | Lab | Worked example → guided variation → transfer |
|---|---|---|
| [01](Lecture-01.md) | `loop_cost` | Ouro budget table; GQA and residency variations; your model's table |
| [02](Lecture-02.md) | `tiny_looped` | Unroll equivalence; convergence vs weight scale; draw Ouro's forward pass |
| [03](Lecture-03.md) | `looped_algorithms`, `torch_looped_task` | LSA = GD table; Newton-step contrast; extrapolation over seeds |
| [04](Lecture-04.md) | `torch_looped_task` | Loop sweep; fixed loops and no loop norm; checkpointing memory |
| [05](Lecture-05.md) | `halting` | Boltzmann table; threshold exits; adaptive-exit runtime design |
| [06](Lecture-06.md) | `loop_cost`, `tiny_looped.LoopedDecoder` | Capacity by context; last-step caching; MELT analysis |
| [07](Lecture-07.md) | `loop_cost` | Bytes per token by approach; batch formula; GPU profile |
| [09](Lecture-09.md) | `loop_cost` | Memory ledger; on-device table; 8-bit weights |
| [10](Lecture-10.md) | `firmware/` | Parity; placement table on the ESP32-S3; deploy a trained tiny model |
| [11](Lecture-11.md) | `torch_looped_filter` | Reproduce with seeds; out-of-distribution systems; a variance head with NIS |

## Rules for extending the labs

* Keep standard-library modules free of third-party imports so they run in CI. PyTorch code lives in `torch_*.py` files whose tests skip without PyTorch.
* An exactness claim gets a test at the right tolerance: bit-for-bit for identical operation order, round-off-relative otherwise.
* A configuration taken from a model card or config file is pinned to its revision, and a derived number (such as a parameter count) is checked against a published one where possible.
* Measured results state seed, steps, batch, hardware and library versions, and never appear in a test assertion without margin.
