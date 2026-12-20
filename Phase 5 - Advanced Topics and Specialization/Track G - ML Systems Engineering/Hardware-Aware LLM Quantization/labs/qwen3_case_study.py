#!/usr/bin/env python3
"""Recompute every table and derived number of the Qwen3-8B case study from its measured record.

Run from any directory:  python3 qwen3_case_study.py [--tables] [--check]
Standard library only; no GPU, network or model download.

The record (qwen3-8b-rtx5090-2026-12.json) holds measurements. Everything this module returns is
analytical arithmetic on them: ratios, intervals and speed models. The page prints the tables verbatim and
the numbers as whole phrases; page_mismatches() lists anything on the page that no longer matches.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORD = HERE / "qwen3-8b-rtx5090-2026-12.json"
DOC_IDS = HERE / "qwen3-8b-rtx5090-2026-12-doc-ids.json"
PAGE = HERE.parent / "Case-Study-Qwen3-8B-RTX5090.md"

EMBED_VALUES = 151936 * 4096  # Qwen3-8B token-embedding table (not tied to the output head)
# Stored bytes per value of the llama.cpp block types used for the embedding and head (block bytes / values).
BYTES_PER_VALUE = {"F16": 2.0, "Q8_0": 34 / 32, "Q6_K": 210 / 256, "Q5_K": 176 / 256, "Q4_K": 144 / 256,
                   "Q3_K": 110 / 256, "IQ3_S": 110 / 256, "Q2_K": 84 / 256}
LINEAR_WEIGHTS = 6945767424  # decoder linear weights of Qwen3-8B (36 layers x 7 projections)
NORM_VALUES = 36 * (2 * 4096 + 2 * 128) + 4096  # RMSNorm gains, including q/k norms, stored as F32
ADVERTISED_BANDWIDTH = 1.792e12  # bytes/s that NVIDIA lists for the RTX 5090

# Plain llama.cpp files with speed measurements: the speed models are fitted and checked on these.
PLAIN = ["f16", "ref-Q8_0", "ref-Q6_K", "base-pure-IQ4_XS", "base-mix-Q3_K_M", "unsloth-Q3_K_M",
         "gsq-Q3_K_M", "base-pure-IQ3_XXS", "base-mix-Q2_K", "unsloth-Q2_K", "gsq-Q2_K",
         "base-mix-IQ2_M", "base-pure-IQ2_XS", "base-pure-IQ2_XXS"]
FIT_POINTS = ("f16", "base-pure-IQ2_XXS")
# (plain row, MACaQ row) at equal llama.cpp format; the last pair is the transform alone on F16.
MACAQ_PAIRS = [("base-pure-IQ2_XXS", "macaq-IQ2_XXS-s2"), ("base-pure-IQ2_XS", "macaq-IQ2_XS-s2"),
               ("base-pure-IQ2_XS", "macaq-IQ2_XS-s4"), ("base-pure-IQ3_XXS", "macaq-IQ3_XXS-s2"),
               ("base-pure-IQ4_XS", "macaq-IQ4_XS-s2"), ("f16", "macaq-transform-only-f16")]
# Quality comparisons: (name, baseline row, candidate row). All but the last are at equal size and format.
COMPARISONS = [
    ("MACaQ vs imatrix IQ2_XXS", "base-pure-IQ2_XXS", "macaq-IQ2_XXS-s2"),
    ("MACaQ vs imatrix IQ2_XS", "base-pure-IQ2_XS", "macaq-IQ2_XS-s2"),
    ("MACaQ (4 sweeps) vs imatrix IQ2_XS", "base-pure-IQ2_XS", "macaq-IQ2_XS-s4"),
    ("MACaQ vs imatrix IQ3_XXS", "base-pure-IQ3_XXS", "macaq-IQ3_XXS-s2"),
    ("MACaQ vs imatrix IQ4_XS", "base-pure-IQ4_XS", "macaq-IQ4_XS-s2"),
    ("GSQ vs Unsloth Q2_K", "unsloth-Q2_K", "gsq-Q2_K"),
    ("GSQ vs Unsloth Q3_K_M", "unsloth-Q3_K_M", "gsq-Q3_K_M"),
    ("KD vs GPTQ int3 g128", "gptq-w3", "kd-w3-blockap-e2e"),
    ("KD vs GPTQ int2 g128", "gptq-w2", "kd-w2-blockap-e2e"),
    ("KD int3 (3.15 bpw, exported) vs MACaQ IQ3_XXS (3.06 bpw, native)", "macaq-IQ3_XXS-s2", "kd-w3-blockap-e2e"),
]
N_BOOT = 2000
SEED = 20261208
WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 12: "twelve"}
PRODUCER = {"ours": "ours", "control": "control", "third_party_file": "third-party file",
            "style_approximation": "style approximation"}


def load(path: Path = RECORD) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows_by_id(record: dict) -> dict:
    return {row["id"]: row for row in record["rows"]}


# ---------- formatting (the page uses exactly these strings) ----------

def _round(x: float, digits: int) -> Decimal:
    """Round half up from the shortest decimal form, so 4.15625 prints as 4.1563 and 4.25 as 4.3."""
    return Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)


def fmt(x: float, digits: int, grouping: bool = False) -> str:
    value = _round(x, digits)
    return f"{value:,.{digits}f}" if grouping else f"{value:.{digits}f}"


def f_kld(x: float) -> str:
    if x >= 1:
        return fmt(x, 2)
    if x >= 0.01:
        return fmt(x, 3)
    if x >= 0.001:
        return fmt(x, 4)
    return fmt(x, 6)


def f_pct(x: float, digits: int = 1) -> str:
    return fmt(100 * x, digits) + "%"


def f_signed_pct(x: float, digits: int = 0) -> str:
    value = _round(100 * x, digits)
    if value == 0:
        return fmt(0, digits) + "%"
    return (f"{value:+.{digits}f}%").replace("-", "−")


def f_gb(n_bytes: float) -> str:
    return fmt(n_bytes / 1e9, 2)


def f_ppl(x: float) -> str:
    return fmt(x, 0, grouping=True) if x >= 1000 else fmt(x, 2)


def f_top1(x: float) -> str:
    return fmt(x, 1) + "%"


def f_rate(x: float) -> str:
    return fmt(x, 0, grouping=True)


def span(lo: float, hi: float, digits: int) -> str:
    a, b = fmt(lo, digits), fmt(hi, digits)
    return a if a == b else f"{a}–{b}"


# ---------- statistics ----------

def _index_stream(n: int, seed: int):
    """Deterministic xorshift64* stream of indices in [0, n): identical results on every platform."""
    mask = (1 << 64) - 1
    x = (seed * 0x9E3779B97F4A7C15 + 1) & mask
    while True:
        x ^= x >> 12
        x ^= (x << 25) & mask
        x ^= x >> 27
        yield ((x * 0x2545F4914F6CDD1D) & mask) % n


def paired_ratio(baseline: list, candidate: list, n_boot: int = N_BOOT, seed: int = SEED,
                 level: float = 0.95) -> tuple:
    """mean(candidate)/mean(baseline) with a percentile interval, resampling chunks in pairs."""
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("paired chunk lists must have the same nonzero length")
    n = len(baseline)
    point = sum(candidate) / sum(baseline)
    stream = _index_stream(n, seed)
    ratios = []
    for _ in range(n_boot):
        sa = sb = 0.0
        for _ in range(n):
            i = next(stream)
            sa += baseline[i]
            sb += candidate[i]
        ratios.append(sb / sa)
    ratios.sort()
    tail = (1 - level) / 2
    lo = ratios[round(tail * (n_boot - 1))]
    hi = ratios[round((1 - tail) * (n_boot - 1))]
    return point, lo, hi


def chunk_se(chunks: list) -> float:
    return statistics.stdev(chunks) / math.sqrt(len(chunks))


def comparisons(rows: dict) -> list:
    out = []
    for name, base, cand in COMPARISONS:
        point, lo, hi = paired_ratio(rows[base]["kld_chunks"], rows[cand]["kld_chunks"])
        out.append({"name": name, "baseline": base, "candidate": cand,
                    "baseline_kld": rows[base]["kld"], "candidate_kld": rows[cand]["kld"],
                    "ratio": point, "ratio_lo": lo, "ratio_hi": hi})
    return out


# ---------- speed ----------

def tg(row: dict) -> float:
    return statistics.median(row["tg128_tok_s_samples"])


def pp(row: dict) -> float:
    return statistics.median(row["pp512_tok_s_samples"])


def embed_bytes(row: dict) -> float:
    return EMBED_VALUES * BYTES_PER_VALUE[row["token_embd_type"]]


def streamed_bytes(row: dict) -> float:
    """Estimated bytes read per decoded token: the file minus the token embedding, which is gathered."""
    return row["file_bytes"] - embed_bytes(row)


def output_head_bytes(row: dict) -> float:
    return EMBED_VALUES * BYTES_PER_VALUE[row["output_type"]]


def single_rate(rows: dict) -> float:
    """One-parameter model fitted on F16 only: token/s = rate / streamed bytes."""
    return streamed_bytes(rows["f16"]) * tg(rows["f16"])


def two_term(rows: dict) -> tuple:
    """Two-parameter model t = bytes/rate + t0 through the two fit points. Returns (rate B/s, t0 s)."""
    (s1, t1), (s2, t2) = [(streamed_bytes(rows[i]), 1 / tg(rows[i])) for i in FIT_POINTS]
    rate = (s1 - s2) / (t1 - t2)
    return rate, t1 - s1 / rate


def speed_table(rows: dict) -> list:
    r1 = single_rate(rows)
    rate, t0 = two_term(rows)
    out = []
    for rid in PLAIN:
        row = rows[rid]
        s = streamed_bytes(row)
        measured = tg(row)
        p1 = r1 / s
        p2 = 1 / (s / rate + t0)
        out.append({"id": rid, "streamed": s, "measured": measured, "single": p1, "single_err": p1 / measured - 1,
                    "two": p2, "two_err": p2 / measured - 1, "fit_point": rid in FIT_POINTS})
    return out


def macaq_overheads(rows: dict) -> list:
    out = []
    for plain, macaq in MACAQ_PAIRS:
        a, b = tg(rows[plain]), tg(rows[macaq])
        out.append({"plain": plain, "macaq": macaq, "plain_tg": a, "macaq_tg": b,
                    "slowdown": 1 - b / a, "extra_ms": 1000 / b - 1000 / a})
    return out


def first_rep_slowdowns(rows: dict) -> list:
    return [1 - r["pp512_tok_s_samples"][0] / pp(r) for r in rows.values() if "pp512_tok_s_samples" in r]


# ---------- sizes ----------

def int_g128_bpw(bits: int) -> float:
    return bits + (16 + bits) / 128


def mxfp4_bpw() -> float:
    return 4 + 8 / 32


def int3_ledger(rows: dict) -> dict:
    """Bytes of an int3 g128 model stored like the exported rows, with the template's metadata."""
    template = rows["template-noop"]
    embedding = EMBED_VALUES * BYTES_PER_VALUE[template["token_embd_type"]]
    head = EMBED_VALUES * BYTES_PER_VALUE[template["output_type"]]
    norms = NORM_VALUES * 4
    metadata = template["file_bytes"] - (LINEAR_WEIGHTS * 2 + embedding + head + norms)
    linears = LINEAR_WEIGHTS * int_g128_bpw(3) / 8
    return {"linears": linears, "embedding": embedding, "head": head, "norms": norms, "metadata": metadata,
            "total": linears + embedding + head + norms + metadata}


# ---------- page phrases ----------

def numbers(record: dict, cmp_list: list | None = None) -> dict:
    """Every derived number the page's prose prints, as the whole phrase it prints."""
    rows = rows_by_id(record)
    n = {}
    f16, q2 = rows["f16"], rows["base-pure-IQ2_XXS"]
    hw, sw, model = record["hardware"], record["software"], record["model"]
    # pins
    n["pin_model"] = f"Qwen/Qwen3-8B/tree/{model['revision']}"
    n["pin_base"] = f"Qwen/Qwen3-8B-Base/tree/{record['base_model_for_claim_check']['revision']}"
    n["pin_runtime"] = f"huawei-csl/MACaQ/tree/{sw['llama_cpp']['commit']}"
    n["pin_driver"] = f"driver {hw['driver']}, CUDA toolkit {hw['cuda_toolkit']}"
    n["pin_power"] = f"{hw['power_limit_w']['value']} W power limit"
    for row in record["rows"]:
        if row["producer"] == "third_party_file" and row["path"] == "native":
            n[f"pin_{row['id']}"] = f"{row['source']['repo']}/tree/{row['source']['revision']}"
    # bytes and decode speed
    n["file_vs_speed"] = (f"{f_gb(f16['file_bytes'])} GB and IQ2_XXS is {f_gb(q2['file_bytes'])} GB: "
                          f"{fmt(f16['file_bytes'] / q2['file_bytes'], 1)}× smaller, but only "
                          f"{fmt(tg(q2) / tg(f16), 1)}× faster")
    n["streamed"] = f"{f_gb(streamed_bytes(f16))} GB for F16 and {f_gb(streamed_bytes(q2))} GB for IQ2_XXS"
    n["head_share"] = (f"{fmt(output_head_bytes(q2) / 1e6, 0)} MB, or "
                       f"{f_pct(output_head_bytes(q2) / streamed_bytes(q2), 0)} of the bytes")
    r1 = single_rate(rows)
    n["single_rate"] = f"{f_rate(r1 / 1e9)} GB/s, or {f_pct(r1 / ADVERTISED_BANDWIDTH, 0)} of the 1,792 GB/s"
    table = speed_table(rows)
    one = [r for r in table if r["id"] != "f16"]
    n["single_err"] = (f"{f_signed_pct(min(r['single_err'] for r in one))} to "
                       f"{f_signed_pct(max(r['single_err'] for r in one))} too fast")
    rate, t0 = two_term(rows)
    checked = [r for r in table if not r["fit_point"]]
    n["two_fit"] = f"R = {f_rate(rate / 1e9)} GB/s and t0 = {fmt(1000 * t0, 2)} ms"
    n["two_err"] = (f"the other {WORDS[len(checked)]} plain files within "
                    f"{f_pct(max(abs(r['two_err']) for r in checked), 0)}")
    n["t0_share"] = (f"{f_pct(t0 * tg(f16), 0)} of a token's time at F16 and "
                     f"{f_pct(t0 * tg(q2), 0)} at IQ2_XXS")
    n["t0_cap"] = f"near {f_rate(1 / t0)} tok/s"
    over = macaq_overheads(rows)
    quant = [o for o in over if o["plain"] != "f16"]
    f16_pair = [o for o in over if o["plain"] == "f16"][0]
    n["macaq_ms"] = f"{span(min(o['extra_ms'] for o in quant), max(o['extra_ms'] for o in quant), 2)} ms per token"
    n["macaq_slowdown"] = (f"{span(100 * min(o['slowdown'] for o in quant), 100 * max(o['slowdown'] for o in quant), 0)}% "
                           f"at 2–4 bits, but only {f_pct(f16_pair['slowdown'], 0)} ({fmt(f16_pair['extra_ms'], 2)} ms)")
    n["prefill"] = (f"{f_rate(pp(f16))} tok/s for F16, {f_rate(pp(q2))} for IQ2_XXS and "
                    f"{f_rate(pp(rows['base-pure-IQ4_XS']))} for IQ4_XS, but only {f_rate(pp(rows['base-mix-Q2_K']))} "
                    f"for Q2_K and {f_rate(pp(rows['base-mix-IQ2_M']))} for IQ2_M")
    slow = first_rep_slowdowns(rows)
    n["first_rep"] = f"always {span(100 * min(slow), 100 * max(slow), 1)}% slower than the median"
    n["gsq_speed"] = f"{fmt(tg(rows['gsq-Q2_K']), 1)} tok/s against {fmt(tg(rows['unsloth-Q2_K']), 1)}"
    layout = record["checks"]["gsq_vs_unsloth_layout"]["Q2_K"]
    n["gsq_layout"] = (f"all {layout['n_tensors']} tensor types identical and the {layout['n_changed']} "
                       "decoder linears changed")
    repeats = record["repeat_benchmarks"]
    drift = [abs(statistics.median(v["tg128_tok_s_samples"]) / tg(rows[k]) - 1) for k, v in repeats.items()]
    n["repeat"] = f"decoded within {f_pct(max(drift), 1)} of the first run"
    within = [max(r["tg128_tok_s_samples"]) / min(r["tg128_tok_s_samples"]) - 1
              for r in rows.values() if "tg128_tok_s_samples" in r]
    n["within_run"] = f"differ by at most {f_pct(max(within), 1)}"
    n["qat_memory"] = f"all {fmt(model['n_params'] / 1e9, 1)}B weights"
    n["qat_bytes"] = f"about {fmt(model['n_params'] * (2 + 2 + 8) / 1e9, 0)} GB before activations"
    # uncertainty
    with_chunks = [r for r in rows.values() if "kld_chunks" in r]
    ratios = [chunk_se(r["kld_chunks"]) / r["kld_se_llamacpp"] for r in with_chunks]
    n["se_ratio"] = (f"{span(min(ratios), max(ratios), 1)}× llama.cpp's token-level ones "
                     f"(median {fmt(statistics.median(ratios), 1)}×)")
    gsq = rows["gsq-Q2_K"]
    n["se_example"] = (f"llama.cpp reports {fmt(gsq['kld_se_llamacpp'], 4)} and the chunk-level estimate is "
                       f"{fmt(chunk_se(gsq['kld_chunks']), 4)}")
    spikes = [r["kld_chunks"][97] / statistics.median(r["kld_chunks"]) for r in with_chunks]
    spikes = [s for s in spikes if s >= 3]
    n["chunk98"] = (f"{WORDS[len(spikes)]} files where one chunk (98) is "
                    f"{math.floor(min(spikes))}–{math.ceil(max(spikes))}× the median KLD")
    n["n_boot"] = f"({N_BOOT:,} bootstrap resamples, fixed seed)"
    # floors, paths and sizes
    n["floor_exported"] = f"exported floor of {f_kld(rows['template-noop']['kld'])}"
    n["floor_noop"] = f"all {record['checks']['exporter_noop']['n_tensors']} tensors unchanged"
    n["floor_quip"] = f"scored in-process (floor {f_kld(rows['hf-bf16-none']['kld'])})"
    n["floor_exported_rows"] = f"exported rows (floor {f_kld(rows['template-noop']['kld'])})"
    cross = {b: fmt(abs(rows[f"gptq-w{b}"]["kld"] - rows[f"gptq-hf-w{b}"]["kld"]), 4) for b in (2, 3, 4)}
    n["gptq_cross_path"] = f"within {cross[3]} KLD at int3, {cross[4]} at int4 and {cross[2]} at int2"
    n["bpw"] = (f"{fmt(int_g128_bpw(2), 4)} for int2, {fmt(int_g128_bpw(3), 4)} for int3, "
                f"{fmt(int_g128_bpw(4), 4)} for int4")
    n["bpw_mxfp4"] = f"4 + 8/32 = {fmt(mxfp4_bpw(), 2)}"
    n["bpw_macaq"] = f"reaches {fmt(rows['macaq-w4a4']['bpw_linear'], 4)}"
    rco, iq3, aqlm3, ctl = rows["rco-3.0"], rows["base-pure-IQ3_XXS"], rows["aqlm-w3-tp"], rows["rco-db-uniform-w3"]
    n["rco"] = (f"averaged {fmt(rco['bits_avg'], 2)} code bits, with {f_pct(rco['param_fraction_by_bits']['2'], 0)} of "
                f"the weights at 2 bits, and scored {f_kld(rco['kld'])}")
    n["rco_peers"] = (f"IQ3_XXS at {fmt(iq3['bpw_linear'], 2)} bpw ({f_kld(iq3['kld'])}) and the 3-bit AQLM file at "
                      f"{fmt(aqlm3['bpw_linear'], 2)} ({f_kld(aqlm3['kld'])})")
    n["rco_control"] = f"scores {f_kld(ctl['kld'])}, but at {fmt(ctl['bpw_linear'], 2)} bpw"
    n["spin"] = (f"score {f_kld(rows['spinquant-rot-only']['kld'])} KLD against this path's floor of "
                 f"{f_kld(rows['hf-bf16-none']['kld'])}")
    t = record["timings_seconds"]
    n["vram"] = (f"peaked at {fmt(t['MACaQ GGUF peak VRAM MiB'] / 1024, 1)} GiB of VRAM. Distillation's end-to-end "
                 f"stage peaked at {fmt(record['kd']['peak_vram_gib_end_to_end'], 1)} GiB")
    # comparisons
    cmp = {c["name"]: c for c in (cmp_list if cmp_list is not None else comparisons(rows))}
    macaq = [cmp[k] for k in ("MACaQ vs imatrix IQ2_XXS", "MACaQ vs imatrix IQ2_XS",
                              "MACaQ vs imatrix IQ3_XXS", "MACaQ vs imatrix IQ4_XS")]
    n["macaq_cut"] = ("cut KLD by "
                      f"{span(100 * min(1 - c['ratio'] for c in macaq), 100 * max(1 - c['ratio'] for c in macaq), 0)}%")
    n["macaq_bounds"] = (f"lies between {math.floor(100 * min(1 - c['ratio_hi'] for c in macaq))}% and "
                         f"{math.ceil(100 * max(1 - c['ratio_lo'] for c in macaq))}%")
    n["gsq_cut"] = (f"{f_pct(1 - cmp['GSQ vs Unsloth Q2_K']['ratio'], 0)} at Q2_K and "
                    f"{f_pct(1 - cmp['GSQ vs Unsloth Q3_K_M']['ratio'], 0)} at Q3_K_M")
    n["kd_cut"] = (f"{f_pct(1 - cmp['KD vs GPTQ int3 g128']['ratio'], 0)} at int3 and "
                   f"{f_pct(1 - cmp['KD vs GPTQ int2 g128']['ratio'], 0)} at int2")
    kd = cmp[COMPARISONS[-1][0]]
    n["kd_vs_macaq"] = f"{f_pct(kd['ratio'] - 1)} ({f_pct(kd['ratio_lo'] - 1)} to {f_pct(kd['ratio_hi'] - 1)}) higher"
    # distillation
    n["kd_teacher"] = f"Teacher pass, {fmt(t['KD teacher pass'] / 60, 1)} minutes"
    n["kd_bap"] = f"Block-AP, {span(min(t['KD Block-AP']) / 3600, max(t['KD Block-AP']) / 3600, 1)} hours"
    n["kd_e2e"] = f"End-to-end, about {fmt(statistics.median(t['KD end-to-end']) / 60, 0)} minutes"
    gains = [1 - rows[f"kd-w{b}-blockap-e2e"]["kld"] / rows[f"kd-w{b}-blockap"]["kld"] for b in (2, 3)]
    n["kd_gain"] = f"{f_pct(gains[0], 0)} lower KLD at int2 and {f_pct(gains[1], 0)} at int3"
    trace2 = record["kd"]["traces"]["int2"]["end_to_end_val_kl_by_step"]
    trace3 = record["kd"]["traces"]["int3"]["end_to_end_val_kl_by_step"]
    e2, e3 = rows["kd-w2-blockap-e2e"], rows["kd-w3-blockap-e2e"]
    n["kd_val_w2"] = f"fell from {fmt(e2['val_kl_start'], 3)} to {fmt(e2['val_kl_best'], 3)}"
    def tail(trace):  # the last logged point at least 100 steps before the end, and the end
        end = trace[-1]
        return [p for p in trace if p[0] <= end[0] - 100][-1], end
    a2, b2 = tail(trace2)
    a3, b3 = tail(trace3)
    n["kd_tail_w2"] = f"{fmt(a2[1], 4)} → {fmt(b2[1], 4)} over the last {b2[0] - a2[0]} steps"
    n["kd_val_w3"] = (f"fell from {fmt(e3['val_kl_start'], 3)} to {fmt(e3['val_kl_best'], 3)} and moved by "
                      f"{fmt(abs(b3[1] - a3[1]), 5)} over the last {b3[0] - a3[0]} steps")
    hours = [(t["KD teacher pass"] + t["KD Block-AP"][i] + t["KD end-to-end"][i]) / 3600 for i in (0, 1)]
    n["kd_cost"] = (f"about {fmt(4096 * 512 / 1e6, 1)}M training tokens and {span(min(hours), max(hours), 1)} "
                    "GPU-hours per bit width")
    n["gptq_cost"] = (f"{128 * 512:,} calibration tokens and "
                      f"{fmt(statistics.median(t['GPTQ (llm-compressor), per run']) / 60, 1)} minutes")
    bap = record["kd"]["traces"]["int3"]["block_ap_by_layer_val_train_mse"]
    jump = next(i for i in range(1, len(bap)) if bap[i][1] > 10 * bap[i - 1][1])
    n["bap_jump"] = f"from {fmt(bap[jump - 1][1], 3)} at layer {jump - 1} to {fmt(bap[jump][1], 1)} at layer {jump}"
    ops = record["operations_notes"]
    n["idle"] = (f"about {ops['gpu_idle_hours_waiting_on_a_review']} hours while a queue waited on a review, and "
                 f"{ops['gpu_idle_hours_overnight_nothing_queued']} hours overnight")
    n["disk"] = f"{ops['instance_disk_gb']} GB disk"
    # claim audit and exercises
    ctx = record["wikitext_ppl_by_context"]
    every = [v for by_ctx in ctx.values() for v in by_ctx.values()]
    n["ppl_range"] = f"ranges from {fmt(min(every), 2)} to {fmt(max(every), 2)}"
    n["ppl_ctx"] = " / ".join(fmt(ctx["Qwen3-8B"][c], 2) for c in ("512", "2048", "4096", "8192")) + " from 512 to 8192"
    n["ppl_ctx_base"] = " / ".join(fmt(ctx["Qwen3-8B-Base"][c], 2) for c in ("512", "2048", "4096"))
    n["q8"] = f"below Q8_0's {f_kld(rows['ref-Q8_0']['kld'])}"
    ledger = int3_ledger(rows)
    n["e1_total"] = f"Derive the {fmt(rows['gptq-w3']['nominal_size_gb'], 3)} GB"
    n["e1_bits"] = (f"the file costs {fmt(rows['gptq-w3']['nominal_size_gb'] * 8e9 / model['n_params'], 2)} "
                    "bits per parameter")
    n["e1_linears"] = (f"{fmt(ledger['linears'] / 1e9, 3)} GB ({LINEAR_WEIGHTS:,} weights × "
                       f"{fmt(int_g128_bpw(3), 4)} / 8 bytes)")
    n["e1_parts"] = (f"{fmt(ledger['embedding'] / 1e9, 3)} GB, the Q6_K output head {fmt(ledger['head'] / 1e9, 3)} GB, "
                     f"the F32 norms {fmt(ledger['norms'] / 1e6, 1)} MB and the GGUF metadata (vocabulary and merges) "
                     f"{fmt(ledger['metadata'] / 1e6, 1)} MB")
    n["e1_share"] = f"{f_pct(2 * EMBED_VALUES / model['n_params'], 0)} of the parameters"
    n["e3_ppl"] = (f"{f_ppl(rows['kd-w3-blockap-e2e']['ppl_wikitext'])} against "
                   f"{f_ppl(rows['macaq-IQ3_XXS-s2']['ppl_wikitext'])}")
    n["e3_sq"] = (f"{f_ppl(rows['w8a8-smoothquant']['ppl_wikitext'])}, below F16's own "
                  f"{f_ppl(rows['f16']['ppl_wikitext'])}")
    ours, theirs = rows["base-mix-Q3_K_M"]["kld_chunks"], rows["unsloth-Q3_K_M"]["kld_chunks"]
    worst = max(range(len(ours)), key=lambda i: abs(ours[i] - theirs[i]))
    diff = statistics.fmean(ours) - statistics.fmean(theirs)
    n["e3_chunk"] = (f"chunk {worst + 1} alone carries {f_pct((ours[worst] - theirs[worst]) / len(ours) / diff, 0)} "
                     f"of the {fmt(diff, 4)} mean difference ({fmt(ours[worst], 2)} against {fmt(theirs[worst], 2)})")
    proto = record["protocol"]
    per_chunk = proto["kld_base_file_bytes"] / proto["kld_base_chunks"]
    n["e5_reference"] = (f"{fmt(per_chunk / 1e6, 1)} MB per chunk because the vocabulary has 151,936 entries "
                         f"({fmt(proto['kld_base_file_bytes'] / 1e9, 2)} GB for 100 chunks)")
    e5 = (2 * model["n_params"] + f16["file_bytes"] + rows["ref-Q8_0"]["file_bytes"]
          + rows["base-mix-Q4_K_M"]["file_bytes"] + 20 * per_chunk)
    n["e5_disk"] = f"about {fmt(e5 / 1e9, 0)} GB in all"
    return n


def tables(record: dict, cmp_list: list | None = None) -> dict:
    """The page's data tables (and its Module 12 record) as Markdown, generated from the record."""
    rows = rows_by_id(record)
    t = {}

    native = ["f16", "ref-Q8_0", "ref-Q6_K", "base-mix-Q4_K_M", "macaqr-Q4_K_M", "base-pure-IQ4_XS",
              "macaq-IQ4_XS-s2", "base-mix-Q3_K_M", "unsloth-Q3_K_M", "gsq-Q3_K_M", "base-pure-IQ3_XXS",
              "macaq-IQ3_XXS-s2", "base-mix-Q2_K", "unsloth-Q2_K", "gsq-Q2_K", "base-mix-IQ2_M",
              "base-pure-IQ2_XS", "macaq-IQ2_XS-s2", "macaq-IQ2_XS-s4", "base-pure-IQ2_XXS", "macaq-IQ2_XXS-s2"]
    lines = ["| File | Producer | bpw (linears) | File GB | Embedding / head | KLD | Top-1 | Wikitext PPL | Prefill tok/s | Decode tok/s |",
             "|---|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for rid in native:
        r = rows[rid]
        speed = (f_rate(pp(r)), fmt(tg(r), 1)) if "tg128_tok_s_samples" in r else ("—", "—")
        kld = "0 (reference)" if rid == "f16" else f_kld(r["kld"])
        lines.append(f"| {r['label']} | {PRODUCER[r['producer']]} | {fmt(r['bpw_linear'], 2)} | {f_gb(r['file_bytes'])} | "
                     f"{r['token_embd_type']} / {r['output_type']} | {kld} | {f_top1(r['top1_pct'])} | "
                     f"{f_ppl(r['ppl_wikitext'])} | {speed[0]} | {speed[1]} |")
    t["native"] = "\n".join(lines)

    methods = [("RTN", "rtn-w{}"), ("AWQ", "awq-w{}"), ("GPTQ", "gptq-w{}"),
               ("QuIP-style rotation + GPTQ (in-process)", "quip-gptq-w{}"),
               ("OmniQuant (community checkpoint, format assumed)", "omniquant-w{}-tp"),
               ("KD: Block-AP only", "kd-w{}-blockap"), ("KD: Block-AP + end-to-end", "kd-w{}-blockap-e2e")]
    lines = [f"| Method | int2 ({fmt(int_g128_bpw(2), 2)} bpw) | int3 ({fmt(int_g128_bpw(3), 2)} bpw) | "
             f"int4 ({fmt(int_g128_bpw(4), 2)} bpw) |", "|---|---|---|---|"]
    for name, pattern in methods:
        cells = []
        for bits in (2, 3, 4):
            r = rows.get(pattern.format(bits))
            cells.append("—" if r is None else f"{f_kld(r['kld'])} / {f_ppl(r['ppl_wikitext'])} / {f_top1(r['top1_pct'])}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    t["int_g128"] = "\n".join(lines)

    other = ["aqlm-w2-tp", "aqlm-w3-tp", "rco-2.5", "rco-2.75", "rco-3.0", "rco-db-uniform-w3", "billm-ours", "billm-tp"]
    lines = ["| Method | Producer | bpw (linears) | KLD | Wikitext PPL | Top-1 |", "|---|---|---:|---:|---:|---:|"]
    for rid in other:
        r = rows[rid]
        bpw = "~1.1" if rid.startswith("billm") else fmt(r["bpw_linear"], 2)
        lines.append(f"| {r['label']} | {PRODUCER[r['producer']]} | {bpw} | {f_kld(r['kld'])} | "
                     f"{f_ppl(r['ppl_wikitext'])} | {f_top1(r['top1_pct'])} |")
    t["other"] = "\n".join(lines)

    act = ["macaq-w4a4", "macaq-w4a4-ablated", "mxfp4-rtn-w4a4", "spinquant-mxfp4-w4a4", "spinquant-rot-only",
           "w8a8-smoothquant", "w8a8-rtn", "w8a8-gptq", "hf-bf16-none"]
    lines = ["| Method | Producer | Format | KLD | Wikitext PPL | Top-1 |", "|---|---|---|---:|---:|---:|"]
    for rid in act:
        r = rows[rid]
        lines.append(f"| {r['label']} | {PRODUCER[r['producer']]} | {r['format']} | {f_kld(r['kld'])} | "
                     f"{f_ppl(r['ppl_wikitext'])} | {f_top1(r['top1_pct'])} |")
    t["activations"] = "\n".join(lines)

    lines = ["| Comparison | Baseline KLD | Candidate KLD | Change in KLD (95% interval) |", "|---|---:|---:|---:|"]
    for c in (cmp_list if cmp_list is not None else comparisons(rows)):
        change = (f"{f_signed_pct(c['ratio'] - 1, 1)} ({f_signed_pct(c['ratio_lo'] - 1, 1)} to "
                  f"{f_signed_pct(c['ratio_hi'] - 1, 1)})")
        lines.append(f"| {c['name']} | {f_kld(c['baseline_kld'])} | {f_kld(c['candidate_kld'])} | {change} |")
    t["comparisons"] = "\n".join(lines)

    lines = ["| File | Streamed GB per token | Measured decode tok/s | One-rate model (error) | Two-term model (error) |",
             "|---|---:|---:|---:|---:|"]
    for s in speed_table(rows):
        label = rows[s["id"]]["label"]
        two = "fit point" if s["fit_point"] else f"{fmt(s['two'], 0)} ({f_signed_pct(s['two_err'])})"
        one = "fit point" if s["id"] == "f16" else f"{fmt(s['single'], 0)} ({f_signed_pct(s['single_err'])})"
        lines.append(f"| {label} | {f_gb(s['streamed'])} | {fmt(s['measured'], 1)} | {one} | {two} |")
    t["speed"] = "\n".join(lines)

    lines = ["| Format | Plain decode tok/s | MACaQ decode tok/s (default path) | Slowdown | Extra time per token |",
             "|---|---:|---:|---:|---:|"]
    for o in macaq_overheads(rows):
        name = rows[o["macaq"]]["label"].replace("MACaQ ", "")
        lines.append(f"| {name} | {fmt(o['plain_tg'], 1)} | {fmt(o['macaq_tg'], 1)} | {f_pct(o['slowdown'])} | "
                     f"{fmt(o['extra_ms'], 2)} ms |")
    t["macaq_speed"] = "\n".join(lines)

    kd = [("RTN starting point", "rtn-w{}"), ("GPTQ", "gptq-w{}"), ("After Block-AP", "kd-w{}-blockap"),
          ("After end-to-end", "kd-w{}-blockap-e2e")]
    lines = ["| Stage | int2 g128: KLD / PPL / top-1 | int3 g128: KLD / PPL / top-1 |", "|---|---|---|"]
    for name, pattern in kd:
        cells = []
        for bits in (2, 3):
            r = rows[pattern.format(bits)]
            cells.append(f"{f_kld(r['kld'])} / {f_ppl(r['ppl_wikitext'])} / {f_top1(r['top1_pct'])}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    t["kd"] = "\n".join(lines)

    usage = {"native": "llama.cpp, MACaQ, GSQ and Unsloth GGUF files",
             "exported": "a method's dequantized linears written into an F16 GGUF template",
             "in_process": "a Python model on the same tokens, against llama.cpp's saved F16 logits"}
    lines = ["| Scoring path | Used for | Floor row | Floor KLD |", "|---|---|---|---:|"]
    for path, rid in record["path_floor_rows"].items():
        floor = "0 (by construction)" if path == "native" else f_kld(rows[rid]["kld"])
        lines.append(f"| {path.replace('_', '-')} | {usage[path]} | {rows[rid]['label']} | {floor} |")
    t["floors"] = "\n".join(lines)

    tm = record["timings_seconds"]

    def minutes(values):
        return f"{span(min(values) / 60, max(values) / 60, 1)} min"
    lines = ["| Step | Time on the RTX 5090 |", "|---|---:|",
             f"| imatrix (128 chunks of 512 tokens) | {fmt(tm['imatrix'], 0)} s |",
             f"| llama.cpp IQ quantization, per file | {minutes(tm['llama.cpp IQ quantization, per file'])} |",
             f"| MACaQ GGUF, per file | {minutes(tm['MACaQ GGUF, per file'])} |",
             f"| AWQ, per run | {minutes(tm['AWQ (llm-compressor), per run'])} |",
             f"| GPTQ, per run | {minutes(tm['GPTQ (llm-compressor), per run'])} |",
             f"| QuIP-style rotation + GPTQ, per run | {minutes(tm['QuIP-style + GPTQ, per run'])} |",
             f"| BiLLM, our run | {fmt(tm['BiLLM (our run)'] / 60, 0)} min |",
             f"| KD teacher pass (shared by both bit widths) | {fmt(tm['KD teacher pass'] / 60, 1)} min |",
             f"| KD Block-AP, per bit width | {span(min(tm['KD Block-AP']) / 3600, max(tm['KD Block-AP']) / 3600, 2)} h |",
             f"| KD end-to-end, per bit width | {minutes(tm['KD end-to-end'])} |"]
    t["timings"] = "\n".join(lines)

    ctx = record["wikitext_ppl_by_context"]
    m2, m3 = rows["macaq-IQ2_XS-s4"], rows["macaq-IQ3_XXS-s2"]
    band = [r for r in rows.values() if r["producer"] != "control" and r["bpw_linear"] and 2.5 <= r["bpw_linear"] <= 3.0]
    best = min(band, key=lambda r: r["kld"])
    lines = ["| Evidence, measured here | Value |", "|---|---|",
             f"| MACaQ files on either side of 2.75 bits | {m2['label'].replace('MACaQ ', '')} at "
             f"{fmt(m2['bpw_linear'], 2)} bpw: KLD {f_kld(m2['kld'])}; {m3['label'].replace('MACaQ ', '')} at "
             f"{fmt(m3['bpw_linear'], 2)} bpw: {f_kld(m3['kld'])} |",
             f"| Best file from 2.5 to 3.0 bpw | {best['label']} at {fmt(best['bpw_linear'], 2)} bpw: {f_kld(best['kld'])} |",
             f"| Q8_0, {fmt(rows['ref-Q8_0']['bpw_linear'], 1)} bpw | {f_kld(rows['ref-Q8_0']['kld'])} |",
             f"| MACaQ rotation only, no quantization | {f_kld(rows['macaq-transform-only-f16']['kld'])} |",
             f"| Unquantized BF16 in Python against llama.cpp's F16 | {f_kld(rows['hf-bf16-none']['kld'])} |",
             "| Qwen3-8B F16 wikitext perplexity at context 512 / 2048 / 4096 / 8192 | "
             + " / ".join(fmt(ctx["Qwen3-8B"][c], 2) for c in ("512", "2048", "4096", "8192")) + " |",
             "| Qwen3-8B-Base F16 wikitext perplexity at context 512 / 2048 / 4096 | "
             + " / ".join(fmt(ctx["Qwen3-8B-Base"][c], 2) for c in ("512", "2048", "4096")) + " |"]
    t["claim"] = "\n".join(lines)
    t["module12_record"] = module12_record(record)
    return t


def module12_record(record: dict) -> str:
    """Module 12's report template, filled for one third-party file. Unknown values stay null."""
    rows = rows_by_id(record)
    r = rows["gsq-Q2_K"]
    src = r["source"]
    hw = record["hardware"]
    tgs = sorted(r["tg128_tok_s_samples"])
    return "\n".join([
        "status: measured",
        f"model_revision: {record['model']['repo']}@{record['model']['revision']}",
        f"quant_artifact_sha256: {src['sha256']}  # {src['repo']}/{src['file']}",
        f"runtime_revision: llama.cpp bundled in huawei-csl/MACaQ@{record['software']['llama_cpp']['commit']}",
        f"device: {hw['gpu']} 32 GB, driver {hw['driver']}, power limit {hw['power_limit_w']['value']} W "
        "in one snapshot, clocks not logged",
        f"workload_hash: {record['data']['wikitext-2-raw/wiki.test.raw']}  # wiki.test.raw",
        "sampling: none (teacher-forced scoring; llama-bench decodes without sampling)",
        "context_and_output_lengths: quality at context 512, 100 chunks of 255 scored tokens; speed pp512 and tg128",
        "batch_and_concurrency: batch 1, one stream",
        "target_drafter_and_K: null  # no speculative decoding",
        "kv_and_recurrent_state_policy: f16 KV cache, llama-bench defaults; no recurrent state",
        "calibration_ids_hash: null  # the publisher's calibration data is not known",
        "quality_gate_and_mask: null  # no gate was declared before the run; KLD over scored positions only",
        f"raw_results_path: labs/{RECORD.name}  # row {r['id']}",
        f"latency_interval: decode {fmt(tg(r), 1)} tok/s, median of 3 back-to-back runs ({span(tgs[0], tgs[-1], 1)})",
        f"quality_results: {{kld: {f_kld(r['kld'])}, kld_chunk_se: {fmt(chunk_se(r['kld_chunks']), 4)}, "
        f"top1: {f_top1(r['top1_pct'])}, wikitext_ppl: {f_ppl(r['ppl_wikitext'])}}}",
        f"estimated_traffic_bytes: {streamed_bytes(r):.3e}  # per token: file minus token embedding",
        "measured_dram_bytes: null",
        "limitations: [one model, English text only, no task accuracy, three sequential timing runs]",
    ])


# ---------- page check ----------

def norm(text: str) -> str:
    return " ".join(text.split())


def _bounded(phrase: str) -> str:
    pattern = re.escape(phrase)
    if phrase[0].isdigit():
        pattern = r"(?<![0-9.])(?<![0-9],)" + pattern
    if phrase[-1].isdigit():
        pattern += r"(?![0-9]|[.,][0-9])"
    return pattern


def render(record: dict) -> tuple:
    """(tables, phrases) for a record, computing the bootstrap intervals once."""
    cmp_list = comparisons(rows_by_id(record))
    return tables(record, cmp_list), numbers(record, cmp_list)


def page_mismatches(record: dict, page_text: str, rendered: tuple | None = None) -> list:
    """Tables must appear verbatim; every phrase exactly once in the prose, outside the generated tables."""
    page = norm(page_text)
    generated, phrases = rendered if rendered is not None else render(record)
    missing = [f"table {name}" for name, block in generated.items() if norm(block) not in page]
    prose = page
    for block in generated.values():
        prose = prose.replace(norm(block), " ")
    for key, value in phrases.items():
        count = len(re.findall(_bounded(norm(value)), prose))
        if count != 1:
            # a second copy could drift unnoticed, so each phrase is printed once and referred to elsewhere
            missing.append(f"phrase {key}: {value!r} appears {count} times in the prose")
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tables", action="store_true", help="also print the Markdown tables")
    parser.add_argument("--check", action="store_true", help="list page text that no longer matches the record")
    args = parser.parse_args()
    record = load()
    rendered = render(record)
    for key, value in rendered[1].items():
        print(f"{key:22s} {value}")
    if args.tables:
        for name, table in rendered[0].items():
            print(f"\n<!-- {name} -->\n{table}")
    if args.check:
        problems = page_mismatches(record, PAGE.read_text(encoding="utf-8"), rendered)
        print("\n" + ("page matches the record" if not problems else "\n".join(problems)))


if __name__ == "__main__":
    main()
