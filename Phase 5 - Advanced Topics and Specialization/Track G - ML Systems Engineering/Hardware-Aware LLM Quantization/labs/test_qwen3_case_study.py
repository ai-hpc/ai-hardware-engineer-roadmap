"""Offline checks of the Qwen3-8B case study: the measured record, the analysis and the page that prints it."""
import copy
import json
import re
import statistics
import unittest

import qwen3_case_study as cs

PATHS = {"native", "exported", "in_process"}
PRODUCERS = {"ours", "control", "third_party_file", "style_approximation"}
REQUIRED = {"id", "label", "path", "producer", "method", "format", "calibration", "bpw_linear", "kld",
            "kld_se_llamacpp", "top1_pct", "ppl_wikitext", "ppl_fineweb_heldout"}


def norm(text):
    return " ".join(text.split())


# Edits a careless page change could make; each must be caught (the first is prose, the last a table cell).
PROSE_EDITS = [("within 7%", "within 9%"), ("304.0 tok/s against 304.1", "305.0 tok/s against 304.1"),
               ("chunk 98 alone", "chunk 12 alone"), ("45% at Q3_K_M", "54% at Q3_K_M"),
               ("3.3–3.4 GPU-hours", "4.3–4.4 GPU-hours"), ("1,534 GB/s", "1,543 GB/s"),
               ("0.58–0.66 ms per token", "0.48–0.66 ms per token"),
               ("| GSQ Q2_K | third-party file | 2.95 | 3.28 | Q2_K / Q6_K | 0.157 |",
                "| GSQ Q2_K | third-party file | 2.95 | 3.28 | Q2_K / Q6_K | 0.158 |")]


class RecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = cs.load()
        cls.rows = cs.rows_by_id(cls.record)
        cls.page_text = cs.PAGE.read_text(encoding="utf-8")
        cls.rendered = cs.render(cls.record)
        cls.page = norm(cls.page_text)
        cls.doc_ids = json.loads(cs.DOC_IDS.read_text(encoding="utf-8"))

    def test_schema_and_labels(self):
        self.assertEqual(self.record["status"], "measured")
        self.assertEqual(len(self.record["rows"]), 66)
        self.assertEqual(len(self.rows), 66, "row ids must be unique")
        for row in self.record["rows"]:
            self.assertTrue(REQUIRED <= row.keys(), row["id"])
            self.assertIn(row["path"], PATHS, row["id"])
            self.assertIn(row["producer"], PRODUCERS, row["id"])
            self.assertIn(row["calibration"], self.record["calibration"], row["id"])
            if row["producer"] == "third_party_file":
                self.assertRegex(row["source"]["revision"], r"^[0-9a-f]{40}$", row["id"])
            for key in ("pp512_tok_s_samples", "tg128_tok_s_samples"):
                if key in row:
                    self.assertEqual(len(row[key]), 3, row["id"])
        for path, rid in self.record["path_floor_rows"].items():
            self.assertEqual(self.rows[rid]["path"], path)

    def test_no_local_paths_or_credentials(self):
        for path in (cs.RECORD, cs.DOC_IDS, cs.PAGE):
            text = path.read_text(encoding="utf-8")
            for needle in ("/workspace", "/home/", "/tmp/", "hf_", "ghp_"):
                self.assertNotIn(needle, text, f"{path.name}: {needle}")
            self.assertIsNone(re.search(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}", text), f"{path.name}: e-mail address")
            self.assertIsNone(re.search(r"\b\d{1,3}(\.\d{1,3}){3}:\d+\b", text), f"{path.name}: host:port")

    def test_bits_per_weight(self):
        for row in self.record["rows"]:
            m = re.match(r"^int([234]) g128 asym$", row["format"])
            if m and "bpw_basis" not in row:
                self.assertAlmostEqual(row["bpw_linear"], cs.int_g128_bpw(int(m.group(1))), places=4, msg=row["id"])
        self.assertEqual(cs.mxfp4_bpw(), 4.25)
        for rid in ("mxfp4-rtn-w4a4", "macaq-w4a4-ablated", "spinquant-mxfp4-w4a4"):
            self.assertAlmostEqual(self.rows[rid]["bpw_linear"], 4.25, places=4)
        self.assertAlmostEqual(self.rows["macaq-w4a4"]["bpw_linear"], 4.25 + 21233664 / cs.LINEAR_WEIGHTS, places=4)
        params = cs.LINEAR_WEIGHTS + 2 * cs.EMBED_VALUES + cs.NORM_VALUES
        self.assertEqual(params, self.record["model"]["n_params"])
        ledger = cs.int3_ledger(self.rows)
        self.assertAlmostEqual(ledger["total"] / 1e9, self.rows["gptq-w3"]["nominal_size_gb"], places=3)
        self.assertTrue(0 < ledger["metadata"] < 10e6, "GGUF metadata should be a few MB")

    def test_floors_bound_every_row(self):
        self.assertLessEqual(abs(self.rows["f16"]["kld"]), 1e-4)
        self.assertAlmostEqual(self.rows["template-noop"]["kld"], 0.001736, places=6)
        self.assertAlmostEqual(self.rows["hf-bf16-none"]["kld"], 0.000735, places=6)
        floors = {path: max(self.rows[rid]["kld"], 0.0) for path, rid in self.record["path_floor_rows"].items()}
        for row in self.record["rows"]:
            if row["producer"] != "control":
                self.assertGreater(row["kld"], floors[row["path"]], row["id"])

    def test_chunks_reproduce_the_printed_means(self):
        with_chunks = [r for r in self.record["rows"] if "kld_chunks" in r]
        self.assertGreaterEqual(len(with_chunks), 40)
        for row in with_chunks:
            self.assertEqual(len(row["kld_chunks"]), 100, row["id"])
            self.assertAlmostEqual(statistics.fmean(row["kld_chunks"]), row["kld"], delta=1e-4, msg=row["id"])

    def test_document_ids(self):
        splits = self.doc_ids["splits"]
        self.assertEqual({k: v["docs"] for k, v in splits.items()}, {"calibration": 116, "heldout": 152, "train": 2154})
        sets = {k: set(v["ids"]) for k, v in splits.items()}
        for name, ids in sets.items():
            self.assertEqual(len(ids), splits[name]["docs"], name)
            self.assertRegex(splits[name]["sha256"], r"^[0-9a-f]{64}$")
        self.assertFalse(sets["calibration"] & sets["heldout"])
        self.assertFalse(sets["train"] & (sets["calibration"] | sets["heldout"]))

    def test_speed_models(self):
        table = cs.speed_table(self.rows)
        checked = [r for r in table if not r["fit_point"]]
        self.assertEqual(len(checked), 12)
        for r in checked:
            self.assertLess(abs(r["two_err"]), 0.075, r["id"])
        one = [r for r in table if r["id"] != "f16"]
        self.assertTrue(all(r["single_err"] > 0.05 for r in one), "one rate fitted on F16 over-predicts every file")
        for o in cs.macaq_overheads(self.rows):
            self.assertTrue(0.5 < o["extra_ms"] < 0.7, o["macaq"])

    def test_bootstrap_is_deterministic_and_checks_input(self):
        a, b = self.rows["unsloth-Q2_K"]["kld_chunks"], self.rows["gsq-Q2_K"]["kld_chunks"]
        first = cs.paired_ratio(a, b, n_boot=200)
        self.assertEqual(first, cs.paired_ratio(a, b, n_boot=200))
        self.assertLess(first[1], first[0])
        self.assertLess(first[0], first[2])
        with self.assertRaises(ValueError):
            cs.paired_ratio(a, b[:-1])

    def test_page_prints_the_record(self):
        missing = cs.page_mismatches(self.record, self.page_text, self.rendered)
        self.assertFalse(missing, "the page no longer matches the record: " + "; ".join(missing))

    def test_record_drift_is_caught(self):
        drifted = copy.deepcopy(self.record)
        row = [r for r in drifted["rows"] if r["id"] == "gsq-Q2_K"][0]
        row["kld"] += 0.01
        row["tg128_tok_s_samples"] = [s * 1.1 for s in row["tg128_tok_s_samples"]]
        missing = " ".join(cs.page_mismatches(drifted, self.page_text))
        for item in ("table native", "table speed", "phrase gsq_speed"):
            self.assertIn(item, missing)

    def test_every_quoted_number_is_checked(self):
        """Change one digit inside each phrase's prose occurrence; the check must notice every time."""
        generated, phrases = self.rendered
        page = self.page  # whitespace-normalised, as the check sees it
        blocks = [norm(block) for block in generated.values()]
        for key, value in phrases.items():
            value = norm(value)
            digit = next((i for i, ch in enumerate(value) if ch.isdigit()), None)
            if digit is None:
                continue
            changed = value[:digit] + ("1" if value[digit] != "1" else "2") + value[digit + 1:]
            spots = [m.start() for m in re.finditer(re.escape(value), page)
                     if not any(value in block and page.find(block) <= m.start() < page.find(block) + len(block)
                                for block in blocks)]
            self.assertTrue(spots, f"{key} is not in the prose")
            i = spots[0]
            edited = page[:i] + changed + page[i + len(value):]
            self.assertTrue(cs.page_mismatches(self.record, edited, self.rendered), f"digit change not caught: {key}")

    def test_page_edits_are_caught(self):
        for old, new in PROSE_EDITS:
            self.assertEqual(self.page_text.count(old), 1, old)
            edited = self.page_text.replace(old, new)
            self.assertTrue(cs.page_mismatches(self.record, edited, self.rendered),
                            f"edit not caught: {old!r} -> {new!r}")


if __name__ == "__main__":
    unittest.main()
