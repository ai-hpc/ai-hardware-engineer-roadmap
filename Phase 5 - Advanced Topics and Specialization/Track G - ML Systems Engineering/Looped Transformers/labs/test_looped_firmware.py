"""Float32 C looped block (the firmware) against the float64 Python reference."""
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tiny_looped import export_c_header, looped_forward, random_block

LABS = Path(__file__).resolve().parent
BLOCK = LABS / "firmware" / "looped_block"
CFLAGS = ["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wdouble-promotion", "-Wshadow"]


def build(directory: Path) -> Path:
    """Compile lb_host against directory/looped_weights.h (an absolute path, so no include-order surprises)."""
    binary = directory / "lb_host"
    header = f'-DLB_WEIGHTS_HEADER="{directory / "looped_weights.h"}"'
    subprocess.run(["cc", *CFLAGS, header, "-I", str(BLOCK), str(BLOCK / "looped_block.c"),
                    str(BLOCK / "lb_host.c"), "-o", str(binary), "-lm"], check=True)
    return binary


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("cc"), "Linux and cc required")
class LoopedBlockFirmware(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="looped-block-")
        cls.params = random_block(16, 2, 32, seed=0)
        export_c_header(cls.params, Path(cls.tmp.name) / "looped_weights.h")
        cls.binary = build(Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_c(self, x, loops, inject=1, loop_norm=1, tol=0.0):
        text = f"{len(x)} {loops} {inject} {loop_norm} {tol!r}\n" + "\n".join(" ".join(map(repr, v)) for v in x)
        out = subprocess.run([str(self.binary)], input=text, capture_output=True, text=True, check=True).stdout
        lines = out.splitlines()
        loops_run = int(lines[0].split()[1])
        residuals = list(map(float, lines[1].split()[1:]))
        return [list(map(float, line.split())) for line in lines[2:]], loops_run, residuals

    def test_committed_example_header_is_current(self):
        regenerated = (Path(self.tmp.name) / "looped_weights.h").read_text()
        self.assertEqual((BLOCK / "looped_weights.h").read_text(), regenerated)

    def test_float32_matches_reference(self):
        rng = random.Random(2)
        x = [[rng.gauss(0, 1) for _ in range(16)] for _ in range(8)]
        for loops, inject, loop_norm in ((1, 1, 1), (4, 1, 1), (8, 0, 1), (3, 1, 0)):
            ref, ref_res = looped_forward(self.params, x, loops, bool(inject), bool(loop_norm))
            got, loops_run, res = self.run_c(x, loops, inject, loop_norm)
            self.assertEqual(loops_run, loops)
            worst = max(abs(a - b) / (1.0 + abs(b)) for gv, rv in zip(got, ref) for a, b in zip(gv, rv))
            self.assertLess(worst, 1e-4, f"loops={loops} inject={inject} norm={loop_norm}")
            for a, b in zip(res, ref_res):
                self.assertAlmostEqual(a, b, delta=1e-4 * max(1.0, b))

    def test_early_exit_agrees_with_reference(self):
        p = random_block(16, 2, 32, seed=0, scale=0.05)
        with tempfile.TemporaryDirectory() as d:
            export_c_header(p, Path(d) / "looped_weights.h")
            binary = build(Path(d))
            x = [[0.1 * ((i * 7 + j) % 13 - 6) for j in range(16)] for i in range(8)]
            _, ref_res = looped_forward(p, x, 30, True, True, tol=1e-3)
            text = f"8 30 1 1 0.001\n" + "\n".join(" ".join(map(repr, v)) for v in x)
            out = subprocess.run([str(binary)], input=text, capture_output=True, text=True, check=True).stdout
        self.assertEqual(int(out.splitlines()[0].split()[1]), len(ref_res))
        self.assertLess(len(ref_res), 30)

    def test_bad_arguments_are_rejected(self):
        proc = subprocess.run([str(self.binary)], input="0 1 1 1 0\n", capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)
        x = [[0.0] * 16]
        proc = subprocess.run([str(self.binary)], input="1 99 1 1 0\n" + " ".join("0" for _ in range(16)),
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 3)
        self.assertEqual(len(x), 1)


if __name__ == "__main__":
    unittest.main()
