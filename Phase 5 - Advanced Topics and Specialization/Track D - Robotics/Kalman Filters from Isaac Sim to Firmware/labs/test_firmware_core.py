"""Parity tests: the float32 C core (the firmware) against the float64 Python references.

Two builds of the same C source answer two different questions:

* ``-DKF_USE_DOUBLE``: is the C *logic* identical to the reference? Results must
  agree to about 1e-9, i.e. to round-off.
* the float32 firmware build: is single precision *good enough*? The tolerance
  is physical, not arbitrary: numerical error must be small next to the
  uncertainty the filter itself reports (1 % of a standard deviation for the
  planar EKF). For attitude, round-off in the unobservable yaw direction is never
  corrected by gravity and accumulates; it must stay well below one standard
  deviation, and the test checks that it really does live in yaw.

Every accept/reject decision must match, and the fixtures assert that no decision
is close enough to its threshold to flip between float32 and float64.
"""
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ekf_planar import PlanarEKF, PlanarParams, apply, default_p0, events_from_log
from eskf_attitude import AttitudeESKF, AttitudeParams
from hil_protocol import decode, encode
from kfmath import quad_inv, wrap_angle
from quat import local_error, q_to_rotmat
from sim_log import synthetic_drive, synthetic_tilt

LABS = Path(__file__).resolve().parent
CORE, HOST = LABS / "firmware" / "kf_core", LABS / "firmware" / "host"
CFLAGS = ["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wdouble-promotion", "-Wshadow"]
STATUS = {"ok": 0, "gated": 1, "non_finite": 2, "dynamic": 3}


def build(out: Path, sources, double: bool = False) -> None:
    flags = [f for f in CFLAGS if f != "-Wdouble-promotion"] + ["-DKF_USE_DOUBLE"] if double else CFLAGS
    subprocess.run(["cc", *flags, "-I", str(CORE), *map(str, sources), "-o", str(out), "-lm"], check=True)


def r(value: float) -> str:
    return repr(float(value))


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("cc"), "Linux and cc required")
class FirmwareCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="kf-core-")
        cls.host = Path(cls.tmp.name) / "kf_host"
        build(cls.host, [CORE / "kf_core.c", CORE / "kf_frame.c", HOST / "kf_host.c"])
        cls.host_double = Path(cls.tmp.name) / "kf_host_double"
        build(cls.host_double, [CORE / "kf_core.c", CORE / "kf_frame.c", HOST / "kf_host.c"], double=True)
        cls.rt = Path(cls.tmp.name) / "kf_rt_linux"
        build(cls.rt, [CORE / "kf_core.c", HOST / "kf_rt_linux.c"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_host(self, commands, check=True, binary=None):
        proc = subprocess.run([str(binary or self.host)], input="\n".join(commands) + "\n", capture_output=True,
                              text=True, check=check, timeout=60)
        return proc.stdout.splitlines() if check else proc

    _cache: dict = {}

    def cached(self, key, build_case):
        """The Python reference runs are the slow part: compute each once per test run."""
        if key not in FirmwareCore._cache:
            FirmwareCore._cache[key] = build_case()
        return FirmwareCore._cache[key]

    # ------------------------------------------------------------------ planar EKF
    def planar_case(self):
        return self.cached("planar", self._planar_case)

    def _planar_case(self):
        """Command stream for the C harness plus the float64 reference results."""
        params = PlanarParams()
        log = synthetic_drive(seed=7, slip=(9.0, 10.0, 0.4))
        robot, gates, p0 = log.manifest["robot"], params.gates(), default_p0()
        commands = [" ".join(["pcfg", *map(r, (params.sigma_a, params.sigma_alpha, params.sigma_bw,
                                              params.gyro_sigma, params.sigma_wheel_v, params.sigma_wheel_w,
                                              params.sigma_fix, gates["wheel"], gates["gyro"], gates["fix"]))]),
                    " ".join(["pinit"] + ["0"] * 6 + [r(p0[i][i]) for i in range(6)])]
        status, dumps, ekf = [], [], PlanarEKF(params)
        names = {"gyro": ("gyr", "gyro"), "wheels": ("whl", "wheel"), "fix": ("fix", "fix")}
        for i, event in enumerate(events_from_log(log.rows, robot["wheel_radius"], robot["track_width"])):
            result = apply(ekf, event)
            if event.kind == "predict":
                commands.append(f"pred {r(event.data[0])}")
            else:
                cmd, gate_name = names[event.kind]
                commands.append(" ".join([cmd, *map(r, event.data)]))
                status.append((cmd, STATUS[result.reason]))
                margin = abs(result.nis - gates[gate_name]) / gates[gate_name]
                self.assertGreater(margin, 0.02, f"fixture decision too close to the gate at event {i}")
            if i % 500 == 499:
                commands.append("pdump")
                dumps.append((list(ekf.x), [list(row) for row in ekf.P]))
        return commands, status, dumps

    def planar_outputs(self, binary, commands):
        out = self.run_host(commands, binary=binary)
        status = [(line.split()[0], int(line.split()[1])) for line in out if line.split()[0] in ("gyr", "whl", "fix")]
        states = [list(map(float, line.split()[1:])) for line in out if line.startswith("state")]
        covs = [list(map(float, line.split()[1:])) for line in out if line.startswith("cov")]
        return status, states, covs

    def test_planar_logic_is_exact_in_double_precision(self):
        commands, status_ref, dumps = self.planar_case()
        status, states, covs = self.planar_outputs(self.host_double, commands)
        self.assertEqual(status, status_ref)
        for (x_ref, p_ref), x_c, p_c in zip(dumps, states, covs):
            for i in range(6):
                self.assertAlmostEqual(x_c[i], x_ref[i], delta=1e-9 * (1 + abs(x_ref[i])))
                for j in range(6):
                    self.assertAlmostEqual(p_c[6 * i + j], p_ref[i][j], delta=1e-9 * math.sqrt(p_ref[i][i] * p_ref[j][j]))

    def test_planar_float32_error_is_negligible_next_to_uncertainty(self):
        commands, status_ref, dumps = self.planar_case()
        status, states, covs = self.planar_outputs(self.host, commands)
        self.assertEqual(status, status_ref)
        self.assertIn(("whl", 1), status)                   # the slip really was gated
        self.assertEqual(len(states), len(dumps))
        for (x_ref, p_ref), x_c, p_c in zip(dumps, states, covs):
            for i in range(6):
                delta = wrap_angle(x_c[i] - x_ref[i]) if i == 2 else x_c[i] - x_ref[i]
                self.assertLessEqual(abs(delta), 0.01 * math.sqrt(p_ref[i][i]) + 1e-6)
                for j in range(6):
                    scale = math.sqrt(p_ref[i][i] * p_ref[j][j])
                    self.assertLessEqual(abs(p_c[6 * i + j] - p_ref[i][j]), 1e-3 * scale + 1e-12)

    def test_output_is_deterministic_and_rejects_non_finite_input(self):
        commands = self.planar_case()[0][:2] + ["pred 0.005", "gyr 0.01", "pdump", "gyr nan", "pdump"]
        first, second = self.run_host(commands), self.run_host(commands)
        self.assertEqual(first, second)
        self.assertEqual(first[3].split()[:2], ["gyr", "2"])
        self.assertEqual(first[1:3], first[4:6])           # state and covariance unchanged
        bad = self.run_host(["pcfg 1 2"], check=False)
        self.assertEqual(bad.returncode, 2)

    # ------------------------------------------------------------------ attitude ESKF
    def attitude_case(self):
        return self.cached("attitude", self._attitude_case)

    def _attitude_case(self):
        params = AttitudeParams()
        log = synthetic_tilt(seed=13, shake=(12.0, 13.0, 3.0))   # seed chosen: no decision within 2 % of a gate
        f = AttitudeESKF(params)
        commands = [" ".join(["acfg", *map(r, (params.gyro_density, params.bias_rw, params.accel_sigma,
                                              params.gravity, params.accel_gate, f.nis_gate)),
                              "1" if params.trapezoid else "0"]),
                    " ".join(["ainit", "1", "0", "0", "0", "0", "0", "0", r(f.P[0][0]), r(f.P[3][3])])]
        status, dumps, prev = [], [], None
        for i, row in enumerate(log.rows):
            gyro = (row["gyro_x"], row["gyro_y"], row["gyro_z"])
            acc = (row["acc_x"], row["acc_y"], row["acc_z"])
            if prev is not None:
                f.predict(gyro, row["t"] - prev)
                commands.append(" ".join(["apred", *map(r, gyro), r(row["t"] - prev)]))
            prev = row["t"]
            margin = abs(abs(math.sqrt(sum(a * a for a in acc)) - params.gravity) - params.accel_gate)
            self.assertGreater(margin, 1e-4, f"fixture too close to the dynamic gate at row {i}")
            result = f.update_accel(acc)
            if result.reason != "dynamic":
                self.assertGreater(abs(result.nis - f.nis_gate) / f.nis_gate, 0.02, f"NIS too close to gate at row {i}")
            commands.append(" ".join(["aacc", *map(r, acc)]))
            status.append(STATUS[result.reason])
            if i % 500 == 499:
                commands.append("adump")
                dumps.append((f.q, list(f.b), [list(row_) for row_ in f.P]))
        return commands, status, dumps

    def attitude_outputs(self, binary, commands):
        out = self.run_host(commands, binary=binary)
        status = [int(line.split()[1]) for line in out if line.startswith("aacc")]
        states = [list(map(float, line.split()[1:])) for line in out if line.startswith("astate")]
        covs = [list(map(float, line.split()[1:])) for line in out if line.startswith("acov")]
        return status, states, covs

    def test_attitude_logic_is_exact_in_double_precision(self):
        commands, status_ref, dumps = self.attitude_case()
        status, states, covs = self.attitude_outputs(self.host_double, commands)
        self.assertEqual(status, status_ref)
        for (q_ref, b_ref, p_ref), s_c, p_c in zip(dumps, states, covs):
            self.assertLess(math.sqrt(sum(e * e for e in local_error(tuple(s_c[:4]), q_ref))), 1e-8)
            for i in range(3):
                self.assertAlmostEqual(s_c[4 + i], b_ref[i], delta=1e-10)
            for i in range(6):
                for j in range(6):
                    self.assertAlmostEqual(p_c[6 * i + j], p_ref[i][j], delta=1e-8 * math.sqrt(p_ref[i][i] * p_ref[j][j]))

    def test_attitude_float32_drift_stays_small_and_lives_in_yaw(self):
        commands, status_ref, dumps = self.attitude_case()
        status, states, covs = self.attitude_outputs(self.host, commands)
        self.assertEqual(status, status_ref)
        self.assertIn(STATUS["dynamic"], status)
        worst_yaw = worst_tilt = 0.0
        for (q_ref, b_ref, p_ref), s_c, p_c in zip(dumps, states, covs):
            delta = local_error(tuple(s_c[:4]), q_ref)
            # Distance in units of the filter's own attitude uncertainty (Mahalanobis); measured 0.05.
            self.assertLess(math.sqrt(quad_inv(list(delta), [row[:3] for row in p_ref[:3]])), 0.25)
            rot = q_to_rotmat(q_ref)
            world = [sum(rot[a][b] * delta[b] for b in range(3)) for a in range(3)]
            worst_tilt = max(worst_tilt, math.hypot(world[0], world[1]))
            worst_yaw = max(worst_yaw, abs(world[2]))
            for i in range(3):
                self.assertLessEqual(abs(s_c[4 + i] - b_ref[i]), 0.2 * math.sqrt(p_ref[3 + i][3 + i]))  # measured 0.05
        self.assertLess(worst_tilt, 1e-4)              # observable roll/pitch: gravity keeps correcting them
        self.assertGreater(worst_yaw, 5 * worst_tilt)  # unobservable yaw keeps the float32 round-off

    # ------------------------------------------------------------------ HIL frame codec
    def test_c_frame_parser_agrees_with_python_encoder(self):
        frames = [encode(7, "IMU", (1.25, 0.01, -0.02, 0.3, 0.1, -0.2, 9.81)),
                  encode(65535, "WHL", (1.25, 10.5, -3.25)), encode(0, "FIX", (1.0, 2.5, -0.75))]
        corrupt = bytearray(frames[0])
        corrupt[10] ^= 0x01
        body = b"KF,1,IMU,1,2,3"
        wrong_count = b"$" + body + b"*%02X\r\n" % self._xor(body)
        body = b"KF,70000,FIX,1,2,3"
        bad_seq = b"$" + body + b"*%02X\r\n" % self._xor(body)
        lowercase = next(f for f in (encode(s, "FIX", (1.0, 2.0, 3.0)) for s in range(64))
                         if any(c in b"ABCDEF" for c in f[-4:-2]))
        lowercase = lowercase[:-4] + lowercase[-4:-2].lower() + b"\r\n"
        lines = [f.decode() for f in frames] + [bytes(corrupt).decode(), wrong_count.decode(), bad_seq.decode(),
                                                "KF,1,FIX,1,2,3\r\n".replace("KF", "$KF", 1), lowercase.decode()]
        out = self.run_host([line.rstrip("\r\n") for line in lines])
        for frame, line in zip(frames, out[:3]):
            seq, _, values = decode(frame)
            fields = line.split()
            self.assertEqual(fields[:3], ["frame", "OK", str(seq)])
            for got, want in zip(map(float, fields[4:]), values):
                self.assertAlmostEqual(got, want, delta=1e-6 * max(1.0, abs(want)))
        self.assertEqual(out[3:], ["frame ERR 3", "frame ERR 5", "frame ERR 6", "frame ERR 2", "frame ERR 2"])

    def test_c_est_encoder_round_trips_through_python_decoder(self):
        values = [12.5, 0.25, -1.5, 3.0, 0.5, -0.125, 0.0101, 0.004, 0.0009]
        out = self.run_host(["est 42 " + " ".join(map(r, values))])
        seq, kind, decoded = decode(out[0].encode() + b"\n")
        self.assertEqual((seq, kind), (42, "EST"))
        for got, want in zip(decoded, values):
            self.assertAlmostEqual(got, want, delta=1e-6 * max(1.0, abs(want)))

    @staticmethod
    def _xor(body: bytes) -> int:
        value = 0
        for byte in body:
            value ^= byte
        return value

    # ------------------------------------------------------------------ fixed-period Linux loop
    def test_linux_loop_runs_and_reports_its_scheduling_honestly(self):
        proc = subprocess.run([str(self.rt), "--period-us", "1000", "--iterations", "300"],
                              capture_output=True, text=True, check=True, timeout=60)
        summary = json.loads(proc.stdout)
        self.assertEqual(summary["iterations"], 300)
        self.assertIn(summary["policy"], ("SCHED_FIFO", "SCHED_OTHER"))
        if summary["policy"] == "SCHED_OTHER":
            self.assertNotEqual(summary["policy_error"], "")
        self.assertGreaterEqual(summary["latency_us"]["p50"], 0.0)
        self.assertLessEqual(summary["latency_us"]["p50"], summary["latency_us"]["max"])
        self.assertAlmostEqual(summary["final_bias"], 0.01, delta=0.003)   # the estimator converged
        # No jitter threshold here: shared CI runners are not real-time. Measure on the target.


if __name__ == "__main__":
    unittest.main()
