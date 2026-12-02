"""Tests for the hardware-in-the-loop line protocol (standard library only; a pty replaces the cable)."""
import math
import os
import select
import sys
import threading
import unittest

from ekf_planar import PlanarEKF, PlanarParams, wheel_odometry
from hil_host import compare, reference_estimates, run
from hil_protocol import ProtocolError, SequenceMonitor, SerialPort, decode, encode, log_to_frames
from sim_log import synthetic_drive


class Framing(unittest.TestCase):
    def test_round_trip_and_known_checksum(self):
        line = encode(5, "WHL", (1.5, 2.0, -3.25))
        self.assertEqual(line, b"$KF,5,WHL,1.5,2,-3.25*68\r\n")   # XOR checksum computed by hand
        self.assertEqual(decode(line), (5, "WHL", (1.5, 2.0, -3.25)))

    def test_every_single_byte_corruption_is_rejected(self):
        line = encode(9, "FIX", (12.25, 0.5, -0.75))
        for index in range(len(line) - 2):            # every byte except CR LF
            for flip in (0x01, 0x20):
                corrupted = bytearray(line)
                corrupted[index] ^= flip
                with self.subTest(index=index, flip=flip), self.assertRaises(ProtocolError):
                    decode(bytes(corrupted))

    def test_malformed_lines(self):
        good = encode(1, "IMU", (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 9.8))
        for bad in (good[:20], good.replace(b"$", b"#"), b"$KF,1,IMU*00\r\n", b"x" * 200,
                    b"$KF,1,XYZ,1*" + b"%02X" % 0 + b"\r\n"):
            with self.subTest(bad=bad[:30]), self.assertRaises(ProtocolError):
                decode(bad)
        with self.assertRaises(ProtocolError):
            encode(1, "IMU", (0.0,) * 6)
        with self.assertRaises(ProtocolError):
            encode(1, "WHL", (0.0, math.nan, 1.0))

    def test_sequence_monitor_counts_gaps_duplicates_reordering_and_wraps(self):
        monitor = SequenceMonitor()
        kinds = [monitor.observe(s) for s in (65534, 65535, 0, 0, 3, 2, 4)]
        self.assertEqual(kinds, ["next", "next", "next", "duplicate", "gap", "old", "next"])
        self.assertEqual(monitor.counts["missed"], 2)
        self.assertEqual(monitor.last, 4)

    def test_log_replay_frame_counts(self):
        log = synthetic_drive(seed=7)
        frames = log_to_frames(log.rows, wheel_every=4)
        fixes = sum(1 for r in log.rows if r["fix_valid"])
        self.assertEqual(len(frames), len(log.rows) + (len(log.rows) + 3) // 4 + fixes)
        seqs = [decode(f)[0] for f in frames]
        self.assertEqual(seqs, [i & 0xFFFF for i in range(len(frames))])


@unittest.skipUnless(sys.platform.startswith("linux"), "pseudo-terminals as used here need Linux")
class PseudoTerminal(unittest.TestCase):
    def test_frames_survive_a_tty_and_garbage_resynchronizes(self):
        master, slave = os.openpty()
        port = SerialPort(os.ttyname(slave))
        try:
            frames = [encode(i, "IMU", (i * 0.005, 0.0, 0.0, 0.01 * i, 0.0, 0.0, 9.81)) for i in range(50)]
            os.write(master, b"\x00\xffgarbage-without-newline" * 10 + b"\n")
            for frame in frames:
                os.write(master, frame)
            received, errors = [], 0
            while len(received) < len(frames):
                line = port.readline(timeout=2.0)
                self.assertIsNotNone(line, "timed out waiting for a frame")
                try:
                    received.append(decode(line))
                except ProtocolError:
                    errors += 1
            self.assertEqual([seq for seq, _, _ in received], list(range(50)))
            self.assertEqual(errors, 1)                    # the garbage line, counted, not fused
            port.write(encode(0, "ACK", (49,)))
            self.assertEqual(decode(os.read(master, 256)), (0, "ACK", (49.0,)))
        finally:
            port.close()
            os.close(slave)
            os.close(master)


class FakeFirmware(threading.Thread):
    """Stands in for the ESP32 in HIL mode: same frame handling, Python filter instead of C."""

    def __init__(self, fd, radius, track):
        super().__init__(daemon=True)
        self.fd, self.radius, self.track, self.stop = fd, radius, track, threading.Event()

    def run(self):
        ekf, last_t, seq, buffer = PlanarEKF(PlanarParams()), None, 0, b""
        while not self.stop.is_set():
            readable, _, _ = select.select([self.fd], [], [], 0.05)
            if not readable:
                continue
            buffer += os.read(self.fd, 4096)
            while b"\n" in buffer:
                line, _, buffer = buffer.partition(b"\n")
                _, kind, v = decode(line + b"\n")
                if kind == "IMU":
                    if last_t is not None and v[0] > last_t:
                        ekf.predict(v[0] - last_t)
                    last_t = v[0]
                    ekf.update_gyro(v[3])
                    est = (v[0], *ekf.x, ekf.P[0][0] + ekf.P[1][1], ekf.P[2][2])
                    os.write(self.fd, encode(seq, "EST", est))
                    seq += 1
                elif kind == "WHL":
                    ekf.update_wheels(*wheel_odometry(v[1], v[2], self.radius, self.track))
                elif kind == "FIX":
                    ekf.update_fix(v[1], v[2])


@unittest.skipUnless(sys.platform.startswith("linux"), "pseudo-terminals as used here need Linux")
class HostRunner(unittest.TestCase):
    def test_host_streams_a_log_and_matches_the_reference(self):
        log = synthetic_drive(seed=7)
        rows, robot = log.rows[:600], log.manifest["robot"]
        frames = log_to_frames(rows)
        master, slave = os.openpty()
        device = FakeFirmware(master, robot["wheel_radius"], robot["track_width"])
        device.start()
        port = SerialPort(os.ttyname(slave), 921600)
        try:
            result = run(port, frames, pace=0.0, timeout=2.0)
        finally:
            device.stop.set()
            device.join(timeout=2)
            port.close()
            os.close(slave)
            os.close(master)
        self.assertEqual(result["errors"], 0)
        self.assertEqual(result["sequence"]["gap"] + result["sequence"]["duplicate"] + result["sequence"]["old"], 0)
        comparison = compare(result["estimates"], reference_estimates(frames, robot["wheel_radius"], robot["track_width"]))
        self.assertEqual(comparison["compared"], 600)
        # EST frames carry 9 significant digits, so agreement is to the printed precision.
        self.assertLess(max(comparison["worst_abs_difference"]), 1e-6)
        self.assertIsNotNone(result["rtt_ms"])


if __name__ == "__main__":
    unittest.main()
