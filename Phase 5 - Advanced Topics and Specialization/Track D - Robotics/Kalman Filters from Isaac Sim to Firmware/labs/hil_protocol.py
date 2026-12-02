"""Hardware-in-the-loop line protocol between a host (Isaac Sim log replay) and firmware.

Frames are NMEA-style ASCII lines:  $KF,<seq>,<kind>,<v1>,...,<vn>*HH\\r\\n
HH is the XOR of every byte between '$' and '*', as two uppercase hex digits.
The 16-bit sequence number lets the receiver count gaps, duplicates and
reordering instead of silently fusing a stale or repeated sample.

Kinds sent host → firmware:  IMU (t, gx, gy, gz, ax, ay, az), WHL (t, wl, wr), FIX (t_taken, x, y)
Kinds sent firmware → host:  EST (t, px, py, th, v, w, bg, p_pp, p_thth), ACK (seq), ERR (code)

``SerialPort`` uses only termios/os, so it also works on a pseudo-terminal for
tests without hardware. Standard library only.
"""
from __future__ import annotations

import math
import os
import select
import termios
import tty

MAX_LINE = 160
FIELD_COUNTS = {"IMU": 7, "WHL": 3, "FIX": 3, "EST": 9, "ACK": 1, "ERR": 1}


class ProtocolError(ValueError):
    pass


def checksum(body: bytes) -> int:
    value = 0
    for byte in body:
        value ^= byte
    return value


def encode(seq: int, kind: str, values) -> bytes:
    if kind not in FIELD_COUNTS or len(values) != FIELD_COUNTS[kind]:
        raise ProtocolError(f"bad kind/field count: {kind} {len(values)}")
    if not all(math.isfinite(float(v)) for v in values):
        raise ProtocolError("non-finite value")
    fields = ",".join(f"{float(v):.9g}" for v in values)
    body = f"KF,{seq & 0xFFFF},{kind},{fields}".encode("ascii")
    line = b"$" + body + b"*" + f"{checksum(body):02X}".encode("ascii") + b"\r\n"
    if len(line) > MAX_LINE:
        raise ProtocolError("line too long")
    return line


def decode(line: bytes) -> tuple[int, str, tuple[float, ...]]:
    if len(line) > MAX_LINE:
        raise ProtocolError("line too long")
    text = line.rstrip(b"\r\n")
    if not text.startswith(b"$") or text.count(b"*") != 1:
        raise ProtocolError("framing")
    body, _, tail = text[1:].partition(b"*")
    if len(tail) != 2 or any(c not in b"0123456789ABCDEF" for c in tail):
        raise ProtocolError("checksum field")             # uppercase hex only, as in NMEA
    try:
        expected = int(tail, 16)
        parts = body.decode("ascii").split(",")
    except (ValueError, UnicodeDecodeError) as exc:
        raise ProtocolError("encoding") from exc
    if checksum(body) != expected:
        raise ProtocolError("checksum mismatch")
    if len(parts) < 3 or parts[0] != "KF":
        raise ProtocolError("header")
    kind = parts[2]
    if kind not in FIELD_COUNTS or len(parts) - 3 != FIELD_COUNTS[kind]:
        raise ProtocolError(f"field count for {kind}")
    try:
        seq = int(parts[1])
        values = tuple(float(p) for p in parts[3:])
    except ValueError as exc:
        raise ProtocolError("number") from exc
    if not 0 <= seq <= 0xFFFF or not all(math.isfinite(v) for v in values):
        raise ProtocolError("range")
    return seq, kind, values


class SequenceMonitor:
    """Classify 16-bit sequence numbers: next, gap, duplicate, or old (late/reordered)."""

    def __init__(self):
        self.last: int | None = None
        self.counts = {"next": 0, "gap": 0, "missed": 0, "duplicate": 0, "old": 0}

    def observe(self, seq: int) -> str:
        if self.last is None:
            self.last = seq
            self.counts["next"] += 1
            return "next"
        delta = (seq - self.last) & 0xFFFF
        if delta == 0:
            kind = "duplicate"
        elif delta == 1:
            kind = "next"
        elif delta < 0x8000:
            kind = "gap"
            self.counts["missed"] += delta - 1
        else:
            kind = "old"
        self.counts[kind] += 1
        if kind in ("next", "gap"):
            self.last = seq
        return kind


def log_to_frames(rows: list[dict], wheel_every: int = 4) -> list[bytes]:
    """Replay a sensor log as the frames a host would stream to the firmware."""
    frames, seq = [], 0
    for i, r in enumerate(rows):
        frames.append(encode(seq, "IMU", (r["t"], r["gyro_x"], r["gyro_y"], r["gyro_z"], r["acc_x"], r["acc_y"], r["acc_z"])))
        seq += 1
        if i % wheel_every == 0:
            frames.append(encode(seq, "WHL", (r["t"], r["wheel_l"], r["wheel_r"])))
            seq += 1
        if r["fix_valid"]:
            frames.append(encode(seq, "FIX", (r["fix_t"], r["fix_x"], r["fix_y"])))
            seq += 1
    return frames


class SerialPort:
    """Minimal raw serial port on a tty or pty (Linux/macOS; standard library only)."""

    BAUD = {rate: getattr(termios, f"B{rate}") for rate in (9600, 115200, 230400, 460800, 921600)
            if hasattr(termios, f"B{rate}")}

    def __init__(self, path: str, baud: int = 115200):
        self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        tty.setraw(self.fd)
        attrs = termios.tcgetattr(self.fd)
        speed = self.BAUD[baud]
        attrs[4] = attrs[5] = speed
        termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
        self._buffer = b""

    def write(self, data: bytes) -> None:
        view = memoryview(data)
        while view:
            _, writable, _ = select.select([], [self.fd], [], 1.0)
            if not writable:
                raise TimeoutError("serial write timed out")
            view = view[os.write(self.fd, view):]

    def readline(self, timeout: float = 1.0) -> bytes | None:
        while b"\n" not in self._buffer:
            if len(self._buffer) > MAX_LINE:
                self._buffer = b""                  # resynchronize after garbage
            readable, _, _ = select.select([self.fd], [], [], timeout)
            if not readable:
                return None
            chunk = os.read(self.fd, 256)
            if not chunk:
                return None
            self._buffer += chunk
        line, _, self._buffer = self._buffer.partition(b"\n")
        return line + b"\n"

    def close(self) -> None:
        os.close(self.fd)
