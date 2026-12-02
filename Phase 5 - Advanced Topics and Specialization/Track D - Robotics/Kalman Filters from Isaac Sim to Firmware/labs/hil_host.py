"""Host side of the hardware-in-the-loop run: stream a log to the firmware, collect its estimates.

    python3 hil_host.py --port /dev/ttyUSB0 --baud 921600 --log run1.csv --manifest run1.json --pace 1.0

The firmware (labs/firmware/esp32_kf in HIL mode) answers every IMU frame with an
EST frame. This script replays the log (optionally paced in real time), checks
sequence numbers, measures the round-trip time from sending an IMU frame to
receiving its EST frame, and compares the firmware's estimate with the Python
reference filter fed the same frames. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from ekf_planar import PlanarEKF, PlanarParams, wheel_odometry
from hil_protocol import ProtocolError, SequenceMonitor, SerialPort, decode, log_to_frames


def reference_estimates(frames: list[bytes], radius: float, track: float) -> dict[float, list[float]]:
    """Run the Python planar EKF on exactly the frames the firmware receives (applied on arrival)."""
    ekf, last_t, out = PlanarEKF(PlanarParams()), None, {}
    for frame in frames:
        _, kind, v = decode(frame)
        if kind == "IMU":
            if last_t is not None and v[0] > last_t:
                ekf.predict(v[0] - last_t)
            last_t = v[0]
            ekf.update_gyro(v[3])
            out[v[0]] = list(ekf.x)
        elif kind == "WHL":
            ekf.update_wheels(*wheel_odometry(v[1], v[2], radius, track))
        elif kind == "FIX":
            ekf.update_fix(v[1], v[2])
    return out


def run(port, frames: list[bytes], pace: float = 0.0, timeout: float = 1.0) -> dict:
    """Send frames, collect EST replies. ``pace`` > 0 sleeps to keep the log's time scale."""
    monitor, estimates, rtts, errors = SequenceMonitor(), {}, [], 0
    start, t0, pending = time.monotonic(), None, {}
    for frame in frames:
        _, kind, v = decode(frame)
        if pace > 0 and kind == "IMU":
            t0 = v[0] if t0 is None else t0
            delay = (v[0] - t0) / pace - (time.monotonic() - start)
            if delay > 0:
                time.sleep(delay)
        if kind == "IMU":
            pending[round(v[0], 6)] = time.monotonic()
        port.write(frame)
        if kind != "IMU":
            continue
        line = port.readline(timeout=timeout)
        if line is None:
            errors += 1
            continue
        try:
            seq, reply_kind, values = decode(line)
        except ProtocolError:
            errors += 1
            continue
        monitor.observe(seq)
        if reply_kind == "EST":
            key = round(values[0], 6)
            estimates[key] = list(values[1:7])
            if key in pending:
                rtts.append(time.monotonic() - pending.pop(key))
    rtts.sort()
    return {"estimates": estimates, "errors": errors, "sequence": dict(monitor.counts),
            "rtt_ms": {"p50": 1e3 * rtts[len(rtts) // 2], "p99": 1e3 * rtts[int(0.99 * (len(rtts) - 1))],
                       "max": 1e3 * rtts[-1]} if rtts else None}


def compare(firmware: dict[float, list[float]], reference: dict[float, list[float]]) -> dict:
    keys = [k for k in firmware if round(k, 6) in {round(r, 6) for r in reference}]
    ref = {round(k, 6): v for k, v in reference.items()}
    worst = [0.0] * 6
    for k in keys:
        for i in range(6):
            d = firmware[k][i] - ref[round(k, 6)][i]
            if i == 2:
                d = math.remainder(d, 2 * math.pi)
            worst[i] = max(worst[i], abs(d))
    return {"compared": len(keys), "worst_abs_difference": worst}


def main(argv=None):
    from sim_log import read_log
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--port", required=True)
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--log", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--pace", type=float, default=1.0, help="1.0 = real time, 0 = as fast as possible")
    args = p.parse_args(argv)
    log = read_log(Path(args.log), Path(args.manifest))
    robot = log.manifest["robot"]
    frames = log_to_frames(log.rows)
    port = SerialPort(args.port, args.baud)
    try:
        result = run(port, frames, pace=args.pace)
    finally:
        port.close()
    result["comparison"] = compare(result.pop("estimates"), reference_estimates(frames, robot["wheel_radius"], robot["track_width"]))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
