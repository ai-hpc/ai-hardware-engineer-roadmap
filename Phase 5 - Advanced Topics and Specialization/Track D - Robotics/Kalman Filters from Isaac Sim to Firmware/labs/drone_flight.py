"""Fly the drone mission in closed loop on the CPU: simulator → sensors → 15-state ESKF → controller → motors.

    python3 drone_flight.py                          # fly on the filter's estimate, seed 1
    python3 drone_flight.py --fly-on truth           # the filter only watches
    python3 drone_flight.py --outage 20 35           # no GNSS from 20 s to 35 s
    python3 drone_flight.py --mag-offset 0.3 0 0 --mag-offset-from 15   # compass interference from 15 s

Before take-off the drone stands still for `align` seconds: roll and pitch come from the averaged accelerometer
(gravity), yaw from the compass, position from the first GNSS fix. Then it flies quad_control.SQUARE (a 20 m square at
5 m) and lands. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consistency import nees  # noqa: E402
from ins_eskf import InsEskf, InsParams, default_p0, tilt_compensated_heading, yaw_of_rotmat  # noqa: E402
from quad_control import MISSIONS, SQUARE, Controller, Mission  # noqa: E402
from quad_sim import Airframe, QuadSim, SensorSpec, earth_field  # noqa: E402
from quat import local_error, q_from_rotvec, q_mul, q_to_rotmat  # noqa: E402

CHI2_2DOF_95 = 5.991464547107979


def ring95(eskf: InsEskf) -> float:
    """Longest radius (m) of the 95% horizontal position ellipse."""
    pxx, pxy, pyy = eskf.P[0][0], eskf.P[0][1], eskf.P[1][1]
    return math.sqrt(CHI2_2DOF_95 * (0.5 * (pxx + pyy) + math.hypot(0.5 * (pxx - pyy), pxy)))


def ellipse_points(eskf: InsEskf, lift: float = 0.0, n: int = 32) -> list[tuple[float, float, float]]:
    """Closed polyline of the 95% horizontal position ellipse around the estimate, at its height (+ lift)."""
    pxx, pxy, pyy = eskf.P[0][0], eskf.P[0][1], eskf.P[1][1]
    mean, half = 0.5 * (pxx + pyy), math.hypot(0.5 * (pxx - pyy), pxy)
    major, minor = math.sqrt(CHI2_2DOF_95 * (mean + half)), math.sqrt(CHI2_2DOF_95 * max(mean - half, 0.0))
    angle = 0.5 * math.atan2(2.0 * pxy, pxx - pyy)
    c, s = math.cos(angle), math.sin(angle)
    x0, y0, z0 = eskf.p[0], eskf.p[1], eskf.p[2] + lift
    pts = []
    for i in range(n + 1):
        u = 2.0 * math.pi * i / n
        a, b = major * math.cos(u), minor * math.sin(u)
        pts.append((x0 + a * c - b * s, y0 + a * s + b * c, z0))
    return pts


def report(s: dict) -> list[str]:
    """The lines drone_flight.py and drone_record.py print about a flight."""
    lines = [f"flew on the {s['fly_on']} for {s['flight_time_s']:.1f} s, seed {s['seed']}, "
             f"{'landed' if s['landed'] else 'still flying at the time limit'}",
             f"estimate minus truth: RMS {100 * s['rms_horizontal_m']:.1f} cm horizontal, "
             f"{100 * s['rms_vertical_m']:.1f} cm vertical; at the end "
             f"({', '.join(f'{100 * e:+.1f}' for e in s['final_position_error_m'])}) cm",
             "landing point: true (" + ", ".join(f"{x:.2f}" for x in s["truth_landing_point"]) + ") m, believed ("
             + ", ".join(f"{x:.2f}" for x in s["estimated_landing_point"]) + ") m",
             f"gyro bias learned ({', '.join(f'{1000 * b:+.2f}' for b in s['gyro_bias_est'])}) mrad/s, true "
             f"({', '.join(f'{1000 * b:+.2f}' for b in s['gyro_bias_true'])})",
             f"refused by the gates: {s['gated']}; events: {[e for _, e in s['events']]}"]
    return lines


def align(sim: QuadSim, seconds: float):
    """Static alignment on the ground: (q0, p0) from averaged accelerometer, compass and the first GNSS fix."""
    acc, mags, fix = [0.0, 0.0, 0.0], [], None
    n = max(1, round(seconds / sim.dt))
    for _ in range(n):
        out = sim.step(0.0, (0.0, 0.0, 0.0))
        acc = [acc[i] + out["imu"][0][i] / n for i in range(3)]
        if out["mag"]:
            mags.append(out["mag"])
        if out["gnss"] and fix is None:
            fix = out["gnss"][0]
    roll, pitch = math.atan2(acc[1], acc[2]), math.atan2(-acc[0], math.hypot(acc[1], acc[2]))
    q_tilt = q_mul(q_from_rotvec([0.0, pitch, 0.0]), q_from_rotvec([roll, 0.0, 0.0]))
    m = [sum(x[i] for x in mags) / len(mags) for i in range(3)]
    yaw = tilt_compensated_heading(m, q_tilt, sim.spec.field_azimuth)
    return q_mul(q_from_rotvec([0.0, 0.0, yaw]), q_tilt), list(fix if fix else (0.0, 0.0, 0.0))


def fly(seed: int = 1, fly_on: str = "estimate", sensors: SensorSpec | None = None, params: InsParams | None = None,
        waypoints=SQUARE, max_time: float = 90.0, align_s: float = 1.0, every: int = 4, compass: bool = True,
        plant=None, on_step=None) -> dict:
    """One closed-loop flight; tracks sampled every `every` steps.

    plant: what flies. Default: a QuadSim with `sensors` and `seed`. Anything with QuadSim's interface works (dt, spec,
    af, truth with t/p/v/q/w, ba, bg, step(thrust, torque) -> readings, on_ground()), with its clock starting at
    -align_s: drone_record.py passes Isaac Sim's drone. on_step(t, plant, eskf, phase, reading, p_ref) is called after
    every step; returning False ends the flight."""
    sim = plant or QuadSim(Airframe(), sensors or SensorSpec(), seed=seed, t0=-align_s)
    q0, p0 = align(sim, align_s)
    params = params or InsParams()
    if tuple(params.mag_field) != tuple(earth_field(sim.spec)):          # the filter knows the local field (a model)
        params = replace(params, mag_field=earth_field(sim.spec))
    eskf = InsEskf(params, p=p0, q=q0, p0=default_p0())
    af = sim.af
    ctrl, mission = Controller(af.mass, af.inertia), Mission(waypoints)
    out = {k: [] for k in ("t", "truth", "est", "sigma", "ring", "nees_pv", "phase", "gnss", "att_err_deg", "tilt_deg",
                           "rate", "thrust")}
    gated, armed = {"gnss_pos": 0, "gnss_vel": 0, "baro": 0, "mag": 0}, True
    thrust, torque, last_w = 0.0, (0.0, 0.0, 0.0), [0.0, 0.0, 0.0]
    k, sq_h, sq_v, n = 0, 0.0, 0.0, 0
    while sim.truth.t < max_time:
        reading = sim.step(thrust if armed else 0.0, torque if armed else (0.0, 0.0, 0.0))
        f, w = reading["imu"]
        eskf.predict(f, w, sim.dt)
        last_w = [w[i] - eskf.bg[i] for i in range(3)]
        if reading["gnss"]:
            pos, vel = reading["gnss"]
            gated["gnss_pos"] += not eskf.update_gnss_position(pos).accepted
            gated["gnss_vel"] += not eskf.update_gnss_velocity(vel).accepted
        if reading["baro"] is not None:
            gated["baro"] += not eskf.update_baro(reading["baro"]).accepted
        if reading["mag"] is not None and compass:
            gated["mag"] += not eskf.update_magnetometer(reading["mag"]).accepted
        tr = sim.truth
        t = tr.t
        if fly_on == "truth":
            state = (tr.p, tr.v, tr.q, tr.w)
        else:
            state = (eskf.p, eskf.v, eskf.q, last_w)
        r95 = ring95(eskf)
        p_ref, v_ref, yaw_ref, phase = mission.reference(t, sim.dt, state[0], r95 if fly_on == "estimate" else None)
        if phase == "landed" and sim.on_ground():
            armed = False
        thrust, torque = ctrl.command(*state, p_ref, v_ref, yaw_ref)
        err = [eskf.p[i] - tr.p[i] for i in range(3)]
        sq_h += err[0] ** 2 + err[1] ** 2
        sq_v += err[2] ** 2
        n += 1
        if on_step is not None and on_step(t, sim, eskf, phase, reading, p_ref) is False:
            break
        if k % every == 0:
            e6 = err + [eskf.v[i] - tr.v[i] for i in range(3)]
            out["t"].append(round(t, 4))
            out["truth"].append((tr.p[0], tr.p[1], tr.p[2], yaw_of_rotmat(q_to_rotmat(tr.q))))
            out["est"].append((eskf.p[0], eskf.p[1], eskf.p[2], yaw_of_rotmat(q_to_rotmat(eskf.q))))
            out["sigma"].append(eskf.position_sigma())
            out["ring"].append(r95)
            out["nees_pv"].append(nees(e6, [row[:6] for row in eskf.P[:6]]))
            out["phase"].append(phase)
            out["att_err_deg"].append(tuple(math.degrees(a) for a in local_error(eskf.q, tr.q)))
            out["tilt_deg"].append(math.degrees(math.acos(max(-1.0, min(1.0, q_to_rotmat(tr.q)[2][2])))))
            out["rate"].append(math.sqrt(sum(x * x for x in tr.w)))
            out["thrust"].append(thrust)
            if reading["gnss"]:
                out["gnss"].append((round(t, 4), *reading["gnss"][0]))
        k += 1
        if not armed:
            break
    att = local_error(eskf.q, sim.truth.q)
    out["summary"] = {
        "seed": seed, "fly_on": fly_on, "flight_time_s": round(sim.truth.t, 3), "landed": not armed,
        "rms_horizontal_m": math.sqrt(sq_h / n), "rms_vertical_m": math.sqrt(sq_v / n),
        "final_position_error_m": [eskf.p[i] - sim.truth.p[i] for i in range(3)],
        "final_attitude_error_deg": [math.degrees(a) for a in att],
        "accel_bias_est": eskf.ba, "accel_bias_true": sim.ba, "gyro_bias_est": eskf.bg, "gyro_bias_true": sim.bg,
        "gated": gated, "events": mission.events,
        "truth_landing_point": sim.truth.p[:2], "estimated_landing_point": eskf.p[:2],
    }
    return out


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--mission", choices=sorted(MISSIONS), default="square",
                        help="square: 20 m at 5 m height (about 55 s); short: 6 m and a half turn (about 20 s)")
    parser.add_argument("--fly-on", choices=("estimate", "truth"), default="estimate")
    parser.add_argument("--outage", type=float, nargs=2, metavar=("T0", "T1"), help="no GNSS between these times (s)")
    parser.add_argument("--mag-offset", type=float, nargs=3, help="hard-iron offset (unit field, body frame)")
    parser.add_argument("--mag-offset-from", type=float, default=0.0)
    parser.add_argument("--no-compass", action="store_true", help="never fuse the compass")
    parser.add_argument("--json", help="also write the summary here")
    args = parser.parse_args(argv)
    spec = SensorSpec()
    if args.outage:
        spec = replace(spec, gnss_outages=(tuple(args.outage),))
    if args.mag_offset:
        spec = replace(spec, mag_offset=tuple(args.mag_offset), mag_offset_from=args.mag_offset_from)
    result = fly(seed=args.seed, fly_on=args.fly_on, sensors=spec, compass=not args.no_compass,
                 waypoints=MISSIONS[args.mission])
    s = result["summary"]
    for line in report(s):
        print(line)
    if args.json:
        Path(args.json).write_text(json.dumps(s, indent=1) + "\n")
    return result


if __name__ == "__main__":
    main()
