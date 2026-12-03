"""Tests for the drone lessons: the 15-state INS ESKF, the quadrotor simulator and the closed loop (standard library)."""
import contextlib
import io
import math
import random
import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drone_flight  # noqa: E402
from ins_eskf import (N, InsEskf, heading_jacobian, magnetometer_model, tilt_compensated_heading,  # noqa: E402
                      transition_rows, yaw_of_rotmat)
from quad_control import SHORT  # noqa: E402
from quad_sim import QuadSim, SensorSpec, earth_field  # noqa: E402
from quat import local_error, q_from_rotvec, q_mul, q_to_rotmat, skew  # noqa: E402

QUIET = SensorSpec(accel_density=0.0, gyro_density=0.0, accel_bias=(0.0, 0.0, 0.0), gyro_bias=(0.0, 0.0, 0.0),
                   accel_bias_walk=0.0, gyro_bias_walk=0.0, gnss_sigma_h=0.0, gnss_sigma_v=0.0, gnss_sigma_vel=0.0,
                   baro_sigma=0.0, mag_sigma=0.0)


def tilted(yaw=2.9, roll=0.4, pitch=-0.3):
    return q_mul(q_from_rotvec([0.0, 0.0, yaw]), q_mul(q_from_rotvec([0.0, pitch, 0.0]), q_from_rotvec([roll, 0.0, 0.0])))


class InsEskfTests(unittest.TestCase):
    def test_transition_matches_finite_differences(self):
        """Propagate a state and the same state plus a small error; the error after one step is F times the error."""
        rng = random.Random(4)
        nominal = InsEskf(p=[1.0, 2.0, 3.0], v=[0.5, -0.2, 0.1], q=tilted())
        nominal.ba, nominal.bg = [0.05, -0.02, 0.03], [0.004, -0.003, 0.002]
        dx = [rng.uniform(-1e-4, 1e-4) for _ in range(N)]
        moved = InsEskf(p=[nominal.p[i] + dx[i] for i in range(3)], v=[nominal.v[i] + dx[3 + i] for i in range(3)],
                        q=q_mul(nominal.q, q_from_rotvec(dx[6:9])))
        moved.ba = [nominal.ba[i] + dx[9 + i] for i in range(3)]
        moved.bg = [nominal.bg[i] + dx[12 + i] for i in range(3)]
        f, w, dt = [0.8, -0.5, 10.2], [0.6, -0.4, 1.1], 0.005
        r0 = q_to_rotmat(nominal.q)
        f_hat = [f[i] - nominal.ba[i] for i in range(3)]
        th = [(w[i] - nominal.bg[i]) * dt for i in range(3)]
        rows = transition_rows(r0, f_hat, th, dt)
        nominal.predict(f, w, dt)
        moved.predict(f, w, dt)
        after = ([moved.p[i] - nominal.p[i] for i in range(3)] + [moved.v[i] - nominal.v[i] for i in range(3)]
                 + list(local_error(nominal.q, moved.q)) + [moved.ba[i] - nominal.ba[i] for i in range(3)]
                 + [moved.bg[i] - nominal.bg[i] for i in range(3)])
        predicted = [sum(val * dx[k] for k, val in row) for row in rows]
        for i in range(N):
            self.assertAlmostEqual(after[i], predicted[i], delta=2e-7, msg=f"error state {i}")

    def test_measurement_jacobians_match_finite_differences(self):
        q, field, eps = tilted(), earth_field(SensorSpec()), 1e-6
        h, hx = magnetometer_model(q, field)
        jac = heading_jacobian(q)
        for j in range(3):
            step = [0.0, 0.0, 0.0]
            step[j] = eps
            qj = q_mul(q, q_from_rotvec(step))
            h_j = magnetometer_model(qj, field)[0]
            for i in range(3):
                self.assertAlmostEqual((h_j[i] - h[i]) / eps, hx[i][j], places=5)
            d_yaw = math.remainder(yaw_of_rotmat(q_to_rotmat(qj)) - yaw_of_rotmat(q_to_rotmat(q)), 2 * math.pi) / eps
            self.assertAlmostEqual(d_yaw, jac[j], places=5)

    def test_tilt_compensated_heading_and_magnetometer_update(self):
        q, field = tilted(yaw=-2.6), earth_field(SensorSpec())
        body = magnetometer_model(q, field)[0]
        self.assertAlmostEqual(tilt_compensated_heading(body, q), -2.6, places=9)
        ekf = InsEskf(q=q_mul(q, q_from_rotvec([0.0, 0.0, 0.05])))           # 0.05 rad of heading error
        ekf.params = replace(ekf.params, mag_field=field)
        before = abs(local_error(ekf.q, q)[2])
        for _ in range(20):
            self.assertTrue(ekf.update_magnetometer(body).accepted)
        self.assertLess(abs(local_error(ekf.q, q)[2]), 0.2 * before)
        self.assertEqual(ekf.update_gnss_position([math.nan, 0.0, 0.0]).reason, "non_finite")

    def test_a_spin_integrates_exactly_through_180_degrees(self):
        ekf = InsEskf()
        for _ in range(600):                                                  # 2 rad/s for 3 s: 6 rad
            ekf.predict([0.0, 0.0, 9.81], [0.0, 0.0, 2.0], 0.005)
        self.assertAlmostEqual(yaw_of_rotmat(q_to_rotmat(ekf.q)), math.remainder(6.0, 2 * math.pi), places=9)
        self.assertLess(max(abs(x) for x in ekf.p), 1e-9)                    # hovering: f = g, no motion

    def test_reset_rotates_the_attitude_covariance(self):
        """After injecting δθ, P ← G P Gᵀ with G = I except I - [δθ/2]× on the attitude block."""
        rng = random.Random(7)
        a = [[rng.gauss(0.0, 1.0) for _ in range(N)] for _ in range(N)]
        p = [[sum(a[i][k] * a[j][k] for k in range(N)) / N for j in range(N)] for i in range(N)]
        dx = [0.0] * N
        dx[6:9] = [0.2, -0.1, 0.3]
        ekf = InsEskf()
        ekf._inject(dx, [row[:] for row in p])
        half = skew([0.1, -0.05, 0.15])
        g = [[(1.0 if i == j else 0.0) - (half[i - 6][j - 6] if 6 <= i < 9 and 6 <= j < 9 else 0.0)
              for j in range(N)] for i in range(N)]
        gp = [[sum(g[i][k] * p[k][j] for k in range(N)) for j in range(N)] for i in range(N)]
        expected = [[sum(gp[i][k] * g[j][k] for k in range(N)) for j in range(N)] for i in range(N)]
        for i in range(N):
            for j in range(N):
                self.assertAlmostEqual(ekf.P[i][j], expected[i][j], places=12)

    def test_gnss_glitch_is_gated(self):
        ekf = InsEskf(p0=[[0.01 if i == j else 0.0 for j in range(N)] for i in range(N)])
        self.assertTrue(ekf.update_gnss_position([0.1, -0.1, 0.2]).accepted)
        jump = ekf.update_gnss_position([15.0, 0.0, 0.0])
        self.assertFalse(jump.accepted)
        self.assertEqual(jump.reason, "gated")


class QuadSimTests(unittest.TestCase):
    def test_accelerometer_reads_specific_force(self):
        sim = QuadSim(sensors=QUIET)
        f, w = sim.step(0.0, (0.0, 0.0, 0.0))["imu"]                         # on the ground
        self.assertEqual([round(x, 9) for x in f], [0.0, 0.0, 9.81])
        self.assertEqual(w, [0.0, 0.0, 0.0])
        sky = QuadSim(sensors=QUIET, p0=(0.0, 0.0, 20.0))
        f = sky.step(0.0, (0.0, 0.0, 0.0))["imu"][0]                          # free fall: the accelerometer reads ~0
        self.assertLess(max(abs(x) for x in f), 0.01)
        hover = QuadSim(sensors=QUIET, p0=(0.0, 0.0, 5.0))
        hover.truth.thrust = hover.af.mass * 9.81
        for _ in range(200):
            reading = hover.step(hover.af.mass * 9.81, (0.0, 0.0, 0.0))
        self.assertAlmostEqual(hover.truth.p[2], 5.0, delta=1e-6)
        self.assertAlmostEqual(reading["imu"][0][2], 9.81, places=6)

    def test_spin_through_180_degrees_keeps_turning(self):
        """Regression: normalizing to w >= 0 inside RK4 froze the attitude at yaw 180° while the rate grew."""
        sim = QuadSim(sensors=QUIET, p0=(0.0, 0.0, 5.0))
        sim.truth.w = [0.0, 0.0, 2.0]
        sim.truth.thrust = sim.af.mass * 9.81
        yaws = []
        for _ in range(600):
            gyro = sim.step(sim.af.mass * 9.81, (0.0, 0.0, 0.0))["imu"][1]
            self.assertAlmostEqual(gyro[2], 2.0, delta=1e-6)
            yaws.append(yaw_of_rotmat(q_to_rotmat(sim.truth.q)))
        self.assertTrue(any(abs(a - b) > math.pi for a, b in zip(yaws, yaws[1:])))      # it crossed ±180°

    def test_sensor_noise_streams_are_independent(self):
        a = QuadSim(seed=3)
        b = QuadSim(seed=3, sensors=replace(SensorSpec(), gnss_outages=((0.0, 1.0),), baro_rate=50.0))
        for _ in range(100):
            ra, rb = a.step(0.0, (0.0, 0.0, 0.0)), b.step(0.0, (0.0, 0.0, 0.0))
            self.assertEqual(ra["imu"], rb["imu"])
            self.assertEqual(ra["mag"], rb["mag"])
            self.assertIsNone(rb["gnss"])


class ClosedLoopTests(unittest.TestCase):
    def test_flies_and_lands_on_its_own_estimate(self):
        result = drone_flight.fly(seed=2, waypoints=SHORT)
        s = result["summary"]
        self.assertTrue(s["landed"])
        self.assertEqual([e for _, e in s["events"]][:3], [f"reached waypoint {i}" for i in range(3)])
        self.assertLess(s["rms_horizontal_m"], 0.35)
        self.assertEqual(sum(s["gated"].values()), 0)
        self.assertLess(math.dist(s["truth_landing_point"], s["estimated_landing_point"]), 0.5)
        self.assertLess(max(abs(a) for a in s["final_attitude_error_deg"]), 1.0)

    def test_gnss_outage_grows_the_ring_honestly_and_recovers(self):
        spec = replace(SensorSpec(), gnss_outages=((5.0, 11.0),))
        result = drone_flight.fly(seed=3, sensors=spec, waypoints=SHORT)
        t, ring = result["t"], result["ring"]
        at = lambda s: min(range(len(t)), key=lambda i: abs(t[i] - s))     # noqa: E731
        self.assertGreater(ring[at(10.9)], 3 * ring[at(4.9)])
        err = [math.dist(e[:2], tr[:2]) for e, tr in zip(result["est"], result["truth"])]
        inside = [e <= r for e, r, tt in zip(err, ring, t) if 5.0 <= tt < 11.0]
        self.assertGreater(sum(inside) / len(inside), 0.9)                    # the 95% ring holds the truth
        self.assertLess(err[at(14.0)], 0.6)                                   # GNSS is back and accepted
        self.assertEqual(result["summary"]["gated"]["gnss_pos"], 0)

    def test_command_line(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            drone_flight.main(["--mission", "short", "--fly-on", "truth", "--seed", "4"])
        self.assertIn("flew on the truth", out.getvalue())


if __name__ == "__main__":
    unittest.main()
