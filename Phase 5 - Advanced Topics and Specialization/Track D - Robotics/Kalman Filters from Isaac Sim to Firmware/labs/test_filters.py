"""Tests for the Python reference filters, sensor models and the log contract (standard library only)."""
import contextlib
import importlib.util
import io
import math
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from consistency import (ConstantVelocity1D, NisMonitor, averaged_band, chi2_ppf, fraction_inside, nees,
                         run_cv_monte_carlo)
from ekf_planar import (Event, PlanarEKF, PlanarParams, ReplayEKF, apply, default_p0, drive_nees, events_from_log,
                        jacobian, process, process_noise, simulate_model, wheel_odometry, wheel_sigmas)
import filter_tracks
import filters_on_log
import landmarks
import visual_consistency
from eskf_attitude import AttitudeESKF, AttitudeParams, WheelAcceleration
from kf_linear import ComplementaryFilter, KalmanFilter, TiltKF, TiltParams, joseph_update, simple_update
from kfmath import cholesky, eye, inv_spd, is_positive_definite, matmul, max_asymmetry, transpose, wrap_angle
from quat import local_error, q_from_rotvec, q_mul, q_to_rotmat, skew, yaw_of
from sensor_models import (AxisNoise, allan_deviation, encoder_speeds, log_spaced_clusters, simulate_axis,
                           white_noise_density_from_adev)
from sim_log import (DEFAULT_PROFILE, NoiseSpec, SimLog, add_noise, gyro_attitude_rate_error, read_log,
                     synthetic_drive, synthetic_tilt, validate, write_log)


class MathAndStatistics(unittest.TestCase):
    def test_chi_square_quantiles_match_tables(self):
        for p, dof, expected in [(0.95, 1, 3.8415), (0.95, 2, 5.9915), (0.99, 2, 9.2103), (0.95, 3, 7.8147),
                                 (0.99, 1, 6.6349), (0.975, 10, 20.4832), (0.025, 10, 3.2470)]:
            self.assertAlmostEqual(chi2_ppf(p, dof), expected, places=3)

    def test_spd_inverse_and_rejection_of_indefinite(self):
        a = [[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]]
        product = matmul(a, inv_spd(a))
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(product[i][j], 1.0 if i == j else 0.0, places=12)
        with self.assertRaises(ValueError):
            cholesky([[1.0, 2.0], [2.0, 1.0]])

    def test_wrap_angle_range(self):
        for angle in (-7.0, -math.pi, 0.0, math.pi, 3 * math.pi, 100.0):
            w = wrap_angle(angle)
            self.assertTrue(-math.pi < w <= math.pi)
            self.assertAlmostEqual(math.cos(w), math.cos(angle), places=12)


class LinearFilter(unittest.TestCase):
    def test_consistent_with_true_noise_and_flags_mistuning(self):
        model, runs = ConstantVelocity1D(), 30
        band = averaged_band(2, runs)
        nees_ok, nis_ok = run_cv_monte_carlo(model, runs, 150, seed=3)
        self.assertGreater(fraction_inside(nees_ok, band), 0.9)
        self.assertAlmostEqual(sum(nees_ok) / len(nees_ok), 2.0, delta=0.3)
        self.assertAlmostEqual(sum(nis_ok) / len(nis_ok), 1.0, delta=0.15)
        overconfident, _ = run_cv_monte_carlo(model, runs, 150, seed=3, q_scale=0.01)
        self.assertGreater(sum(overconfident) / len(overconfident), band[1] * 3)
        underconfident, _ = run_cv_monte_carlo(model, runs, 150, seed=3, q_scale=100.0)
        self.assertLess(fraction_inside(underconfident, band), 0.5)

    def test_nis_monitor_is_quiet_when_consistent_and_flags_overconfidence(self):
        model = ConstantVelocity1D()
        for q_scale, expected in ((1.0, "ok"), (0.01, "high"), (100.0, "low")):
            rng, kf = random.Random(9), KalmanFilter([0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]])
            monitor, truth, counts = NisMonitor(1, window=100), [0.0, 0.0], {}
            q_true, q_filter = model.q_matrix(), model.q_matrix(model.q * q_scale)
            low = cholesky(q_true)                                          # truth follows the filter's true model
            for _ in range(3000):
                w = [rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)]
                truth = [truth[0] + model.dt * truth[1] + low[0][0] * w[0],
                         truth[1] + low[1][0] * w[0] + low[1][1] * w[1]]
                kf.predict(model.f(), q_filter)
                result = kf.update([truth[0] + rng.gauss(0.0, math.sqrt(model.r))], [[1.0, 0.0]], [[model.r]])
                status = monitor.add(result.nis)
                counts[status] = counts.get(status, 0) + 1
            if expected == "low":
                # Weak power: R dominates S, so an inflated Q barely moves NIS (measured: about 14 %
                # of windows flagged). Overconfidence, the dangerous direction, is flagged reliably.
                self.assertGreater(counts.get("low", 0), 0.05 * (3000 - 99), counts)
                self.assertEqual(counts.get("high", 0), 0, counts)
            else:
                self.assertGreater(counts.get(expected, 0), 0.8 * (3000 - 99), (q_scale, counts, q_true))

    def test_joseph_equals_simple_form_only_for_optimal_gain(self):
        p = [[2.0, 0.3], [0.3, 1.0]]
        h, r = [[1.0, 0.0]], [[0.5]]
        kf = KalmanFilter([0.0, 0.0], p)
        _, s = kf.innovation([0.0], h, r)
        k_opt = matmul(matmul(p, [[1.0], [0.0]]), inv_spd(s))
        joseph, simple = joseph_update(p, k_opt, h, r), simple_update(p, k_opt, h)
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(joseph[i][j], simple[i][j], places=12)
        k_bad = [[0.9], [0.4]]                     # a deliberately wrong gain
        joseph_bad, simple_bad = joseph_update(p, k_bad, h, r), simple_update(p, k_bad, h)
        self.assertTrue(is_positive_definite(joseph_bad))
        self.assertEqual(max_asymmetry(joseph_bad), 0.0)
        self.assertGreater(max_asymmetry(simple_bad), 1e-3)

    def test_rejected_measurements_leave_state_untouched(self):
        kf = KalmanFilter([1.0, 2.0], [[1.0, 0.0], [0.0, 1.0]])
        before = (list(kf.x), [list(r) for r in kf.P])
        self.assertEqual(kf.update([math.nan], [[1.0, 0.0]], [[0.1]]).reason, "non_finite")
        self.assertEqual(kf.update([100.0], [[1.0, 0.0]], [[0.1]], gate=chi2_ppf(0.999, 1)).reason, "gated")
        self.assertEqual((kf.x, kf.P), before)

    @staticmethod
    def tilt_run(params):
        log = synthetic_tilt(amplitudes=(0.0, 0.6, 0.0))
        kf, total, count, sq = TiltKF(params), 0.0, 0, 0.0
        for i, row in enumerate(log.rows):
            pitch = math.asin(2 * (row["gt_qw"] * row["gt_qy"] - row["gt_qz"] * row["gt_qx"]))
            kf.step(row["gyro_y"], row["acc_x"], row["acc_z"])
            if i > 400:
                total += nees([pitch - kf.angle, log.truth_bias[i][1] - kf.bias], kf.kf.P)
                sq += (pitch - kf.angle) ** 2
                count += 1
        return total / count, math.sqrt(sq / count)

    def test_integration_rule_is_model_error_not_tuning(self):
        consistent, rmse_trapezoid = self.tilt_run(TiltParams())
        overconfident, rmse_endpoint = self.tilt_run(replace(TiltParams(), trapezoid=False))
        self.assertTrue(1.0 < consistent < 2.5, consistent)          # 2 states: expect about 2
        self.assertGreater(overconfident, 10.0)                       # datasheet Q + end-point rule
        self.assertLess(rmse_trapezoid, rmse_endpoint / 3)

    def test_tilt_filter_beats_complementary_and_finds_bias(self):
        log = synthetic_tilt(amplitudes=(0.0, 0.6, 0.0))
        params = TiltParams()
        kf, cf = TiltKF(params), ComplementaryFilter(1.0, params.dt)
        err_kf = err_cf = 0.0
        for i, row in enumerate(log.rows):
            pitch = math.asin(2 * (row["gt_qw"] * row["gt_qy"] - row["gt_qz"] * row["gt_qx"]))
            kf.step(row["gyro_y"], row["acc_x"], row["acc_z"])
            cf.step(row["gyro_y"], row["acc_x"], row["acc_z"])
            if i > 400:
                err_kf += (kf.angle - pitch) ** 2
                err_cf += (cf.angle - pitch) ** 2
        self.assertLess(err_kf, err_cf / 4.0)
        self.assertAlmostEqual(kf.bias, log.truth_bias[-1][1], delta=5e-4)


class SensorModels(unittest.TestCase):
    def test_allan_deviation_recovers_white_noise_density(self):
        dt, density = 0.01, 0.002
        rates, _ = simulate_axis([0.0] * 40000, dt, AxisNoise(density, 0.0), random.Random(5))
        adev = allan_deviation(rates, dt, log_spaced_clusters(len(rates), 12))
        self.assertAlmostEqual(white_noise_density_from_adev(adev, tau=1.0), density, delta=0.15 * density)
        slopes = [math.log(adev[i + 1][1] / adev[i][1]) / math.log(adev[i + 1][0] / adev[i][0]) for i in range(4)]
        self.assertTrue(all(-0.65 < s < -0.35 for s in slopes))

    def test_encoder_speed_errors_telescope(self):
        dt, radius, ticks = 0.01, 0.033, 360
        angles = [0.37 * (i * dt) ** 2 + 2.0 * i * dt for i in range(500)]
        speeds = encoder_speeds(angles, ticks, radius, dt)
        travelled = sum(s * dt for s in speeds)
        self.assertLessEqual(abs(travelled - radius * (angles[-1] - angles[0])), 2 * math.pi * radius / ticks + 1e-12)

    def test_wheel_odometry_and_its_noise(self):
        v, w = wheel_odometry(10.0, 12.0, 0.033, 0.16)
        self.assertAlmostEqual(v, 0.363)
        self.assertAlmostEqual(w, 0.4125)
        sv, sw = wheel_sigmas(0.05, 0.033, 0.16)
        self.assertAlmostEqual(sv, 0.033 * 0.05 / math.sqrt(2))
        self.assertAlmostEqual(sw, 0.033 * 0.05 * math.sqrt(2) / 0.16)


class LogContract(unittest.TestCase):
    def setUp(self):
        self.log = synthetic_drive(seed=7)

    def mutated(self, column=None, fn=None, manifest=None):
        rows = [dict(r) for r in self.log.rows]
        if column:
            for r in rows:
                r[column] = fn(r[column])
        new_manifest = dict(self.log.manifest, **(manifest or {}))
        return SimLog(rows, new_manifest)

    def codes(self, log):
        return {f.code for f in validate(log)}

    def test_clean_logs_pass_and_round_trip(self):
        self.assertEqual(validate(self.log), [])
        self.assertEqual(validate(synthetic_tilt()), [])
        with tempfile.TemporaryDirectory() as d:
            write_log(self.log, Path(d) / "a.csv", Path(d) / "a.json")
            back = read_log(Path(d) / "a.csv", Path(d) / "a.json")
        self.assertEqual(validate(back), [])
        self.assertEqual(back.rows[100], self.log.rows[100])

    def test_convention_errors_are_caught(self):
        self.assertIn("gravity_sign", self.codes(self.mutated("acc_z", lambda v: -v)))
        self.assertIn("gyro_yaw_mismatch", self.codes(self.mutated("gyro_z", lambda v: -v)))
        swapped = [dict(r, gyro_z=r["gyro_x"]) for r in self.log.rows]
        self.assertIn("gyro_yaw_mismatch", self.codes(SimLog(swapped, self.log.manifest)))
        robot = dict(self.log.manifest["robot"], wheel_radius=0.066)
        self.assertIn("wheel_speed_mismatch", self.codes(self.mutated(manifest={"robot": robot})))
        self.assertIn("quaternion_norm", self.codes(self.mutated("gt_qw", lambda v: v * 1.01)))

    def test_clock_and_value_errors_are_caught(self):
        rows = [dict(r) for r in self.log.rows]
        rows[50]["t"] = rows[49]["t"]
        self.assertIn("time_not_increasing", self.codes(SimLog(rows, self.log.manifest)))
        rows = [dict(r) for r in self.log.rows]
        rows[10]["gyro_x"] = math.nan
        self.assertIn("non_finite", self.codes(SimLog(rows, self.log.manifest)))
        rows = [dict(r) for r in self.log.rows]
        fix_row = next(r for r in rows if r["fix_valid"])
        fix_row["fix_t"] = fix_row["t"] + 0.5
        self.assertIn("fix_time", self.codes(SimLog(rows, self.log.manifest)))
        manifest = dict(self.log.manifest)
        del manifest["accel_convention"]
        self.assertIn("manifest_missing", self.codes(SimLog(self.log.rows, manifest)))

    def test_gyro_must_follow_the_true_attitude(self):
        clean = synthetic_drive(seed=1, noise=NoiseSpec(0.0, 0.0, (0.0, 0.0, 0.0), 0.0, 0.0, 0.0), fix_rate=1e-9)
        clean.manifest["noise"] = {"applied_by": "none"}
        self.assertLess(gyro_attitude_rate_error(clean.rows), 1e-4)
        self.assertEqual(validate(clean), [])
        # A pitch rate the body never turns at, as a physics solver can report for a resting chassis
        # (0.095 rad/s on Isaac Sim 6.1's Jetbot, Lecture 03). The yaw check alone cannot see it.
        phantom = SimLog([dict(r, gyro_y=r["gyro_y"] - 0.095) for r in clean.rows], clean.manifest)
        self.assertIn("gyro_attitude_mismatch", self.codes(phantom))
        self.assertNotIn("gyro_yaw_mismatch", self.codes(phantom))
        noisy = self.mutated("gyro_y", lambda v: v - 0.095)
        self.assertIn("gyro_attitude_mismatch", self.codes(noisy))
        self.assertNotIn("gyro_attitude_mismatch", self.codes(self.log))   # an ordinary 0.01 rad/s bias passes

    def test_add_noise_to_clean_recording(self):
        clean = synthetic_drive(seed=1, noise=NoiseSpec(0.0, 0.0, (0.0, 0.0, 0.0), 0.0, 0.0, 0.0), fix_rate=1e-9)
        clean.manifest["noise"] = {"applied_by": "none"}
        noisy = add_noise(clean, NoiseSpec(), seed=4, fix_rate=2.0, fix_delay=0.2)
        self.assertEqual(validate(noisy), [])
        self.assertGreater(sum(r["fix_valid"] for r in noisy.rows), 30)
        with self.assertRaises(ValueError):
            add_noise(noisy, NoiseSpec(), seed=5)


class FiltersOnLogTests(unittest.TestCase):
    def test_report_on_a_clean_recording(self):
        clean = synthetic_drive(seed=3, profile=DEFAULT_PROFILE[:3], fix_rate=1e-9,
                                noise=NoiseSpec(0.0, 0.0, (0.0, 0.0, 0.0), 0.0, 0.0, 0.0))
        clean.manifest["noise"] = {"applied_by": "none"}
        with tempfile.TemporaryDirectory() as d:
            write_log(clean, Path(d) / "c.csv", Path(d) / "c.json")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                report = filters_on_log.main([str(Path(d) / "c.csv"), str(Path(d) / "c.json"),
                                              "--seeds", "2", "--attitude-runs", "1"])
        self.assertEqual(report["findings"], [])
        self.assertAlmostEqual(report["geometry"]["calibrated_radius"], 0.033, delta=0.0005)
        self.assertAlmostEqual(report["geometry"]["calibrated_track"], 0.16, delta=0.003)
        self.assertEqual(report["planar"]["runs"], 2)
        self.assertTrue(0.0 < report["planar_calibrated"]["nees_mean"] < 10.0)
        self.assertLess(report["attitude_wheel_accel"]["tilt_rms_mrad"][0],
                        report["attitude_as_is"]["tilt_rms_mrad"][0] / 3)
        self.assertIn("planar EKF", out.getvalue())

class PlanarEKFTests(unittest.TestCase):
    def test_jacobian_matches_finite_differences(self):
        x, dt, eps = [0.3, -0.2, 0.7, 0.8, 0.25, 0.01], 0.02, 1e-6
        f = jacobian(x, dt)
        for j in range(6):
            plus, minus = list(x), list(x)
            plus[j] += eps
            minus[j] -= eps
            column = [(a - b) / (2 * eps) for a, b in zip(process(plus, dt), process(minus, dt))]
            for i in range(6):
                self.assertAlmostEqual(f[i][j], column[i], places=6)

    def test_consistent_on_its_own_model(self):
        dt, runs, steps = 0.02, 12, 200
        params, x0 = PlanarParams(imu_dt=dt), [0.0, 0.0, 0.0, 0.4, 0.0, 0.0]
        avg = [0.0] * steps
        for run in range(runs):
            ekf = PlanarEKF(params, x0=x0)
            for k, (truth, meas) in enumerate(simulate_model(params, steps, dt, random.Random(100 + run), x0=x0, fix_every=25)):
                ekf.predict(dt)
                for kind, values in meas:
                    apply(ekf, Event(0.0, kind, values))
                err = [t - e for t, e in zip(truth, ekf.x)]
                err[2] = wrap_angle(err[2])
                avg[k] += nees(err, ekf.P) / runs
        self.assertGreater(fraction_inside(avg, averaged_band(6, runs)), 0.9)

    def test_never_overconfident_on_unmodelled_motion(self):
        values = drive_nees([20, 21, 22])
        self.assertLess(max(values), averaged_band(3, 3)[1])

    def test_slip_is_gated_and_bias_is_found(self):
        log = synthetic_drive(seed=7, slip=(9.0, 10.0, 0.4))
        robot = log.manifest["robot"]
        ekf, gated = PlanarEKF(PlanarParams()), []
        for event in events_from_log(log.rows, robot["wheel_radius"], robot["track_width"]):
            result = apply(ekf, event)
            if result is not None and not result.accepted:
                gated.append((event.kind, event.t))
        self.assertTrue(gated and all(kind == "wheels" and 9.0 <= t < 10.0 for kind, t in gated))
        self.assertGreater(len(gated), 40)
        self.assertAlmostEqual(ekf.x[5], log.truth_bias[-1][2], delta=1.5e-3)
        final = log.rows[-1]
        self.assertLess(math.hypot(ekf.x[0] - final["gt_x"], ekf.x[1] - final["gt_y"]), 0.1)

    def test_delayed_fix_replay_equals_on_time_processing(self):
        late = synthetic_drive(seed=3, fix_rate=2.0, fix_delay=0.3)
        robot = late.manifest["robot"]
        arrival_order = events_from_log(late.rows, robot["wheel_radius"], robot["track_width"])
        a = ReplayEKF(PlanarEKF(PlanarParams()))
        for event in sorted(arrival_order, key=lambda e: e.t):   # stable sort = on-time order
            a.process(event)
        self.assertEqual(a.replays, 0)
        b = ReplayEKF(PlanarEKF(PlanarParams()))
        for event in arrival_order:
            b.process(event)
        self.assertGreater(b.replays, 10)
        self.assertEqual(a.ekf.x, b.ekf.x)        # identical floats, not just close
        self.assertEqual(a.ekf.P, b.ekf.P)
        self.assertEqual(b.process(Event(b.history[-1][0].t - 5.0, "fix", (0.0, 0.0))).reason, "too_old")

    def test_exact_q_is_van_loans_integral(self):
        """The closed form equals the integral of Φ(τ) G Qc Gᵀ Φ(τ)ᵀ over the step, by Simpson's rule."""
        params, dt, x = PlanarParams(exact_q=True), 0.5, [0.3, -0.2, 0.7, 0.4, 0.2, 0.01]
        a = [[f - (1.0 if i == j else 0.0) for j, f in enumerate(row)] for i, row in enumerate(jacobian(x, 1.0))]
        a2 = matmul(a, a)
        self.assertTrue(all(v == 0.0 for row in matmul(a2, a) for v in row))     # A³ = 0: Φ(τ) = I + Aτ + A²τ²/2
        qc = [[0.0] * 6 for _ in range(6)]
        qc[3][3], qc[4][4], qc[5][5] = params.sigma_a ** 2, params.sigma_alpha ** 2, params.sigma_bw ** 2
        steps, total = 200, [[0.0] * 6 for _ in range(6)]
        for k in range(steps + 1):
            tau, weight = dt * k / steps, (1 if k in (0, steps) else 4 if k % 2 else 2) * dt / (3 * steps)
            phi = [[(i == j) + a[i][j] * tau + a2[i][j] * tau * tau / 2 for j in range(6)] for i in range(6)]
            term = matmul(matmul(phi, qc), transpose(phi))
            total = [[total[i][j] + weight * term[i][j] for j in range(6)] for i in range(6)]
        q = process_noise(params, dt, x)
        for i in range(6):
            for j in range(6):
                self.assertAlmostEqual(q[i][j], total[i][j], delta=1e-14 + 1e-9 * abs(total[i][j]))
        first_order = process_noise(PlanarParams(), dt)
        self.assertEqual([first_order[i][j] for i in range(3) for j in range(6)], [0.0] * 18)
        with self.assertRaises(ValueError):
            process_noise(params, dt)

    def test_exact_q_turns_the_heading_by_the_trapezoid_rule(self):
        """A gyro reading that reveals a new rate also moves the heading by half a step of the change, so the
        filter integrates the rate like the trapezoid rule. The first-order Q leaves it behind by ω dt / 2."""
        dt, top = 0.005, 0.5
        errors = {}
        for exact in (False, True):
            p0 = default_p0()
            p0[5][5] = 1e-12                                   # bias known: the gyro reads the rate alone
            ekf, heading, previous = PlanarEKF(PlanarParams(exact_q=exact), p0=p0), 0.0, 0.0
            for k in range(400):
                rate = top * min(max(k - 100, 0), 200) / 200   # rest, a 1 s ramp to 0.5 rad/s, hold
                ekf.predict(dt)
                heading += 0.5 * (previous + rate) * dt
                self.assertTrue(ekf.update_gyro(rate).accepted)
                previous = rate
            errors[exact] = ekf.x[2] - heading
        self.assertAlmostEqual(errors[False], -top * dt / 2, delta=0.05 * top * dt / 2)
        self.assertLess(abs(errors[True]), 0.05 * top * dt / 2)


class AttitudeESKFTests(unittest.TestCase):
    def test_measurement_jacobian_matches_finite_differences(self):
        f = AttitudeESKF(AttitudeParams(), q0=q_from_rotvec((0.3, -0.5, 0.2)))
        h0 = f.predicted_specific_force()
        analytic = skew(h0)
        eps = 1e-6
        for j in range(3):
            d = [0.0, 0.0, 0.0]
            d[j] = eps
            q_plus = q_mul(f.q, q_from_rotvec(d))
            r = q_to_rotmat(q_plus)
            h_plus = [r[2][i] * 9.81 for i in range(3)]
            for i in range(3):
                self.assertAlmostEqual((h_plus[i] - h0[i]) / eps, analytic[i][j], places=4)

    def test_tracks_roll_pitch_learns_bias_and_rejects_shake(self):
        log = synthetic_tilt(shake=(12.0, 13.0, 3.0))
        f, prev, worst = AttitudeESKF(AttitudeParams()), None, 0.0
        inside = {"n": 0, "rejected": 0}
        outside = {"n": 0, "rejected": 0}
        for i, row in enumerate(log.rows):
            if prev is not None:
                f.predict((row["gyro_x"], row["gyro_y"], row["gyro_z"]), row["t"] - prev)
            prev = row["t"]
            result = f.update_accel((row["acc_x"], row["acc_y"], row["acc_z"]))
            bucket = inside if 12.0 <= row["t"] < 13.0 + 1e-9 else outside
            bucket["n"] += 1
            bucket["rejected"] += not result.accepted
            truth = (row["gt_qw"], row["gt_qx"], row["gt_qy"], row["gt_qz"])
            e, r = local_error(f.q, truth), q_to_rotmat(truth)
            world = [sum(r[a][b] * e[b] for b in range(3)) for a in range(3)]
            if i > 600:
                worst = max(worst, math.hypot(world[0], world[1]))
        self.assertLess(worst, 0.01)                       # roll/pitch within 0.6 degrees
        self.assertGreater(inside["rejected"], 0.9 * inside["n"])
        # A 99.9 % gate rejects about 0.1 % of good measurements by design; allow up to 0.5 %.
        self.assertLess(outside["rejected"], 0.005 * outside["n"])
        for i in range(3):
            self.assertAlmostEqual(f.b[i], log.truth_bias[-1][i], delta=1e-3)

    def test_trapezoidal_integration_makes_the_eskf_consistent(self):
        log = synthetic_tilt()
        means = {}
        for trapezoid in (True, False):
            f, prev, total, count = AttitudeESKF(replace(AttitudeParams(), trapezoid=trapezoid)), None, 0.0, 0
            for i, row in enumerate(log.rows):
                if prev is not None:
                    f.predict((row["gyro_x"], row["gyro_y"], row["gyro_z"]), row["t"] - prev)
                prev = row["t"]
                f.update_accel((row["acc_x"], row["acc_y"], row["acc_z"]))
                if i > 600:
                    err = local_error(f.q, (row["gt_qw"], row["gt_qx"], row["gt_qy"], row["gt_qz"]))
                    total += nees(list(err), [r[:3] for r in f.P[:3]])
                    count += 1
            means[trapezoid] = total / count
        self.assertTrue(0.7 < means[True] < 3.0, means)              # 3 states: expect about 3 or less
        self.assertGreater(means[False], 10.0)

    def test_yaw_is_unobservable_from_gravity(self):
        log = synthetic_tilt(amplitudes=(0.0, 0.0, 0.0), duration=20.0)
        f, prev = AttitudeESKF(AttitudeParams()), None
        start = f.world_axis_variance(2)
        for row in log.rows:
            if prev is not None:
                f.predict((row["gyro_x"], row["gyro_y"], row["gyro_z"]), row["t"] - prev)
            prev = row["t"]
            f.update_accel((row["acc_x"], row["acc_y"], row["acc_z"]))
        self.assertGreater(f.world_axis_variance(2), 20 * start)
        self.assertLess(f.world_axis_variance(0), start / 10)

    def test_non_finite_accelerometer_is_rejected_without_change(self):
        f = AttitudeESKF(AttitudeParams())
        before = (f.q, list(f.b), [list(r) for r in f.P])
        self.assertEqual(f.update_accel((math.nan, 0.0, 9.81)).reason, "non_finite")
        self.assertEqual((f.q, f.b, f.P), before)
        self.assertEqual(f.update_accel((0.0, 0.0, 9.81), linear=(math.nan, 0.0, 0.0)).reason, "non_finite")
        self.assertEqual((f.q, f.b, f.P), before)

    def test_driving_robot_needs_its_own_acceleration_removed(self):
        # The norm gate cannot see horizontal acceleration (second order in |a|). Uncompensated, the filter
        # tilts, learns a vertical gyro bias it has no information about and becomes overconfident in yaw
        # (measured 10-13 sigma, 11-12 mrad); with WheelAcceleration 0.1-0.3 sigma and 1.2-1.3 mrad.
        for compensate, check in ((False, lambda r, t: r > 5 and t > 0.008), (True, lambda r, t: r < 3 and t < 0.003)):
            for seed in (1, 2):
                log = synthetic_drive(seed=seed, profile=DEFAULT_PROFILE[:3])
                f = AttitudeESKF(AttitudeParams())
                wheels, sq = WheelAcceleration(log.manifest["robot"]["wheel_radius"]), 0.0
                for prev, row in zip(log.rows, log.rows[1:]):
                    dt = row["t"] - prev["t"]
                    f.predict((row["gyro_x"], row["gyro_y"], row["gyro_z"]), dt)
                    linear = wheels.update(row["wheel_l"], row["wheel_r"], dt, row["gyro_z"] - f.b[2])
                    f.update_accel((row["acc_x"], row["acc_y"], row["acc_z"]), linear if compensate else (0.0, 0.0, 0.0))
                    sq += math.acos(max(-1.0, min(1.0, q_to_rotmat(f.q)[2][2]))) ** 2
                last = log.rows[-1]
                yaw_error = wrap_angle(yaw_of(f.q) - yaw_of((last["gt_qw"], last["gt_qx"], last["gt_qy"], last["gt_qz"])))
                ratio = abs(yaw_error) / math.sqrt(f.world_axis_variance(2))
                tilt_rms = math.sqrt(sq / (len(log.rows) - 1))
                self.assertTrue(check(ratio, tilt_rms), (compensate, seed, ratio, tilt_rms))


class LandmarkTests(unittest.TestCase):
    """landmarks.py: range and bearing from a body-mounted camera to a known landmark."""

    def test_jacobian_matches_finite_differences(self):
        rng, eps = random.Random(11), 1e-6
        for _ in range(20):
            x = [rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-3.1, 3.1), 0.3, 0.1, 0.01]
            landmark, offset = (rng.uniform(-4, 4), rng.uniform(-4, 4)), (rng.uniform(0, 0.2), rng.uniform(-0.05, 0.05))
            hm = landmarks.jacobian(x, landmark, offset)
            for j in range(6):
                plus, minus = list(x), list(x)
                plus[j] += eps
                minus[j] -= eps
                hp, hn = landmarks.range_bearing(plus, landmark, offset), landmarks.range_bearing(minus, landmark, offset)
                self.assertAlmostEqual(hm[0][j], (hp[0] - hn[0]) / (2 * eps), places=5)
                self.assertAlmostEqual(hm[1][j], wrap_angle(hp[1] - hn[1]) / (2 * eps), places=5)

    def test_update_is_consistent_with_its_own_model(self):
        rng, trials = random.Random(5), 2000
        x_hat, landmark, offset = [1.0, 0.5, 0.4, 0.3, 0.0, 0.0], (4.0, 2.5), (0.09, 0.0)
        p = [[0.0] * 6 for _ in range(6)]
        for i, var in enumerate((0.05 ** 2, 0.05 ** 2, 0.02 ** 2, 0.01, 0.01, 1e-4)):
            p[i][i] = var
        p[0][2] = p[2][0] = 0.3 * 0.05 * 0.02                     # a little position-heading correlation
        chol, sigma_r, sigma_b = cholesky(p), 0.04, 0.004
        nis, nees3 = [], []
        for _ in range(trials):
            n = [rng.gauss(0, 1) for _ in range(6)]
            truth = [x_hat[i] + sum(chol[i][j] * n[j] for j in range(6)) for i in range(6)]
            r, b = landmarks.range_bearing(truth, landmark, offset)
            z = (r + rng.gauss(0, sigma_r), b + rng.gauss(0, sigma_b))
            ekf = PlanarEKF(PlanarParams(), x0=x_hat, p0=p)
            result = landmarks.update_landmark(ekf, z, landmark, offset, sigma_r, sigma_b, probability=0.99999)
            self.assertTrue(result.accepted)
            nis.append(result.nis)
            e = [ekf.x[0] - truth[0], ekf.x[1] - truth[1], wrap_angle(ekf.x[2] - truth[2])]
            nees3.append(nees(e, [row[:3] for row in ekf.P[:3]]))
        self.assertAlmostEqual(sum(nis) / trials, 2.0, delta=0.15)        # chi-square, 2 degrees of freedom
        self.assertAlmostEqual(sum(nees3) / trials, 3.0, delta=0.2)       # the posterior is honest too

    def test_gate_wrap_and_bad_input(self):
        x, p0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [[0.0] * 6 for _ in range(6)]
        for i in range(6):
            p0[i][i] = 1e-4
        behind = (-3.0, 0.001)                                     # straight behind: a bearing just under +pi
        r, b = landmarks.range_bearing(x, behind)
        self.assertGreater(b, math.pi - 0.001)
        measured = wrap_angle(b + 0.002)                           # 2 mrad further: across the cut, near -pi
        self.assertLess(measured, -math.pi + 0.002)
        ekf = PlanarEKF(PlanarParams(), x0=x, p0=p0)
        self.assertTrue(landmarks.update_landmark(ekf, (r, measured), behind).accepted)   # wrapped: a 2 mrad surprise
        self.assertLess(abs(wrap_angle(ekf.x[2] - x[2])), 0.01)
        ekf = PlanarEKF(PlanarParams(), x0=x, p0=p0)
        result = landmarks.update_landmark(ekf, (r + 1.0, b), behind)                       # 1 m range outlier
        self.assertEqual((result.accepted, result.reason), (False, "gated"))
        self.assertEqual(ekf.x, x)
        self.assertEqual(landmarks.update_landmark(ekf, (math.nan, b), behind).reason, "non_finite")
        self.assertEqual(ekf.x, x)


class FilterTracksTests(unittest.TestCase):
    """filter_tracks.py: the tracks and the uncertainty ellipse that the Isaac Sim window draws."""

    def test_ellipse_is_the_95_percent_contour(self):
        k = filter_tracks.CHI2_2DOF_95
        for pxx, pxy, pyy in ((0.04, 0.0, 0.01), (0.02, 0.012, 0.03), (1e-4, -5e-5, 4e-4)):
            inv = inv_spd([[pxx, pxy], [pxy, pyy]])
            points = filter_tracks.ellipse(1.0, -2.0, pxx, pxy, pyy)
            self.assertAlmostEqual(points[0][0], points[-1][0])            # closed polyline
            for x, y in points:
                d = [x - 1.0, y + 2.0]
                self.assertAlmostEqual(sum(d[i] * inv[i][j] * d[j] for i in range(2) for j in range(2)), k, places=9)
        aligned = filter_tracks.ellipse(0.0, 0.0, 0.04, 0.0, 0.01)
        self.assertAlmostEqual(max(abs(x) for x, _ in aligned), math.sqrt(k) * 0.2, places=9)
        self.assertAlmostEqual(filter_tracks.semi_major(0.04, 0.0, 0.01), math.sqrt(k) * 0.2, places=12)

    def test_tracks_tell_the_p0_story(self):
        clean = synthetic_drive(seed=3, profile=DEFAULT_PROFILE[:3], fix_rate=1e-9,
                                noise=NoiseSpec(0.0, 0.0, (0.0, 0.0, 0.0), 0.0, 0.0, 0.0))
        clean.manifest["noise"] = {"applied_by": "none"}
        tracks = filter_tracks.filter_tracks(clean, seed=1)
        self.assertEqual(tracks["rms_m"], filter_tracks.filter_tracks(clean, seed=1)["rms_m"])   # seeded
        self.assertEqual(len(tracks["fixes"]), 8)                       # 1 Hz over 9 s, the first at t = 1 s
        e = tracks["ellipse_m"]
        # P0 = R = (10 cm)^2 and the robot stands still before the first fix: a gain of 1/2 halves the variance
        self.assertAlmostEqual(e["after_first_fix"] / e["before_first_fix"], 1 / math.sqrt(2), delta=0.01)
        self.assertLess(tracks["rms_m"]["known_start"], tracks["rms_m"]["ekf"])
        noisy, dead, expected, n = add_noise(clean, NoiseSpec(), seed=1, fix_rate=1.0), PlanarEKF(PlanarParams()), [], 0
        for event in events_from_log(noisy.rows, noisy.manifest["robot"]["wheel_radius"],
                                     noisy.manifest["robot"]["track_width"]):
            if event.kind != "fix":                                      # dead reckoning never sees the fixes
                apply(dead, event)
            if event.kind == "gyro":
                if n % 4 == 0:
                    expected.append((dead.x[0], dead.x[1]))
                n += 1
        self.assertEqual(tracks["dead_reckoning"], expected)
        blind = filter_tracks.filter_tracks(clean, seed=1, fix_rate=0.0)
        self.assertEqual(blind["fixes"], [])
        self.assertEqual(blind["ekf"], blind["dead_reckoning"])          # no fixes: the EKF is dead reckoning
        self.assertGreater(blind["ellipse_m"]["end"], blind["ellipse_m"]["start"])   # and its doubt only grows

    def test_command_line(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            tracks = filter_tracks.main(["--synthetic", "--seed", "2"])
        self.assertIn("RMS position error against the truth", out.getvalue())
        self.assertEqual(set(tracks["rms_m"]), {"ekf", "known_start", "dead_reckoning"})
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            filter_tracks.main(["--synthetic", "--fix-rate", "0"])


class CameraFixTests(unittest.TestCase):
    """Part B: camera fixes from the shipped Isaac recording (labs/data) and the rules that keep them honest."""
    DATA = Path(__file__).resolve().parent / "data"

    def paths(self):
        return tuple(self.DATA / f"isaac_jetbot_run{suffix}"
                     for suffix in (".csv", ".json", ".landmarks.csv", ".camera.json"))

    def test_reader_leaves_out_boards_cut_by_the_image_edge(self):
        _, _, marks, camera = self.paths()
        kept, boards, offset = landmarks.read_visual(marks, camera)
        every = landmarks.read_visual(marks, camera, keep_cut=True)[0]
        self.assertEqual(len(every) - len(kept), sum(r["cut"] for r in every))
        self.assertTrue(0 < len(every) - len(kept) < len(every) // 10)
        self.assertFalse(any(r["cut"] for r in kept))
        self.assertEqual(set(boards), set(range(6)))
        self.assertAlmostEqual(offset[0], 0.0694, places=3)
        with tempfile.TemporaryDirectory() as tmp:            # a CSV from before the column existed: all kept
            old = Path(tmp) / "old.csv"
            old.write_text("\n".join(",".join(line.split(",")[:-1]) for line in marks.read_text().splitlines()))
            self.assertEqual(len(landmarks.read_visual(old, camera)[0]), len(every))

    def test_accuracy_report_needs_no_opencv(self):
        _, _, marks, camera = self.paths()
        with contextlib.redirect_stdout(io.StringIO()):
            lines = landmarks.main([str(marks), str(camera)])
        self.assertTrue(lines[0].startswith("567 detections in 210 frames (2.70 per frame)"), lines[0])
        self.assertEqual(lines[1], "bearing error: mean +0.07 mrad, RMS 0.24 mrad")
        self.assertTrue(lines[3].startswith("13 more cut by the image edge, not used"), lines[3])

    @unittest.skipUnless(importlib.util.find_spec("cv2") and importlib.util.find_spec("numpy"), "needs OpenCV")
    def test_board_must_be_whole_in_the_picture(self):
        import visual_fixes
        def square(x, y, side):
            return [(x, y), (x + side, y), (x + side, y + side), (x, y + side)]
        size, marker, board = (1280, 720), 0.4 * 2 / 3, 0.4          # white border: a quarter of the marker
        inside = lambda corners: visual_fixes.board_in_picture(corners, size, marker, board)   # noqa: E731
        self.assertTrue(inside(square(100, 100, 64)))
        self.assertTrue(inside(square(17, 17, 64)))                  # 17 px from the edge, the border needs 16
        self.assertFalse(inside(square(15, 100, 64)))
        self.assertFalse(inside(square(1279 - 64 - 15, 100, 64)))
        self.assertFalse(inside(square(100, 719 - 64 - 15, 64)))
        self.assertTrue(inside(square(15, 100, 40)))                 # a smaller marker needs only 10 px

    def test_camera_fixes_need_the_exact_q_and_the_edge_rule(self):
        csv_path, manifest, marks, camera = self.paths()
        log, band = read_log(csv_path, manifest), averaged_band(3, 3)
        first = visual_consistency.summary(visual_consistency.camera_nees(
            log, landmarks.read_visual(marks, camera, keep_cut=True), (1, 2, 3), False, 0.0005))
        final = visual_consistency.summary(visual_consistency.camera_nees(
            log, landmarks.read_visual(marks, camera), (1, 2, 3), True, landmarks.SIGMA_BEARING))
        self.assertGreater(first["max"], 2 * band[1])                 # as first built: far too confident
        self.assertLess(final["max"], band[1])                        # never overconfident
        self.assertLess(final["rms_m"], 0.01)

    def test_filter_tracks_with_camera_fixes(self):
        csv_path, manifest, marks, camera = self.paths()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            tracks = filter_tracks.main([str(csv_path), str(manifest), "--landmarks", str(marks),
                                         "--camera", str(camera)])
        self.assertIn("exact process noise", out.getvalue())
        self.assertEqual(len(tracks["rays"]), len(landmarks.read_visual(marks, camera)[0]))
        self.assertTrue(all(ok for *_, ok in tracks["rays"]))
        self.assertEqual(tracks["fixes"], [])
        self.assertTrue(tracks["settings"]["visual"] and tracks["settings"]["exact_q"])
        self.assertLess(tracks["rms_m"]["ekf"], min(0.01, tracks["rms_m"]["dead_reckoning"]))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            filter_tracks.main([str(csv_path), str(manifest), "--landmarks", str(marks)])


if __name__ == "__main__":
    unittest.main()
