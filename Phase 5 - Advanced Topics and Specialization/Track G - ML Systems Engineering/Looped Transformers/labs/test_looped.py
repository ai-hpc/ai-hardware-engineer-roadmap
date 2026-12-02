"""Tests for the looped-transformer labs (standard library only)."""
import math
import random
import unittest

from halting import (entropy, exit_distribution, expected_loops, kl, lambdas_from_distribution,
                     optimal_exit_distribution, regularized_objective, threshold_exit, truncated_geometric,
                     uniform)
from loop_cost import (ORIN_NANO_8GB_SUPER, OURO_1_4B, OURO_1_4B_PUBLISHED_PARAMS, LoopedConfig,
                       decode_bytes_per_token, fits, kv_cache_bytes, kv_read_bytes, lower_bound_seconds,
                       param_count)
from looped_algorithms import (gd_predictions, least_squares_prediction, looped_lsa_predictions,
                               make_regression, max_stable_step)
from tiny_looped import LoopedDecoder, looped_forward, random_block, unrolled_forward


class CostModel(unittest.TestCase):
    def test_ouro_parameter_count_matches_published_metadata(self):
        self.assertEqual(param_count(OURO_1_4B)["total"], OURO_1_4B_PUBLISHED_PARAMS)

    def test_looping_scales_kv_capacity_but_sharing_does_not_save_traffic(self):
        c = OURO_1_4B
        one = c.with_loops(1)
        self.assertEqual(kv_cache_bytes(c, 4096, "per_loop"), 4 * kv_cache_bytes(one, 4096, "per_loop"))
        self.assertEqual(kv_cache_bytes(c, 4096, "shared_first"), kv_cache_bytes(one, 4096, "per_loop"))
        self.assertEqual(kv_cache_bytes(c, 4096, "per_loop"), 3 * 2 ** 30)          # 3 GiB at 4K, BF16
        self.assertEqual(kv_read_bytes(c, 1024, "shared_first"), kv_read_bytes(c, 1024, "per_loop"))
        self.assertLess(kv_read_bytes(c, 1024, "shared_first", fused_loops=True), kv_read_bytes(c, 1024, "per_loop"))

    def test_decode_traffic_bounds(self):
        c = OURO_1_4B
        sequential = decode_bytes_per_token(c, 1024)["total"]
        one_loop = decode_bytes_per_token(c.with_loops(1), 1024)["total"]
        parallel = decode_bytes_per_token(c, 1024, "shared_first", cross_loop_parallel=True)["total"]
        resident = decode_bytes_per_token(c, 1024, block_resident=True)["weights"]
        self.assertGreater(sequential, 3.5 * one_loop)
        self.assertLess(parallel, 1.01 * one_loop)
        self.assertLess(resident, 0.25 * decode_bytes_per_token(c, 1024)["weights"])
        ceiling = 1.0 / lower_bound_seconds(sequential, ORIN_NANO_8GB_SUPER)
        self.assertTrue(8.0 < ceiling < 11.0)                 # tokens/s upper bound at 102 GB/s peak

    def test_capacity_check_and_invalid_configs(self):
        weights = param_count(OURO_1_4B)["total"] * 2
        ok, margin = fits(ORIN_NANO_8GB_SUPER, 2.5e9, weights, kv_cache_bytes(OURO_1_4B, 4096, "per_loop"))
        self.assertFalse(ok)
        self.assertLess(margin, 0)
        ok, _ = fits(ORIN_NANO_8GB_SUPER, 2.5e9, weights, kv_cache_bytes(OURO_1_4B, 4096, "shared_first"))
        self.assertTrue(ok)
        with self.assertRaises(ValueError):
            LoopedConfig(64, 128, 4, 3, 16, 100, 2)            # heads not divisible by kv heads
        with self.assertRaises(ValueError):
            OURO_1_4B.with_loops(0)
        with self.assertRaises(ValueError):
            kv_cache_bytes(OURO_1_4B, 10, "everything")


class TinyLoopedBlock(unittest.TestCase):
    def setUp(self):
        rng = random.Random(1)
        self.x = [[rng.gauss(0, 1) for _ in range(16)] for _ in range(6)]
        self.p = random_block(16, 2, 32, seed=0)

    def test_looping_is_an_unrolled_stack_with_tied_weights(self):
        for inject, loop_norm in ((True, False), (False, True), (True, True)):
            looped, _ = looped_forward(self.p, self.x, 4, inject, loop_norm)
            self.assertEqual(looped, unrolled_forward([self.p] * 4, self.x, inject, loop_norm))
        untied = unrolled_forward([random_block(16, 2, 32, seed=s) for s in range(4)], self.x)
        self.assertNotEqual(looped_forward(self.p, self.x, 4)[0], untied)

    def test_attention_is_causal(self):
        changed = [list(v) for v in self.x]
        changed[-1] = [v + 1.0 for v in changed[-1]]
        a, _ = looped_forward(self.p, self.x, 3)
        b, _ = looped_forward(self.p, changed, 3)
        self.assertEqual(a[:-1], b[:-1])
        self.assertNotEqual(a[-1], b[-1])

    def test_per_loop_kv_cache_is_exact_and_sharing_is_an_approximation(self):
        full, _ = looped_forward(self.p, self.x, 3)
        exact = LoopedDecoder(self.p, 3, "per_loop")
        shared = LoopedDecoder(self.p, 3, "shared_first")
        exact_out = [exact.step(v) for v in self.x]
        shared_out = [shared.step(v) for v in self.x]
        for a, b in zip(exact_out, full):
            for u, w in zip(a, b):
                self.assertAlmostEqual(u, w, places=12)
        self.assertGreater(max(abs(u - w) for a, b in zip(shared_out, full) for u, w in zip(a, b)), 1e-6)
        self.assertEqual(exact.cached_vectors(), 3 * shared.cached_vectors())
        one = LoopedDecoder(self.p, 1, "shared_first")
        self.assertEqual([one.step(v) for v in self.x], looped_forward(self.p, self.x, 1)[0])

    def test_contractive_block_converges_and_exits_early(self):
        p = random_block(16, 2, 32, seed=0, scale=0.05)
        _, residuals = looped_forward(p, self.x, 30, inject=True, loop_norm=True)
        self.assertLess(residuals[-1], 1e-6)
        _, early = looped_forward(p, self.x, 30, inject=True, loop_norm=True, tol=1e-3)
        self.assertLess(len(early), 30)
        self.assertLess(early[-1], 1e-3)


class LoopsAsAlgorithms(unittest.TestCase):
    def test_k_loops_of_one_lsa_layer_are_k_gd_steps(self):
        xs, ys, xq, _ = make_regression(16, 4, seed=3)
        eta = 0.5 * max_stable_step(xs)
        gd = gd_predictions(xs, ys, xq, [eta] * 30)
        lsa = looped_lsa_predictions(xs, ys, xq, [eta] * 30)
        for a, b in zip(gd, lsa):
            self.assertAlmostEqual(a, b, delta=1e-10 * max(1.0, abs(a)))

    def test_untied_layers_implement_a_step_schedule(self):
        xs, ys, xq, _ = make_regression(12, 3, seed=4)
        schedule = [0.9 * max_stable_step(xs) / (k + 1) for k in range(8)]
        for a, b in zip(gd_predictions(xs, ys, xq, schedule), looped_lsa_predictions(xs, ys, xq, schedule)):
            self.assertAlmostEqual(a, b, delta=1e-10 * max(1.0, abs(a)))

    def test_more_loops_converge_to_least_squares_until_the_step_is_unstable(self):
        xs, ys, xq, _ = make_regression(20, 4, seed=5)
        target, limit = least_squares_prediction(xs, ys, xq), max_stable_step(xs)
        stable = looped_lsa_predictions(xs, ys, xq, [0.8 * limit] * 200)
        errors = [abs(p - target) for p in stable]
        self.assertLess(errors[-1], 1e-6)
        self.assertLess(errors[199], errors[9])
        unstable = looped_lsa_predictions(xs, ys, xq, [1.1 * limit] * 200)
        self.assertGreater(abs(unstable[-1] - target), 1e3)


class Halting(unittest.TestCase):
    def test_exit_distribution_matches_the_reference_recursion(self):
        p = exit_distribution([0.2, 0.5, 0.25, 0.9])
        self.assertAlmostEqual(sum(p), 1.0, places=15)
        expected = [0.2, 0.8 * 0.5, 0.8 * 0.5 * 0.25, 0.8 * 0.5 * 0.75]   # last loop takes the remainder
        for a, b in zip(p, expected):
            self.assertAlmostEqual(a, b, places=15)
        self.assertEqual(exit_distribution([1.0, 0.3, 0.3]), [1.0, 0.0, 0.0])
        self.assertEqual(exit_distribution([0.0, 0.0, 0.7]), [0.0, 0.0, 1.0])
        self.assertAlmostEqual(expected_loops(p), sum((i + 1) * v for i, v in enumerate(expected)))
        back = lambdas_from_distribution(p)
        self.assertAlmostEqual(back[1], 0.5, places=12)

    def test_threshold_exit_is_monotone_and_q_one_usually_means_last(self):
        p = exit_distribution([0.3, 0.4, 0.5, 0.6])
        steps = [threshold_exit(p, q) for q in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)]
        self.assertEqual(steps, sorted(steps))
        self.assertEqual(threshold_exit(p, 1.0), 3)
        self.assertEqual(threshold_exit(p, 0.25), 0)

    def test_entropy_regularized_optimum_is_boltzmann(self):
        losses = [2.1, 1.4, 1.2, 1.25]
        for beta in (0.05, 0.3, 2.0):
            best = optimal_exit_distribution(losses, beta)
            value = regularized_objective(best, losses, beta)
            rng = random.Random(7)
            for _ in range(200):
                raw = [b * math.exp(rng.gauss(0, 0.3)) for b in best]
                other = [r / sum(raw) for r in raw]
                self.assertLessEqual(value, regularized_objective(other, losses, beta) + 1e-12)
        self.assertEqual(max(range(4), key=lambda i: optimal_exit_distribution(losses, 1e-3)[i]), 2)
        wide = optimal_exit_distribution(losses, 1e3)
        self.assertLess(kl(wide, uniform(4)), 1e-6)
        self.assertAlmostEqual(kl(best, uniform(4)), math.log(4) - entropy(best), places=12)

    def test_geometric_prior(self):
        prior = truncated_geometric(4, 0.5)
        self.assertAlmostEqual(sum(prior), 1.0, places=15)
        self.assertAlmostEqual(prior[0] / prior[1], 2.0, places=12)


if __name__ == "__main__":
    unittest.main()
