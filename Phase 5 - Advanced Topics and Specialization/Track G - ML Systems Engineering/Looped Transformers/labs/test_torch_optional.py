"""Smoke tests for the optional PyTorch experiments: tiny budgets, skipped cleanly without PyTorch.

They check that the scripts run end to end and report what the lectures quote.
They do not reproduce the lectures' numbers, which need the full step counts.
"""
import importlib.util
import unittest

HAVE_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAVE_TORCH, "PyTorch not installed: optional experiments skipped")
class TorchExperiments(unittest.TestCase):
    def test_pointer_chasing_runs_and_reports_extrapolation(self):
        import torch_looped_task
        result = torch_looped_task.main(["--steps", "5", "--batch", "8", "--d", "16", "--heads", "2", "--threads", "1"])
        looped = result["models"]["looped_1_block"]
        self.assertEqual(sorted(looped["accuracy_by_hops"]), list(range(1, 9)))
        self.assertLess(looped["parameters"], result["models"]["stack_4_blocks"]["parameters"])

    def test_filter_runs_and_scores_against_kalman(self):
        import torch_looped_filter
        result = torch_looped_filter.main(["--steps", "3", "--batch", "8", "--d", "16", "--heads", "2",
                                           "--steps-per-seq", "8", "--threads", "1"])
        self.assertEqual(len(result["kalman_mse_by_position"]), 8)
        self.assertGreater(result["last_observation_ratio"], 1.0)        # the informed filter beats naive prediction
        for model in result["models"].values():
            self.assertGreater(model["mse_ratio_overall"], 0.0)


if __name__ == "__main__":
    unittest.main()
