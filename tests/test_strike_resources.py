import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "strike_resources", Path(__file__).resolve().parents[1] / "scripts/rsl_rl/strike_resources.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ResourceConfigTest(unittest.TestCase):
    def test_equal_samples_and_minibatches_after_scaling(self):
        with tempfile.TemporaryDirectory() as directory:
            baseline = module.resource_config(directory)
            Path(directory, "resource_profile.json").write_text(
                json.dumps({"num_envs": 32768, "iterations": 250, "cpu_threads": 8})
            )
            scaled = module.resource_config(directory)
            self.assertEqual(baseline["environment_steps"], scaled["environment_steps"])
            self.assertEqual(scaled["minibatch_samples"], 12288)
            self.assertEqual(scaled["minibatches"], 64)
            self.assertEqual(scaled["warmup"], 25)

    def test_reject_silent_budget_increase(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "resource_profile.json").write_text(
                json.dumps({"num_envs": 32768, "iterations": 500, "cpu_threads": 4})
            )
            with self.assertRaises(ValueError):
                module.resource_config(directory)

    def test_recommendation_has_same_batch_update_and_sample_budgets(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = {"num_envs": 32768, "iterations": 250, "cpu_threads": 4}
            Path(directory, "resource_profile.json").write_text(json.dumps(profile))
            optimized = module.resource_config(directory)
            self.assertEqual(optimized["environment_steps"], 16384 * 24 * 500)
            self.assertEqual(optimized["minibatch_samples"], 12288)
            self.assertEqual(optimized["minibatches"], 64)
