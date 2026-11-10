"""Checkpoint resume must distinguish same-task continuation from task transfer."""

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

PATH = Path(__file__).resolve().parents[1] / "scripts/rsl_rl/common.py"
SPEC = importlib.util.spec_from_file_location("training_common", PATH)
COMMON = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMMON)


class FakeRunner:
    def __init__(self):
        self.alg = SimpleNamespace(learning_rate=3e-4, optimizer=SimpleNamespace(param_groups=[{"lr": 3e-4}]))
        self.current_learning_iteration = 10
        self.loaded_optimizer = None

    def load(self, checkpoint, load_optimizer=True):
        self.loaded_optimizer = load_optimizer
        if load_optimizer:
            self.alg.optimizer.param_groups[0]["lr"] = 1e-5
        self.current_learning_iteration = 20


class FakeGroundAlgorithm:
    def __init__(self):
        self._learning_rate = 3e-4
        self.optimizer = SimpleNamespace(param_groups=[{"lr": 3e-4}])

    @property
    def learning_rate(self):
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value):
        self._learning_rate = max(1e-5, min(1e-3, float(value)))


class FakeGroundRunner(FakeRunner):
    def __init__(self):
        super().__init__()
        self.alg = FakeGroundAlgorithm()


class ResumeTest(unittest.TestCase):
    def test_playback_load_skips_optimizer(self):
        runner = FakeRunner()

        COMMON.load_weights(runner, "model.pt")

        self.assertFalse(runner.loaded_optimizer)

    def test_task_transfer_resets_adam_and_uses_explicit_rate(self):
        runner = FakeRunner()

        rate = COMMON.load_training_checkpoint(runner, "model.pt", reset_optimizer=True, learning_rate=2e-4)

        self.assertFalse(runner.loaded_optimizer)
        self.assertEqual(rate, 2e-4)
        self.assertEqual(runner.alg.optimizer.param_groups[0]["lr"], 2e-4)
        self.assertEqual(runner.current_learning_iteration, 21)

    def test_task_transfer_uses_configured_rate(self):
        runner = FakeRunner()

        rate = COMMON.load_training_checkpoint(runner, "model.pt", reset_optimizer=True)

        self.assertEqual(rate, 3e-4)
        self.assertFalse(runner.loaded_optimizer)
        self.assertEqual(runner.current_learning_iteration, 21)

    def test_same_task_resume_keeps_checkpoint_optimizer_rate(self):
        runner = FakeRunner()

        rate = COMMON.load_training_checkpoint(runner, "model.pt")

        self.assertTrue(runner.loaded_optimizer)
        self.assertEqual(rate, 1e-5)
        self.assertEqual(runner.alg.learning_rate, 1e-5)
        self.assertEqual(runner.current_learning_iteration, 21)

    def test_learning_rate_must_be_finite_and_positive(self):
        for learning_rate in (0, float("nan"), float("inf"), -float("inf")):
            with self.subTest(learning_rate=learning_rate), self.assertRaises(ValueError):
                COMMON.load_training_checkpoint(FakeRunner(), "model.pt", learning_rate=learning_rate)

    def test_learning_rate_clamp_is_reported_as_an_error(self):
        with self.assertRaisesRegex(ValueError, "超出算法允许范围"):
            COMMON.load_training_checkpoint(FakeGroundRunner(), "model.pt", learning_rate=5e-3)


if __name__ == "__main__":
    unittest.main()
