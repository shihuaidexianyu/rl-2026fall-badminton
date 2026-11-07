"""迁移须保留所约定虚拟来球下的策略输出，并保留新价值网络。"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


transfer = load("strike_transfer", "scripts/rsl_rl/strike_transfer.py").transfer_policy
curriculum = load(
    "strike_curriculum",
    "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/strike_curriculum.py",
)


class Normalizer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("_mean", torch.randn(1, dim))
        self.register_buffer("_std", 0.5 + torch.rand(1, dim))
        self.register_buffer("_var", self._std.square())
        self.register_buffer("count", torch.tensor(100))


class Policy(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(dim, 16), nn.ELU(), nn.Linear(16, 23))
        self.critic = nn.Linear(dim, 1)
        self.log_std = nn.Parameter(torch.zeros(23))
        self.actor_obs_normalizer = Normalizer(dim)

    def forward(self, obs):
        n = self.actor_obs_normalizer
        return self.actor((obs - n._mean) / (n._std + 0.01))


class StrikeTransferTest(unittest.TestCase):
    def test_equivalent_policy_and_unchanged_critic(self):
        torch.manual_seed(1)
        old, new = Policy(189), Policy(202)
        critic = new.critic.weight.detach().clone()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.pt"
            torch.save({"model_state_dict": old.state_dict()}, path)
            before = path.read_bytes()
            transfer(new, path)
            self.assertEqual(before, path.read_bytes())
        obs = torch.randn(32, 189)
        obs[:, 186], obs[:, 187] = -3.0, 0.0
        obs[:, 188] = obs[:, 185] + 0.23
        mapped = torch.randn(32, 202)
        mapped[:, :183] = obs[:, :183]
        mapped[:, 194], mapped[:, 195], mapped[:, 197] = obs[:, 183], obs[:, 184], obs[:, 185]
        torch.testing.assert_close(new(mapped), old(obs), atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(new.critic.weight, critic)

    def test_reject_wrong_interface(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.pt"
            torch.save({"model_state_dict": Policy(188).state_dict()}, path)
            with self.assertRaises(ValueError):
                transfer(Policy(202), path)

    def test_gate_checks_old_task_and_falls(self):
        metrics = dict(task_success_rate=0.9, fall_rate=0.0, old_success_rate=0.95, invalid_initial_rate=0.0)
        self.assertTrue(curriculum.passes(1, metrics))
        self.assertFalse(curriculum.passes(1, {**metrics, "old_success_rate": 0.5}))
        self.assertFalse(curriculum.passes(1, {**metrics, "fall_rate": 0.1}))


if __name__ == "__main__":
    unittest.main()
