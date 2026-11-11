"""真实 checkpoint 保存/恢复选课状态，以及 PPO 截断 bootstrap 的边界。"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

PATH = Path(__file__).resolve().parents[1] / "code/policy.py"
SPEC = importlib.util.spec_from_file_location("pipeline_policy", PATH)
POLICY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(POLICY)
SPEC = importlib.util.spec_from_file_location("pipeline_sampler", PATH.with_name("curriculum.py"))
CURRICULUM = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CURRICULUM)


class Network(torch.nn.Linear):
    def load_state_dict(self, *args, **kwargs):
        super().load_state_dict(*args, **kwargs)
        return True


def runner():
    instance = object.__new__(POLICY.PipelineRunner)
    network = Network(2, 1)
    instance.alg = SimpleNamespace(policy=network, optimizer=torch.optim.Adam(network.parameters()),
                                   sampler=CURRICULUM.LearningProgressSampler(2, "cpu"))
    instance.current_learning_iteration = 4
    instance.logger_type = "tensorboard"
    instance.disable_logs = True
    return instance


def test_runner_checkpoint_restores_sampler_and_network(tmp_path):
    original = runner()
    original.alg.sampler.update(torch.zeros(64, dtype=torch.long), torch.zeros(64))
    original.alg.sampler.advance()
    original.alg.sampler.update(torch.zeros(64, dtype=torch.long), torch.ones(64))
    original.alg.sampler.advance()
    original.alg.sampler.update(torch.ones(10, dtype=torch.long), torch.ones(10))
    checkpoint = str(tmp_path / "model_4.pt")
    original.save(checkpoint)
    restored = runner()
    restored.load(checkpoint)
    assert restored.current_learning_iteration == 4
    for key, expected in original.alg.sampler.state_dict().items():
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(restored.alg.sampler.state_dict()[key], expected)
    torch.testing.assert_close(original.alg.policy.weight, restored.alg.policy.weight)
    reset = runner()
    reset.load(checkpoint, reset_curriculum=True)
    assert not reset.alg.sampler.seen.any()


def test_terminal_bootstrap_uses_only_reset_before_timeout_observation():
    algorithm = object.__new__(POLICY.PipelinePPO)
    algorithm.gamma = .9
    algorithm.policy = SimpleNamespace(evaluate=lambda obs: obs["critic"][:, :1] * 2)
    rewards = torch.tensor([1., 1., 1.])
    extras = {"time_outs": torch.tensor([True, False, False]), "terminal_ids": torch.tensor([0]),
              "terminal_obs": {"critic": torch.tensor([[5.]])}}
    with patch.object(POLICY.PPO, "process_env_step") as parent:
        algorithm.process_env_step(None, rewards, torch.tensor([1, 1, 0]), extras)
        actual = parent.call_args.args
        torch.testing.assert_close(actual[1], torch.tensor([10., 1., 1.]))
        assert "time_outs" not in actual[3]  # 父类不能再重复 bootstrap
    torch.testing.assert_close(rewards, torch.ones(3))
    assert "time_outs" in extras
    finite_horizon = {key: value for key, value in extras.items() if key != "time_outs"}
    with patch.object(POLICY.PPO, "process_env_step") as parent:
        algorithm.process_env_step(None, rewards, torch.tensor([1, 1, 0]), finite_horizon)
        torch.testing.assert_close(parent.call_args.args[1], rewards)
