"""真实 checkpoint 保存/恢复选课状态，以及 PPO 截断 bootstrap 的边界。"""

import importlib.util
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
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
                                   sampler=CURRICULUM.LearningProgressSampler(2, "cpu"),
                                   ppo_updates=4, teacher_updates=2)

    def training_state_dict():
        return {
            "ppo_updates": instance.alg.ppo_updates,
            "teacher_updates": instance.alg.teacher_updates,
            "teacher_optimizer_state_dict": None,
        }

    def load_training_state_dict(state, load_optimizer=True):
        instance.alg.ppo_updates = state["ppo_updates"]
        instance.alg.teacher_updates = state["teacher_updates"]

    def reset_training_state():
        instance.alg.ppo_updates = instance.alg.teacher_updates = 0

    instance.alg.training_state_dict = training_state_dict
    instance.alg.load_training_state_dict = load_training_state_dict
    instance.alg.reset_training_state = reset_training_state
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


def test_checkpoint_restores_optimizer_counters_and_random_streams(tmp_path):
    original = runner()
    original.tot_timesteps = 123456
    original.tot_time = 12.5
    original.alg.network = original.alg.policy
    loss = original.alg.network(torch.ones(3, 2)).square().mean()
    loss.backward()
    original.alg.optimizer.step()
    original.alg.optimizer.param_groups[0]["lr"] = .000123
    path = str(tmp_path / "model.pt")
    original.save(path)
    expected = (random.random(), np.random.rand(), torch.rand(7))
    restored = runner()
    restored.load(path)
    actual = (random.random(), np.random.rand(), torch.rand(7))
    assert expected[:2] == actual[:2]
    torch.testing.assert_close(expected[2], actual[2], rtol=0, atol=0)
    assert restored.tot_timesteps == 123456 and restored.tot_time == 12.5
    assert restored.alg.learning_rate == .000123
    for left, right in zip(original.alg.optimizer.state.values(), restored.alg.optimizer.state.values()):
        for key in left:
            torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)


def test_interrupted_save_cannot_destroy_previous_checkpoint(tmp_path):
    original = runner()
    path = str(tmp_path / "model.pt")
    original.save(path)
    previous = Path(path).read_bytes()

    def interrupted(_value, target):
        Path(target).write_bytes(b"partial checkpoint")
        raise OSError("simulated interrupted write")

    with patch.object(POLICY.torch, "save", interrupted), pytest.raises(OSError, match="interrupted"):
        original.save(path)
    assert Path(path).read_bytes() == previous
    assert not list(tmp_path.glob(".checkpoint-*"))
    restored = runner()
    restored.load(path)
    torch.testing.assert_close(restored.alg.policy.weight, original.alg.policy.weight)


def test_invalid_curriculum_state_is_rejected_before_tensor_mutation():
    sampler = CURRICULUM.LearningProgressSampler(2, "cpu")
    for key, value in (("probabilities", torch.tensor([float("nan"), .5])),
                       ("probabilities", torch.tensor([.1, .2])),
                       ("pending_count", torch.tensor([-1, 0]))):
        state = sampler.state_dict()
        state[key] = value
        with pytest.raises(ValueError, match="存档选课"):
            sampler.load_state_dict(state)
        assert not sampler.seen.any()
        torch.testing.assert_close(sampler.probabilities, torch.tensor([.5, .5]))


def test_resumed_next_ppo_update_matches_uninterrupted_update_on_the_same_batch(tmp_path):
    spec = importlib.util.spec_from_file_location("ppo_update_fixture", PATH.parents[1] / "tests/test_ppo_update.py")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    original = runner()
    original.alg, obs = fixture.algorithm()
    original.alg.sampler = None
    fixture.populate(original.alg, obs)
    original.alg.update()
    checkpoint = str(tmp_path / "model.pt")
    original.save(checkpoint)
    fixture.populate(original.alg, obs)
    expected_losses = original.alg.update()
    expected = {key: value.clone() for key, value in original.alg.policy.state_dict().items()}
    restored = runner()
    restored.alg, restored_obs = fixture.algorithm()
    restored.alg.sampler = None
    restored.load(checkpoint)
    fixture.populate(restored.alg, restored_obs)
    actual_losses = restored.alg.update()
    assert expected_losses == actual_losses
    for key, value in expected.items():
        torch.testing.assert_close(restored.alg.policy.state_dict()[key], value, atol=0, rtol=0)


def test_learning_rate_setter_rejects_non_finite_and_can_leave_floor():
    algorithm = object.__new__(POLICY.PipelinePPO)
    algorithm.max_learning_rate = 1e-3
    algorithm._learning_rate = 1e-5
    with pytest.raises(ValueError, match="学习率必须"):
        algorithm.learning_rate = float("nan")
    algorithm.learning_rate = 7.5e-4
    assert algorithm.learning_rate == 7.5e-4
