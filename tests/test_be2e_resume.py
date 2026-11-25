"""Pure-torch regression tests for Stage 1/2 resume and Actor-only transfer contracts."""

from __future__ import annotations

import math

import pytest
import torch
from badmintonlab_game.be2e.checkpoint_transfer import (
    SKILL_LADDER_STATE_KEY,
    apply_resume_std_override,
    load_actor_transfer,
    save_low_level_checkpoint,
)
from badmintonlab_game.be2e.network import Be2eActorCritic
from badmintonlab_game.be2e.ppo import Be2ePPO, SplitOptimizer
from badmintonlab_game.be2e.skill_ladder import PerEnvSkillLadder
from tensordict import TensorDict


def _policy() -> Be2eActorCritic:
    obs = TensorDict({"policy": torch.zeros(2, 4), "critic": torch.zeros(2, 6)}, batch_size=[2])
    return Be2eActorCritic(
        obs=obs,
        obs_groups={"policy": ["policy"], "critic": ["critic"]},
        num_actions=2,
        actor_hidden_dims=(8,),
        critic_hidden_dims=(8,),
        init_std_per_joint=[0.2, 0.2],
        min_std_per_joint=[0.05, 0.05],
        max_std_per_joint=[0.8, 0.8],
    )


def test_actor_transfer_uses_new_profile_unless_std_inheritance_is_explicit():
    source = _policy()
    with torch.no_grad():
        source.actor[-1].weight.fill_(0.125)
        source.actor[-1].bias.fill_(0.25)
        source.critic[-1].weight.fill_(0.75)
        source.log_std.copy_(torch.tensor([0.15, 0.22]).log())
    source_state = source.state_dict()

    for inherit, expected_std in ((False, [0.30, 0.35]), (True, [0.15, 0.22])):
        target = _policy()
        with torch.no_grad():
            target.critic[-1].weight.fill_(-0.5)
        critic_before = target.critic.state_dict()
        load_actor_transfer(
            target,
            source_state,
            init_std=[0.30, 0.35],
            min_std=[0.10, 0.10],
            max_std=[0.40, 0.40],
            inherit_log_std=inherit,
        )
        assert torch.allclose(target.actor[-1].weight, source.actor[-1].weight)
        assert torch.allclose(target.actor[-1].bias, source.actor[-1].bias)
        assert torch.allclose(target.log_std.exp(), torch.tensor(expected_std), atol=1e-6)
        assert torch.allclose(target.min_log_std.exp(), torch.tensor([0.10, 0.10]))
        assert torch.allclose(target.max_log_std.exp(), torch.tensor([0.40, 0.40]))
        for key, value in target.critic.state_dict().items():
            assert torch.equal(value, critic_before[key]), f"transfer changed fresh Critic parameter {key}"


def test_resume_inherits_persisted_bounds_and_explicit_override_retains_learned_std():
    source = _policy()
    source.set_std_bounds([0.2, 0.2], [0.08, 0.08], [0.45, 0.45], reset_log_std=False)
    with torch.no_grad():
        source.log_std.copy_(torch.tensor([0.17, 0.60]).log())
    source.clamp_log_std_()

    resumed = _policy()
    resumed.load_state_dict(source.state_dict())
    learned_std = resumed.log_std.clone()
    apply_resume_std_override(
        resumed,
        init_std=[0.25, 0.25],
        min_std=[0.12, 0.12],
        max_std=[0.20, 0.20],
        override=False,
    )
    assert torch.equal(resumed.log_std, learned_std)
    assert torch.allclose(resumed.max_log_std.exp(), torch.tensor([0.45, 0.45]))

    apply_resume_std_override(
        resumed,
        init_std=[0.25, 0.25],
        min_std=[0.12, 0.12],
        max_std=[0.20, 0.20],
        override=True,
    )
    # The in-range learned value is retained, not reset to init_std=0.25; only the old cap excess is clipped.
    assert math.isclose(resumed.log_std.exp()[0].item(), 0.17, abs_tol=1e-6)
    assert math.isclose(resumed.log_std.exp()[1].item(), 0.20, abs_tol=1e-6)
    assert torch.allclose(resumed.min_log_std.exp(), torch.tensor([0.12, 0.12]))
    assert torch.allclose(resumed.max_log_std.exp(), torch.tensor([0.20, 0.20]))


def _ppo() -> Be2ePPO:
    return Be2ePPO(
        policy=_policy(),
        num_learning_epochs=1,
        num_mini_batches=1,
        learning_rate=4.0e-4,
        critic_learning_rate=2.0e-4,
        min_actor_lr=1.0e-5,
        max_actor_lr=6.0e-4,
        actor_warmup_iterations=3,
        device="cpu",
    )


def test_split_optimizer_restores_bounded_warmup_target_and_legacy_meta():
    actor_param = torch.nn.Parameter(torch.tensor(1.0))
    critic_param = torch.nn.Parameter(torch.tensor(2.0))
    saved = SplitOptimizer(
        torch.optim.Adam([actor_param], lr=8.0e-4),
        torch.optim.Adam([critic_param], lr=2.0e-4),
        actor_max_lr=3.0e-4,
        actor_warmup_iterations=4,
    )
    saved.meta.update(unfrozen=True, unfrozen_iters=1, actor_target_lr=8.0e-4, actor_lr=2.0e-4)
    state = saved.state_dict()

    restored = SplitOptimizer(
        torch.optim.Adam([torch.nn.Parameter(torch.tensor(1.0))], lr=1.0e-4),
        torch.optim.Adam([torch.nn.Parameter(torch.tensor(2.0))], lr=1.0e-4),
        actor_max_lr=3.0e-4,
        actor_warmup_iterations=4,
    )
    restored.load_state_dict(state)
    assert math.isclose(restored.meta["actor_target_lr"], 3.0e-4)
    assert math.isclose(restored.meta["actor_lr"], 1.5e-4)  # target * (1 + 1) / 4
    assert all(math.isclose(group["lr"], 1.5e-4) for group in restored.actor.param_groups)
    assert all(math.isclose(group["lr"], 2.0e-4) for group in restored.critic.param_groups)

    legacy = {key: value for key, value in state.items() if key != "meta"}
    legacy["meta"] = {"unfrozen": True, "unfrozen_iters": 4, "actor_lr": 9.0e-4}
    restored.load_state_dict(legacy)
    assert math.isclose(restored.meta["actor_target_lr"], 3.0e-4)
    assert math.isclose(restored.meta["actor_lr"], 3.0e-4)
    assert all(math.isclose(group["lr"], 3.0e-4) for group in restored.actor.param_groups)


def test_save_load_preserves_the_next_ppo_update():
    continuous = _ppo()
    continuous.optimizer.meta.update(unfrozen=True, unfrozen_iters=1, actor_target_lr=2.4e-4, actor_lr=6.0e-5)
    resumed = _ppo()
    resumed.policy.load_state_dict(continuous.policy.state_dict())
    resumed.optimizer.load_state_dict(continuous.optimizer.state_dict())
    assert math.isclose(resumed.optimizer.meta["actor_target_lr"], 2.4e-4)
    assert math.isclose(resumed.optimizer.meta["actor_lr"], 1.6e-4)  # warmup step 2/3

    obs = TensorDict(
        {
            "policy": torch.tensor([[0.1, -0.2, 0.3, 0.4], [0.5, 0.2, -0.1, -0.3]]),
            "critic": torch.tensor([[0.2, 0.0, -0.1, 0.4, 0.3, -0.2], [-0.3, 0.5, 0.1, 0.2, -0.4, 0.0]]),
        },
        batch_size=[2],
    )

    def one_update(ppo: Be2ePPO) -> dict[str, float]:
        ppo.init_storage("rl", 2, 2, obs, (2,))
        torch.manual_seed(31)
        for step in range(2):
            ppo.act(obs)
            rewards = torch.tensor([0.5 + step, -0.25 + step])
            ppo.process_env_step(obs, rewards, torch.zeros(2), {})
        ppo.compute_returns(obs)
        torch.manual_seed(44)
        return ppo.update()

    continuous_metrics = one_update(continuous)
    resumed_metrics = one_update(resumed)
    assert math.isclose(continuous_metrics["actor_lr"], resumed_metrics["actor_lr"], abs_tol=1e-12)
    assert math.isclose(continuous_metrics["value_function"], resumed_metrics["value_function"], abs_tol=1e-8)
    assert math.isclose(continuous_metrics["surrogate"], resumed_metrics["surrogate"], abs_tol=1e-8)
    for (name, expected), (_, actual) in zip(
        continuous.policy.state_dict().items(), resumed.policy.state_dict().items()
    ):
        assert torch.allclose(expected, actual, atol=1e-7), name


def test_kl_early_stop_resets_actor_momentum_and_keeps_second_moment():
    ppo = Be2ePPO(
        policy=_policy(),
        num_learning_epochs=2,
        num_mini_batches=2,
        learning_rate=4.0e-4,
        max_kl=0.0,  # disabled for the first update so Adam builds a non-zero first moment
        device="cpu",
    )
    num_envs = 4
    torch.manual_seed(7)
    obs = TensorDict({"policy": torch.randn(num_envs, 4), "critic": torch.randn(num_envs, 6)}, batch_size=[num_envs])
    ppo.init_storage("rl", num_envs, 2, obs, (2,))

    def one_update() -> dict[str, float]:
        for step in range(2):
            ppo.act(obs)
            ppo.process_env_step(obs, torch.tensor([1.0, -0.5, 0.25, 2.0]) * (step + 1), torch.zeros(num_envs), {})
        ppo.compute_returns(obs)
        return ppo.update()

    def actor_moments() -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [(s["exp_avg"].clone(), s["exp_avg_sq"].clone()) for s in ppo.actor_optimizer.state.values()]

    assert one_update()["kl_early_stop"] == 0.0
    assert any(m.abs().sum() > 0 for m, _ in actor_moments())

    ppo.max_kl = 1.0e-9  # the first actor step of the next update always overshoots this
    metrics = one_update()
    assert metrics["kl_early_stop"] == 1.0
    assert ppo.last_update_metrics["actor_update_batches"] >= 1.0
    moments = actor_moments()
    assert all(torch.count_nonzero(m) == 0 for m, _ in moments)
    assert all(v.abs().sum() > 0 for _, v in moments)


def test_be2e_ppo_cfg_leaves_room_below_the_kl_target_lr():
    agents = pytest.importorskip("badmintonlab_game.tasks.direct.t1_be2e.agents")

    # full_v4's 1 ms polish sat at a 1e-5 floor for 200 iterations, so the adaptive KL schedule could not back off.
    for cfg in (agents.Be2ePPOAlgorithmCfg(), agents.Be2eHitPPOAlgorithmCfg()):
        assert cfg.min_actor_lr <= 1.0e-6 < cfg.learning_rate


def test_skill_ladder_checkpoint_restores_levels_and_requires_explicit_resize(tmp_path):
    ladder = PerEnvSkillLadder(3, "cpu", init_level=0)
    ladder.level.copy_(torch.tensor([1, 3, 4]))
    ladder.fail_streak.copy_(torch.tensor([0, 2, 1]))
    ladder.catastrophic_failures.copy_(torch.tensor([1, 0, 3]))
    ladder.ep_level.copy_(torch.tensor([0, 1, 2]))
    ladder.is_replay.fill_(True)
    state = ladder.state_dict()

    model = tmp_path / "model_12.pt"

    def save_model(path: str) -> None:
        torch.save({"iter": 12, "model_state_dict": {}}, path)

    save_low_level_checkpoint(str(model), save_model, state)
    payload = torch.load(model, map_location="cpu", weights_only=False)
    restored = PerEnvSkillLadder(3, "cpu", init_level=0)
    assert restored.load_state_dict(payload[SKILL_LADDER_STATE_KEY])
    assert restored.level.tolist() == [1, 3, 4]
    assert restored.fail_streak.tolist() == [0, 2, 1]
    assert restored.catastrophic_failures.tolist() == [1, 0, 3]
    assert restored.ep_level.tolist() == [1, 3, 4]  # new physical episodes start at restored mastery
    assert not restored.is_replay.any()

    resized = PerEnvSkillLadder(2, "cpu", init_level=0)
    with pytest.raises(ValueError, match="reset_curriculum_on_resize"):
        resized.load_state_dict(state)
    assert not resized.load_state_dict(state, allow_resize=True, resize_init_level=2)
    assert resized.level.tolist() == [2, 2]
    assert resized.fail_streak.tolist() == [0, 0]
    assert resized.catastrophic_failures.tolist() == [0, 0]
    assert resized.ep_level.tolist() == [2, 2]
