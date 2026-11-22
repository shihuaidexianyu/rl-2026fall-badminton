"""Pure-torch regression tests for Stage 1/2 resume and Actor-only transfer contracts."""

from __future__ import annotations

import math

import torch
from badmintonlab_game.be2e.checkpoint_transfer import apply_resume_std_override, load_actor_transfer
from badmintonlab_game.be2e.network import Be2eActorCritic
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
