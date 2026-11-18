"""TerminalBootstrapPPO must bootstrap time-outs with V(terminal obs), not V(s_t)."""

import pytest
import torch

pytest.importorskip("rsl_rl")
from badmintonlab_game.skill.ppo import TerminalBootstrapPPO  # noqa: E402
from rsl_rl.modules import ActorCritic  # noqa: E402
from tensordict import TensorDict  # noqa: E402


def build(n=4):
    obs = TensorDict({"policy": torch.zeros(n, 5), "critic": torch.zeros(n, 6)}, batch_size=[n])
    policy = ActorCritic(
        obs, {"policy": ["policy"], "critic": ["critic"]}, 2, actor_hidden_dims=[8], critic_hidden_dims=[8]
    )
    alg = TerminalBootstrapPPO(policy, num_learning_epochs=1, num_mini_batches=1, gamma=0.9)
    alg.init_storage("rl", n, 3, obs, [2])
    return alg, obs


def test_timeout_bootstrap_uses_terminal_obs():
    alg, obs = build()
    # make V(o) = sum(critic obs) so the expected bootstrap is exact
    alg.policy.evaluate = lambda o, **_: o["critic"].sum(-1, keepdim=True)
    alg.act(obs)
    terminal = {"policy": torch.zeros(4, 5), "critic": torch.full((4, 6), 1.0)}
    rewards = torch.ones(4)
    dones = torch.tensor([0, 1, 1, 0])
    time_outs = torch.tensor([False, True, False, False])
    alg.process_env_step(obs, rewards, dones, {"time_outs": time_outs, "terminal_obs": terminal})
    stored = alg.storage.rewards[0].squeeze(-1)
    # env 1 timed out: r + gamma * V(terminal) = 1 + 0.9 * 6; the terminated env 2 gets no bootstrap
    assert stored.tolist() == pytest.approx([1.0, 1.0 + 0.9 * 6.0, 1.0, 1.0])


def test_clipped_actor_critic_bounds_normalised_inputs():
    from badmintonlab_game.skill.network import POLICY_KWARGS
    from badmintonlab_game.skill.ppo import OBS_CLIP, ClippedActorCritic

    obs = TensorDict({"policy": torch.zeros(4, 5), "critic": torch.zeros(4, 6)}, batch_size=[4])
    policy = ClippedActorCritic(obs, {"policy": ["policy"], "critic": ["critic"]}, 2, **POLICY_KWARGS)
    policy.actor_obs_normalizer.update(torch.zeros(64, 5))  # constant field -> std ~ 0
    seen = []
    policy.actor.register_forward_hook(lambda m, i, o: seen.append(i[0].abs().max().item()))
    far = TensorDict({"policy": torch.full((4, 5), 1e3), "critic": torch.zeros(4, 6)}, batch_size=[4])
    policy.act_inference(far)
    policy.act(far)
    assert max(seen) <= OBS_CLIP + 1e-6
