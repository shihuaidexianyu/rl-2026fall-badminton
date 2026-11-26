"""Pure-torch tests for the split actor (body branch blind to a joint group), its transplant, and masked KL."""

from __future__ import annotations

import pytest
import torch
from badmintonlab_game.be2e import obs_layout as OL
from badmintonlab_game.be2e.actor_transplant import blind_observation, hidden_actor_columns, transplant_split_actor
from badmintonlab_game.be2e.network import (
    Be2eActorCritic,
    SplitActor,
    actor_split_from_state_dict,
    build_actor_from_state_dict,
    build_ln_mlp,
    build_split_actor,
    expand_actor_input_state_dict,
)
from badmintonlab_game.be2e.ppo import Be2ePPO
from badmintonlab_game.be2e.stage4_policy import Stage4HierarchicalPolicy
from badmintonlab_game.be2e.tactical import load_frozen_actor_mlp
from tensordict import TensorDict
from torch import nn

SPLITS = ("right_arm", "upper_body", "upper_body_waist")
HIDDEN = (64, 32)


def _names(idx: list[int]) -> set[str]:
    return {OL.OFFICIAL_T1_JOINT_NAMES[i] for i in idx}


def _randomize(module: nn.Module, seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(0.3 * torch.randn(p.shape, generator=gen))


def _plain_sd(seed: int) -> dict[str, torch.Tensor]:
    mlp = build_ln_mlp(OL.ACTOR_DIM, len(OL.OFFICIAL_T1_JOINT_NAMES), HIDDEN)
    _randomize(mlp, seed)
    return {f"actor.{k}": v for k, v in mlp.state_dict().items()}


def _mlp(sd: dict[str, torch.Tensor]) -> nn.Module:
    mlp = build_ln_mlp(OL.ACTOR_DIM, len(OL.OFFICIAL_T1_JOINT_NAMES), HIDDEN)
    mlp.load_state_dict({k[len("actor.") :]: v for k, v in sd.items()})
    return mlp.eval()


def _policy(actor_split: str | None = None, hidden=HIDDEN) -> Be2eActorCritic:
    n = len(OL.OFFICIAL_T1_JOINT_NAMES)
    obs = TensorDict({"policy": torch.zeros(2, OL.ACTOR_DIM), "critic": torch.zeros(2, 8)}, batch_size=[2])
    return Be2eActorCritic(
        obs=obs,
        obs_groups={"policy": ["policy"], "critic": ["critic"]},
        num_actions=n,
        actor_hidden_dims=hidden,
        critic_hidden_dims=(16,),
        actor_split=actor_split,
    )


def test_split_groups_partition_joints_and_hide_their_inputs():
    expected_hidden = {"right_arm": 37, "upper_body": 79, "upper_body_waist": 86}
    for split in SPLITS:
        body_obs, body_act, upper_act = OL.actor_split_indices(split)
        assert sorted(body_act + upper_act) == list(range(23))
        assert len(hidden_actor_columns(split)) == expected_hidden[split]
        assert len(body_obs) + expected_hidden[split] == OL.ACTOR_DIM
        upper = _names(upper_act)
        assert all("Hip" not in n and "Knee" not in n and "Ankle" not in n for n in upper), split
        assert ("Waist" in upper) == (split == "upper_body_waist")
        # Racket observations are always hidden from the body branch; each hidden upper joint loses all 7 fields.
        for f in OL.RACKET_ACTOR_FIELDS:
            assert set(range(*OL.ACTOR_SLICES[f].indices(OL.ACTOR_DIM))) <= set(hidden_actor_columns(split))
        for f in OL.PER_JOINT_ACTOR_FIELDS:
            start = OL.ACTOR_SLICES[f].start
            assert all(start + j not in body_obs for j in upper_act)
            assert all(start + j in body_obs for j in body_act)
    assert _names(OL.actor_split_indices("right_arm")[2]) == {
        "Right_Shoulder_Pitch",
        "Right_Shoulder_Roll",
        "Right_Elbow_Pitch",
        "Right_Elbow_Yaw",
    }


@pytest.mark.parametrize("split", SPLITS)
def test_body_branch_has_zero_coupling_to_hidden_inputs(split):
    torch.manual_seed(0)
    actor = build_split_actor(split, HIDDEN)
    _randomize(actor, 1)
    _, body_act, upper_act = OL.actor_split_indices(split)
    hidden = torch.tensor(hidden_actor_columns(split))
    obs = torch.randn(64, OL.ACTOR_DIM)
    poked = obs.clone()
    poked[:, hidden] += 5.0 * torch.randn(64, len(hidden))
    with torch.no_grad():
        a, b = actor(obs), actor(poked)
    assert torch.equal(a[:, body_act], b[:, body_act])
    assert (a[:, upper_act] - b[:, upper_act]).abs().max() > 1e-3
    obs.requires_grad_(True)
    actor(obs)[:, body_act].sum().backward()
    assert torch.count_nonzero(obs.grad[:, hidden]) == 0


@pytest.mark.parametrize("split", SPLITS)
def test_transplant_equals_arm_blind_body_and_upper_source(split):
    body_sd, upper_sd = _plain_sd(11), _plain_sd(12)
    mean = torch.randn(OL.ACTOR_DIM)
    actor_sd = transplant_split_actor(body_sd, upper_sd, split, mean)
    assert actor_split_from_state_dict(actor_sd) == split
    actor = build_split_actor(split, HIDDEN)
    actor.load_state_dict({k[len("actor.") :]: v for k, v in actor_sd.items()}, strict=True)
    actor.eval()
    _, body_act, upper_act = OL.actor_split_indices(split)
    obs = mean + torch.randn(256, OL.ACTOR_DIM)
    with torch.no_grad():
        out = actor(obs)
        blind = _mlp(body_sd)(blind_observation(obs, split, mean))
        full = _mlp(upper_sd)(obs)
    torch.testing.assert_close(out[:, body_act], blind[:, body_act], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(out[:, upper_act], full[:, upper_act], atol=1e-6, rtol=1e-6)


def test_transplant_rejects_mismatched_or_split_sources():
    with pytest.raises(ValueError):
        transplant_split_actor(_plain_sd(1), _plain_sd(2), "right_arm", torch.zeros(10))
    split_sd = transplant_split_actor(_plain_sd(1), _plain_sd(2), "right_arm", torch.zeros(OL.ACTOR_DIM))
    with pytest.raises(ValueError):
        transplant_split_actor(split_sd, _plain_sd(2), "right_arm", torch.zeros(OL.ACTOR_DIM))


def test_legacy_plain_and_split_actors_expand_req_stroke_with_zero_weights(tmp_path):
    old_plain = build_ln_mlp(OL.ACTOR_DIM - 1, 23, HIDDEN)
    plain_path = tmp_path / "legacy_plain.pt"
    torch.save({"model_state_dict": {f"actor.{k}": v for k, v in old_plain.state_dict().items()}}, plain_path)
    frozen = load_frozen_actor_mlp(str(plain_path), "cpu", expected_in_dim=OL.ACTOR_DIM, expected_out_dim=23)
    old_obs = torch.randn(16, OL.ACTOR_DIM - 1)
    new_obs = torch.cat((old_obs, torch.zeros((16, 1))), dim=-1)
    with torch.no_grad():
        torch.testing.assert_close(frozen(new_obs), old_plain(old_obs))

    body_obs, body_act, upper_act = OL.actor_split_indices("right_arm")
    legacy_body_obs = body_obs[:-1]
    old_split = SplitActor(
        legacy_body_obs,
        body_act,
        upper_act,
        HIDDEN,
        in_dim=OL.ACTOR_DIM - 1,
    )
    _randomize(old_split, 21)
    upgraded_sd = expand_actor_input_state_dict(old_split.state_dict())
    upgraded_split = build_actor_from_state_dict(upgraded_sd)
    upgraded_split.load_state_dict(upgraded_sd, strict=True)
    old_obs = torch.randn(32, OL.ACTOR_DIM - 1)
    new_obs = torch.cat((old_obs, torch.zeros((32, 1))), dim=-1)
    with torch.no_grad():
        torch.testing.assert_close(upgraded_split(new_obs), old_split(old_obs))


def test_split_actor_scripts_inside_stage4_policy(tmp_path):
    actor = build_split_actor("upper_body", HIDDEN)
    _randomize(actor, 3)
    with torch.no_grad():
        for branch in (actor.body, actor.upper):
            branch[-1].weight.mul_(0.01)
    high = nn.Sequential(nn.Linear(OL.HL_DIM, OL.HL_ACT_DIM))
    with torch.no_grad():
        high[0].weight.mul_(0.01)
    eager = Stage4HierarchicalPolicy(
        actor.eval(),
        high.eval(),
        default_q=torch.linspace(-0.2, 0.2, 23),
        official_scale=torch.linspace(0.3, 0.8, 23),
        target_lower=torch.full((23,), -1.5),
        target_upper=torch.full((23,), 1.5),
    ).eval()
    path = tmp_path / "stage4_split.pt"
    torch.jit.script(eager).save(str(path))
    loaded = torch.jit.load(str(path)).eval()
    fresh = Stage4HierarchicalPolicy(
        actor.eval(),
        high.eval(),
        default_q=torch.linspace(-0.2, 0.2, 23),
        official_scale=torch.linspace(0.3, 0.8, 23),
        target_lower=torch.full((23,), -1.5),
        target_upper=torch.full((23,), 1.5),
    ).eval()
    raw = torch.zeros(2, 116)
    raw[:, 7] = 1.0
    raw[:, 11:14] = torch.tensor([0.0, 0.0, -1.0])
    raw[:, 92] = 1.0
    raw[:, 102] = 1.0
    raw[:, 106:109] = torch.tensor([0.0, 0.0, -1.0])
    raw[:, 115] = 1.0
    with torch.inference_mode():
        expected, actual = fresh(raw), loaded(raw)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    assert actual.shape == (2, 23) and torch.isfinite(actual).all()


def test_policy_load_rebuilds_actor_for_a_split_checkpoint_and_back():
    source = _policy("upper_body")
    _randomize(source.actor, 5)
    plain = _policy()
    plain.load_state_dict(source.state_dict())
    assert plain.actor_split == "upper_body" and isinstance(plain.actor, SplitActor)
    obs = torch.randn(8, OL.ACTOR_DIM)
    with torch.no_grad():
        torch.testing.assert_close(plain.actor(obs), source.actor(obs))
    back = _policy("right_arm")
    back.load_state_dict(_policy().state_dict())
    assert back.actor_split is None and not isinstance(back.actor, SplitActor)
    with pytest.raises(RuntimeError):
        _policy(hidden=(32, 32)).load_state_dict(_policy().state_dict())  # width mismatch is not rebuilt


def test_ppo_refuses_an_actor_rebuilt_after_the_optimizer():
    policy = _policy()
    ppo = Be2ePPO(policy=policy, num_learning_epochs=1, num_mini_batches=1, device="cpu")
    policy.load_state_dict(_policy("right_arm").state_dict())
    with pytest.raises(RuntimeError, match="actor_split"):
        ppo.update()


def test_frozen_loader_and_column_zeroing_handle_split_actors(tmp_path):
    policy = _policy("upper_body_waist")
    _randomize(policy.actor, 9)
    path = tmp_path / "model_0.pt"
    torch.save({"model_state_dict": policy.state_dict()}, path)
    frozen = load_frozen_actor_mlp(str(path), "cpu", expected_in_dim=OL.ACTOR_DIM, expected_out_dim=23)
    obs = torch.randn(4, OL.ACTOR_DIM)
    with torch.no_grad():
        torch.testing.assert_close(frozen(obs), policy.actor(obs))
    cols = list(range(*OL.ACTOR_SLICES["q_rel"].indices(OL.ACTOR_DIM)))[:5]
    policy.zero_actor_obs_columns(cols)
    probe = obs.clone()
    probe[:, cols] += 3.0
    with torch.no_grad():
        torch.testing.assert_close(policy.actor(probe), policy.actor(obs))
    plain = _policy()
    plain.zero_actor_obs_columns(cols)
    assert torch.count_nonzero(plain.actor[0].weight[:, cols]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA checkpoint loading")
def test_frozen_loader_handles_cuda_split_actor_buffers(tmp_path):
    policy = _policy("upper_body_waist")
    _randomize(policy.actor, 9)
    path = tmp_path / "model_0.pt"
    torch.save({"model_state_dict": policy.state_dict()}, path)

    frozen = load_frozen_actor_mlp(str(path), "cuda:0", expected_in_dim=OL.ACTOR_DIM, expected_out_dim=23)
    obs = torch.randn(4, OL.ACTOR_DIM)
    with torch.no_grad():
        torch.testing.assert_close(frozen(obs.cuda()).cpu(), policy.actor(obs))


def test_masked_kl_ignores_overridden_joints():
    old_mu, mu = torch.zeros(4, 3), torch.tensor([[0.0, 0.0, 5.0]]).expand(4, 3)
    sigma = torch.full((4, 3), 0.2)
    mask = torch.tensor([[1.0, 1.0, 0.0]]).expand(4, 3)
    assert Be2eActorCritic.gaussian_kl(old_mu, sigma, mu, sigma) > 100.0
    assert Be2eActorCritic.gaussian_kl(old_mu, sigma, mu, sigma, mask).item() == pytest.approx(0.0, abs=1e-7)
