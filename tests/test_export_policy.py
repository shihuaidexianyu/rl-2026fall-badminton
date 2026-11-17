"""CPU reconstruction checks for 103/109 checkpoints and archived planner provenance."""

import json

import torch
import yaml
from export_policy import (
    build,
    gaussian_kl_reference_to_current,
    generate_indexed_action_noise,
    load,
    reference_inputs,
    write_player_cfg,
)
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict


def test_asymmetric_checkpoint_reconstructs_and_exports_actor_only(tmp_path):
    run = tmp_path / "run"
    params = run / "params"
    params.mkdir(parents=True)
    policy_cfg = {
        "init_noise_std": 0.35,
        "noise_std_type": "log",
        "actor_hidden_dims": [32],
        "critic_hidden_dims": [32],
        "activation": "elu",
        "actor_obs_normalization": True,
        "critic_obs_normalization": True,
    }
    (params / "agent.yaml").write_text(yaml.safe_dump({"policy": policy_cfg}))
    layout = {
        "full_dim": 103,
        "columns": list(range(103)),
        "command_mode": "racket",
        "actor_dim": 103,
        "critic_dim": 109,
    }
    (params / "obs_layout.json").write_text(json.dumps(layout))
    observations = TensorDict({"policy": torch.zeros(1, 103), "privileged": torch.zeros(1, 6)}, batch_size=[1])
    policy = ActorCritic(
        observations,
        {"policy": ["policy"], "critic": ["policy", "privileged"]},
        23,
        **policy_cfg,
    )
    policy.update_normalization(
        TensorDict({"policy": torch.randn(8, 103), "privileged": torch.randn(8, 6)}, batch_size=[8])
    )
    checkpoint = run / "model_0.pt"
    torch.save({"model_state_dict": policy.state_dict(), "iter": 0}, checkpoint)

    restored, restored_layout, iteration = load(checkpoint)
    assert iteration == 0
    assert restored.actor[0].in_features == 103
    assert restored.critic[0].in_features == 109
    module = build(restored, restored_layout).eval()
    inputs = reference_inputs(restored, restored_layout)
    with torch.inference_mode():
        actual = module(inputs)
        expected = restored.act_inference(TensorDict({"policy": inputs}, batch_size=[len(inputs)]))
    assert actual.shape == (len(inputs), 23)
    assert torch.isfinite(actual).all()
    assert torch.allclose(actual, expected, atol=1e-6)

    archived = params / "command_player_cfg.py"
    archived.write_text('# archived planner sentinel\nCOMMAND_MODE = "racket"\n')
    target = run / "policy_player_cfg.py"
    assert write_player_cfg(restored_layout, target, params) == "racket"
    assert "archived planner sentinel" in target.read_text()


def test_gaussian_kl_has_direction_and_sums_action_dimensions():
    reference_mean = torch.zeros(2, 3)
    reference_std = torch.ones(2, 3)
    current_mean = torch.ones(2, 3)
    current_std = torch.full((2, 3), 2.0)
    actual = gaussian_kl_reference_to_current(reference_mean, reference_std, current_mean, current_std)
    expected_per_dimension = torch.log(torch.tensor(2.0)) + 2.0 / 8.0 - 0.5
    assert torch.allclose(actual, 3 * expected_per_dimension.expand(2))
    assert torch.allclose(
        gaussian_kl_reference_to_current(current_mean, current_std, current_mean, current_std),
        torch.zeros(2),
    )


def test_indexed_action_noise_is_repeatable_and_does_not_change_global_rng():
    torch.manual_seed(123)
    before = torch.random.get_rng_state()
    first = generate_indexed_action_noise(4, 5, 23, 1007)
    after = torch.random.get_rng_state()
    second = generate_indexed_action_noise(4, 5, 23, 1007)
    assert first.shape == (4, 5, 23)
    assert torch.equal(first, second)
    assert torch.equal(before, after)
