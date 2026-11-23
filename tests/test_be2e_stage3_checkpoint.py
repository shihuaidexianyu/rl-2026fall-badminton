"""Stage 3 model/PFSP-pool checkpoint pairing tests (no simulator required)."""

from __future__ import annotations

import os

import pytest
import torch
from badmintonlab_game.be2e.stage3_checkpoint import (
    POOL_STATE_KEY,
    TRAINING_STATE_KEY,
    load_stage3_pool,
    save_stage3_checkpoint,
)
from badmintonlab_game.be2e.stage3_schedule import (
    Stage3UpdateClock,
    capture_training_state,
    prepare_first_rollout,
    scheduled_macro_steps,
)


def _save_model(iteration: int):
    def save(path: str) -> None:
        torch.save({"iter": iteration, "model_state_dict": {"weight": torch.tensor([iteration])}}, path)

    return save


def test_older_model_never_reads_a_newer_shared_pool(tmp_path):
    model7 = tmp_path / "model_7.pt"
    save_stage3_checkpoint(str(model7), _save_model(7), {"tag": "pool-7"})
    os.remove(tmp_path / "pfsp_pool_7.pt")  # the embedded copy remains authoritative without the sidecar

    model9 = tmp_path / "model_9.pt"
    save_stage3_checkpoint(str(model9), _save_model(9), {"tag": "pool-9"})
    torch.save({"tag": "newer-shared-pool"}, tmp_path / "pfsp_pool.pt")

    payload7 = torch.load(model7, map_location="cpu", weights_only=False)
    state, source, warmstart = load_stage3_pool(str(model7), payload7)
    assert state == {"tag": "pool-7"}
    assert source.endswith(POOL_STATE_KEY) and not warmstart

    payload9 = torch.load(model9, map_location="cpu", weights_only=False)
    assert load_stage3_pool(str(model9), payload9)[0] == {"tag": "pool-9"}
    sidecar9 = torch.load(tmp_path / "pfsp_pool_9.pt", map_location="cpu", weights_only=False)
    assert sidecar9 == {"iteration": 9, "pool_state": {"tag": "pool-9"}}


def test_legacy_shared_pool_requires_verified_iteration_or_explicit_warmstart(tmp_path):
    model = tmp_path / "model_3.pt"
    _save_model(3)(str(model))
    shared = tmp_path / "pfsp_pool.pt"
    torch.save({"tag": "unversioned"}, shared)
    payload = torch.load(model, map_location="cpu", weights_only=False)

    with pytest.raises(ValueError, match="legacy_pool_warmstart"):
        load_stage3_pool(str(model), payload)
    state, source, warmstart = load_stage3_pool(str(model), payload, legacy_pool_warmstart=True)
    assert state == {"tag": "unversioned"} and source == str(shared) and warmstart

    torch.save({"iteration": 3, "pool_state": {"tag": "verified-3"}}, shared)
    state, _, warmstart = load_stage3_pool(str(model), payload)
    assert state == {"tag": "verified-3"} and not warmstart


def test_iteration_mismatch_and_failed_publication_are_rejected(tmp_path):
    mismatch = tmp_path / "model_4.pt"
    _save_model(5)(str(mismatch))
    payload = torch.load(mismatch, map_location="cpu", weights_only=False)
    with pytest.raises(ValueError, match="iteration mismatch"):
        load_stage3_pool(str(mismatch), payload)

    unpublished = tmp_path / "model_6.pt"

    def fail_save(path: str) -> None:
        torch.save({"iter": 6}, path)
        raise RuntimeError("simulated writer failure")

    with pytest.raises(RuntimeError, match="simulated writer failure"):
        save_stage3_checkpoint(str(unpublished), fail_save, {"tag": "incomplete"})
    assert not unpublished.exists()
    assert not list(tmp_path.glob(".stage3_*"))


def test_update_clock_tracks_rsl_loop_indices_while_runner_field_lags():
    clock = Stage3UpdateClock(0)
    runner_current = 0
    archived_iterations = []
    for loop_iteration in range(3):
        # alg.update() hook runs here, before OnPolicyRunner assigns current_learning_iteration=it.
        assert clock.complete_update() == loop_iteration
        archived_iterations.append(loop_iteration)
        runner_current = loop_iteration
    assert archived_iterations == [0, 1, 2]
    assert runner_current == 2

    resumed_clock = Stage3UpdateClock(runner_current + 1)
    assert resumed_clock.complete_update() == 3
    assert resumed_clock.next_update_iteration == 4


class _RuntimeVecEnv:
    def __init__(self) -> None:
        self.current_iteration = 0
        self.macro_steps_min = 10
        self.macro_steps_max = 10
        self.obs_refreshes = 0

    def _refresh_hl_obs(self) -> None:
        self.obs_refreshes += 1

    def set_macro_steps_range(self, minimum: int, maximum: int) -> None:
        self.macro_steps_min = max(1, int(minimum))
        self.macro_steps_max = max(self.macro_steps_min, int(maximum))


def _prepare(env: _RuntimeVecEnv, iteration: int, state=None) -> tuple[int, int]:
    return prepare_first_rollout(
        env,
        next_iteration=iteration,
        training_state=state,
        jitter_start_iter=380,
        fine50hz_start_iter=450,
        base_macro_steps=10,
    )


def test_resume_restores_shaping_iteration_and_macro_boundaries_before_rollout(tmp_path):
    env = _RuntimeVecEnv()
    env.set_macro_steps_range(1, 10)  # hooked update 379 has already prepared rollout 380
    state = capture_training_state(env, completed_iteration=379)
    model = tmp_path / "model_379.pt"
    save_stage3_checkpoint(str(model), _save_model(379), {"tag": "pool-379"}, state)
    payload = torch.load(model, map_location="cpu", weights_only=False)
    assert payload[TRAINING_STATE_KEY] == state

    resumed = _RuntimeVecEnv()
    assert _prepare(resumed, 380, payload[TRAINING_STATE_KEY]) == (1, 10)
    assert resumed.obs_refreshes == 1  # the cached first-rollout observation is rebuilt, not reused
    assert resumed.current_iteration == 380  # early-cross shaping never restarts at iteration zero

    env.set_macro_steps_range(1, 1)
    fine_state = capture_training_state(env, completed_iteration=449)
    assert _prepare(resumed, 450, fine_state) == (1, 1)
    assert resumed.current_iteration == 450

    # Legacy checkpoints reconstruct the same next-rollout schedule from model_N + 1.
    assert _prepare(resumed, 379, None) == (10, 10)
    assert _prepare(resumed, 380, None) == (1, 10)
    assert _prepare(resumed, 450, None) == (1, 1)
    assert scheduled_macro_steps(500, jitter_start_iter=380, fine50hz_start_iter=450, base_macro_steps=10) == (1, 1)

    with pytest.raises(ValueError, match="expected 379"):
        _prepare(resumed, 380, capture_training_state(env, completed_iteration=450))


def test_runtime_state_must_match_the_model_being_saved(tmp_path):
    env = _RuntimeVecEnv()
    model = tmp_path / "model_8.pt"
    with pytest.raises(ValueError, match="does not belong"):
        save_stage3_checkpoint(
            str(model), _save_model(8), {"tag": "pool-8"}, capture_training_state(env, completed_iteration=7)
        )
    assert not model.exists()
