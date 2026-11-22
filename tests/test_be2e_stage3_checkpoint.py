"""Stage 3 model/PFSP-pool checkpoint pairing tests (no simulator required)."""

from __future__ import annotations

import os

import pytest
import torch
from badmintonlab_game.be2e.stage3_checkpoint import (
    POOL_STATE_KEY,
    load_stage3_pool,
    save_stage3_checkpoint,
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
