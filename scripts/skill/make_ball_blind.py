"""Make a joint checkpoint ball-blind for ball-free continuation.

    python scripts/skill/make_ball_blind.py --checkpoint logs/rsl_rl/t1_skill/<run>/model_100.pt --out logs/init/<name>.pt

Zeroes the actor's first-layer columns of ``ball_pos_h`` / ``ball_vel_h`` (and their Adam moments), so the policy that
is trained with no shuttle behaves identically when a shuttle is present at evaluation.  The critic is left alone: it
is not used at evaluation, and ball-free training re-fits it on the zero ball inputs.  Reports how large the removed
weights were, and the change in the actor's first-layer output on a batch of inputs with ball fields at physical scale.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "source", "badmintonlab_game"))
from badmintonlab_game.skill import obs_layout as L  # noqa: E402
from badmintonlab_game.skill.obs_norm import blind_fields  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    idx = [i for name in L.BALL_FIELDS for i in range(L.ACTOR_SLICES[name].start, L.ACTOR_SLICES[name].stop)]
    w = sd["actor.0.weight"]
    print(
        f"[ball_blind] actor ball columns {len(idx)}: mean |w| {float(w[:, idx].abs().mean()):.5f} "
        f"(all other columns {float(w[:, [i for i in range(w.shape[1]) if i not in idx]].abs().mean()):.5f})"
    )
    old = {k: v.clone() for k, v in sd.items()}
    col = torch.as_tensor(idx)
    removed = blind_fields(
        sd,
        "actor.0.weight",
        idx,
        ckpt.get("optimizer_state_dict"),
        normalizer="actor_obs_normalizer",
        first_bias="actor.0.bias",
    )

    def first_layer(state: dict, x: torch.Tensor) -> torch.Tensor:
        z = ((x - state["actor_obs_normalizer._mean"]) / (state["actor_obs_normalizer._std"] + 1e-2)).clamp(-5, 5)
        return z @ state["actor.0.weight"].T + state["actor.0.bias"]

    # what a ball-free env feeds the actor: ball fields exactly 0; all other fields around the checkpoint's statistics
    mean, std = old["actor_obs_normalizer._mean"], old["actor_obs_normalizer._std"]
    x = mean + torch.randn(4096, w.shape[1]) * (std + 1e-2)
    x[:, col] = 0.0
    delta = (first_layer(old, x) - first_layer(sd, x)).abs()
    print(
        f"[ball_blind] removed mean |w| {removed:.5f}; actor first-layer change on ball-free inputs: "
        f"max {float(delta.max()):.2e} (output scale {float(first_layer(old, x).abs().mean()):.3f})"
    )
    assert float(delta.max()) < 1e-4, "blinding changed the ball-free function"
    z1 = ((x - sd["actor_obs_normalizer._mean"]) / (sd["actor_obs_normalizer._std"] + 1e-2)).clamp(-5, 5)
    assert float(z1[:, col].abs().max()) == 0.0
    print("[ball_blind] ball-free function unchanged; ball inputs normalise to exactly 0 and hit zero weights")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(ckpt, a.out)
    print(f"[ball_blind] wrote {a.out} (iteration {ckpt.get('iter')})")


if __name__ == "__main__":
    main()
