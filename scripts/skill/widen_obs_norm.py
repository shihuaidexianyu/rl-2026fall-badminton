"""Write a copy of a skill checkpoint whose speed-related observation fields can see higher speeds.

    python scripts/skill/widen_obs_norm.py --checkpoint logs/rsl_rl/t1_skill/<run>/model_2000.pt \
        --out logs/init/rf400_2000_speedobs3.pt --factor 3

Widens the running normaliser std (and compensates the first actor/critic layer, see ``skill/obs_norm.py``) of
``lin_vel_h`` x/y and ``cmd_vel_h`` (actor and critic) and ``true_lin_vel_h`` x/y (critic).  The goto carrot
``cmd_target_pos_h`` is left alone on purpose: it also carries the S1b goto offset, and widening it would change
what the policy sees for far targets.  The script checks that outputs are unchanged on in-range inputs.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "source", "badmintonlab_game"))
from badmintonlab_game.skill import obs_layout as L  # noqa: E402
from badmintonlab_game.skill.obs_norm import NORMALIZER_EPS, widen_fields  # noqa: E402

ACTOR_FIELDS = ("lin_vel_h", "cmd_vel_h")
CRITIC_FIELDS = ("lin_vel_h", "cmd_vel_h", "true_lin_vel_h")


def xy_indices(slices: dict, names: tuple[str, ...]) -> list[int]:
    return [i for name in names for i in range(slices[name].start, slices[name].start + 2)]


def first_layer(sd: dict, prefix: str, x: torch.Tensor) -> torch.Tensor:
    mean, std = sd[f"{prefix}_obs_normalizer._mean"], sd[f"{prefix}_obs_normalizer._std"]
    z = ((x - mean) / (std + NORMALIZER_EPS)).clamp(-5.0, 5.0)
    return z @ sd[f"{prefix}.0.weight"].T + sd[f"{prefix}.0.bias"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--factor", type=float, default=3.0)
    a = p.parse_args()
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    old = {k: v.clone() for k, v in sd.items()}
    plan = {"actor": xy_indices(L.ACTOR_SLICES, ACTOR_FIELDS), "critic": xy_indices(L.CRITIC_SLICES, CRITIC_FIELDS)}
    for prefix, idx in plan.items():
        before = sd[f"{prefix}_obs_normalizer._std"].view(-1)[idx].tolist()
        widen_fields(sd, f"{prefix}_obs_normalizer", f"{prefix}.0.weight", idx, a.factor)
        after = sd[f"{prefix}_obs_normalizer._std"].view(-1)[idx].tolist()
        mean = sd[f"{prefix}_obs_normalizer._mean"].view(-1)[idx].tolist()
        for i, m, s0, s1 in zip(idx, mean, before, after):
            e0, e1 = m + 5 * (s0 + NORMALIZER_EPS), m + 5 * (s1 + NORMALIZER_EPS)
            print(f"[{prefix}] obs[{i}] mean {m:+.3f} std {s0:.3f} -> {s1:.3f}, clip edge {e0:+.2f} -> {e1:+.2f}")
        # in-range inputs (inside the old clip) must give identical first-layer activations
        n = sd[f"{prefix}.0.weight"].shape[1]
        mu, sigma = old[f"{prefix}_obs_normalizer._mean"], old[f"{prefix}_obs_normalizer._std"]
        x = mu + (torch.rand(4096, n) * 2 - 1) * 4.0 * sigma
        diff = (first_layer(old, prefix, x) - first_layer(sd, prefix, x)).abs().max().item()
        print(f"[{prefix}] max first-layer difference on in-range inputs: {diff:.2e}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(ckpt, a.out)
    print(f"[widen] wrote {a.out}")


if __name__ == "__main__":
    main()
