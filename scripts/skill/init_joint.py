"""Build the joint footwork + swing initial checkpoint from a footwork checkpoint.

    python scripts/skill/init_joint.py --checkpoint logs/rsl_rl/t1_skill/<run>/model_1000.pt --out logs/init/joint_<run>_1000.pt

The footwork stages never saw the ball or the strike commands, so those observation fields have a running std of ~0
and a count of ~4e8 samples: the running normaliser could not adapt, and any real value would clip at +-5.  This
gives them physical-scale normalisers and zeroes their first-layer columns (``skill.obs_norm.adopt_fields``), and
opens the clip of the goto target offset (``cmd_target_pos_h``) from 1.4 m to 2.9 m, because planned receives start
up to ~2 m from the stance.  Everything the footwork policy already read is left exactly as it was; the script checks
that the first layer is unchanged on footwork inputs.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "source", "badmintonlab_game"))
from badmintonlab_game.skill import obs_layout as L  # noqa: E402
from badmintonlab_game.skill.obs_norm import NORMALIZER_EPS, adopt_fields, widen_fields  # noqa: E402

# physical scales of the normalised (already POS/VEL/TIME-scaled) fields; see the receive pool statistics
ADOPT = {
    "ball_pos_h": (3.0, 1.5, 1.0),
    "ball_vel_h": (3.0, 3.0, 2.5),
    "cmd_intercept_h": (0.2, 0.2, 0.1),  # strike point relative to the root / POS_SCALE
    "cmd_out_dir_h": (0.3, 0.3, 0.2),  # racket velocity / 15 m/s
    "cmd_tau_hit": (0.6,),
}
CRITIC_ONLY = {"landing_pred_h": (3.0, 3.0, 0.5)}
WIDEN = ("cmd_target_pos_h",)
WIDEN_FACTOR = 2.0


def first_layer(sd: dict, prefix: str, x: torch.Tensor) -> torch.Tensor:
    mean, std = sd[f"{prefix}_obs_normalizer._mean"], sd[f"{prefix}_obs_normalizer._std"]
    z = ((x - mean) / (std + NORMALIZER_EPS)).clamp(-5.0, 5.0)
    return z @ sd[f"{prefix}.0.weight"].T + sd[f"{prefix}.0.bias"]


def indices(slices: dict, names) -> list[int]:
    return [i for name in names for i in range(slices[name].start, slices[name].stop)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    old = {k: v.clone() for k, v in sd.items()}
    for prefix, slices, extra in (("actor", L.ACTOR_SLICES, {}), ("critic", L.CRITIC_SLICES, CRITIC_ONLY)):
        fields = {**ADOPT, **extra}
        idx = indices(slices, fields)
        scales = [s for name in fields for s in fields[name]]
        norm = f"{prefix}_obs_normalizer"
        was = sd[f"{norm}._std"].view(-1)[idx]
        assert (was < 1e-6).all(), f"{prefix}: a field to adopt was not constant in this checkpoint: {was.tolist()}"
        adopt_fields(sd, norm, f"{prefix}.0.weight", idx, scales)
        # mode one-hot: MOVE (channel 0) is 1 for every footwork sample, STRIKE / RECOVER never seen
        mode = slices["cmd_mode"].start
        std = sd[f"{norm}._std"].clone()
        std.view(-1)[mode : mode + 3] = 1.0
        sd[f"{norm}._std"], sd[f"{norm}._var"] = std, std.square()
        weight = sd[f"{prefix}.0.weight"].clone()
        weight[:, mode + 1 : mode + 3] = 0.0
        sd[f"{prefix}.0.weight"] = weight
        widen_fields(sd, norm, f"{prefix}.0.weight", indices(slices, WIDEN), WIDEN_FACTOR)
        # footwork inputs: every changed field held at the footwork value, the rest sampled around the old statistics
        n = sd[f"{prefix}.0.weight"].shape[1]
        mu, sigma = old[f"{norm}._mean"], old[f"{norm}._std"]
        x = mu + (torch.rand(4096, n) * 2 - 1) * 4.0 * sigma
        diff = (first_layer(old, prefix, x) - first_layer(sd, prefix, x)).abs().max().item()
        print(f"[{prefix}] max first-layer difference on footwork inputs: {diff:.2e}")
        assert diff < 1e-3, f"{prefix}: initialisation changed the footwork function"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(ckpt, a.out)
    print(f"[init_joint] wrote {a.out}")


if __name__ == "__main__":
    main()
