"""Build the ball-free joint initial checkpoint from a swing (stationary-return) checkpoint.

    python scripts/skill/init_swing_joint.py --checkpoint logs/rsl_rl/t1_skill/<run>/model_1200.pt --out logs/init/<name>.pt

The swing run never saw footwork commands: ``cmd_target_pos_h``, ``cmd_heading_err``, ``cmd_vel_h``, ``cmd_time_left``
were constant, so their running std is ~0 and a real value normalises to +-5 (clipped) through ``1 / (0 + eps)``.  Fed
to the first layer unchanged, that wipes out the swing.  This gives those fields footwork-scale normalisers and zeroes
their first-layer columns, so the joint task's real move commands change nothing until the weights are learnt.  The ball
fields (nonzero statistics inherited from the serve stage) are blinded as ``make_ball_blind.py`` does.  The script
asserts that, on joint-task inputs (real move fields, ball fields 0), the first layer equals the original swing
policy's on the same swing inputs (move fields at the swing constant).
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "source", "badmintonlab_game"))
from badmintonlab_game.skill import obs_layout as L  # noqa: E402
from badmintonlab_game.skill.obs_norm import NORMALIZER_EPS, adopt_fields, blind_fields  # noqa: E402

# Footwork-scale std of the (already POS/VEL/TIME-scaled) move-command fields.  The cosine of the heading error is
# ~1 whenever the robot faces its target, so it gets a std of 0.5 instead of the footwork run's 0.035: a value of 1
# must not sit at the +-5 clip.
MOVE_SCALES = {
    "cmd_target_pos_h": (0.16, 0.15),
    "cmd_heading_err": (0.30, 0.50),  # sin, cos
    "cmd_vel_h": (0.86, 0.61),
    "cmd_time_left": (1.4,),
}
# The swing run's env zeroes the whole move group when it has no footwork command (``move * ...`` in
# ``command_fields``), the heading error included: the constant it saw is 0 for every move field.


def indices(slices: dict, names) -> list[int]:
    return [i for name in names for i in range(slices[name].start, slices[name].stop)]


def first_layer(sd: dict, prefix: str, x: torch.Tensor) -> torch.Tensor:
    z = ((x - sd[f"{prefix}_obs_normalizer._mean"]) / (sd[f"{prefix}_obs_normalizer._std"] + NORMALIZER_EPS)).clamp(
        -5, 5
    )
    return z @ sd[f"{prefix}.0.weight"].T + sd[f"{prefix}.0.bias"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    old = {k: v.clone() for k, v in sd.items()}
    for prefix, slices in (("actor", L.ACTOR_SLICES), ("critic", L.CRITIC_SLICES)):
        norm, weight = f"{prefix}_obs_normalizer", f"{prefix}.0.weight"
        # 1. ball: blinded for ball-free training (constant contribution folded into the bias)
        blind_fields(
            sd,
            weight,
            indices(slices, L.BALL_FIELDS),
            ckpt.get("optimizer_state_dict") if prefix == "actor" else None,
            normalizer=norm,
            first_bias=f"{prefix}.0.bias",
        )
        # 2. move command: footwork-scale normalisers, columns start at zero.  The swing's constant is 0 and the
        #    mean stays 0, so that constant still normalises to exactly 0 and no bias folding is needed.
        idx = indices(slices, MOVE_SCALES)
        was = sd[f"{norm}._std"].view(-1)[torch.as_tensor(idx)]
        assert (was < 1e-6).all(), f"{prefix}: a move field was not constant in the swing run: {was.tolist()}"
        assert float(sd[f"{norm}._mean"].view(-1)[torch.as_tensor(idx)].abs().max()) == 0.0, "swing constant is not 0"
        adopt_fields(sd, norm, weight, idx, [s for name in MOVE_SCALES for s in MOVE_SCALES[name]])
        if prefix == "critic":  # no shuttle: the privileged landing estimate is exactly 0
            blind_fields(
                sd,
                weight,
                indices(slices, ("landing_pred_h",)),
                None,
                normalizer=norm,
                first_bias=f"{prefix}.0.bias",
            )

    # check on actor: swing inputs (move fields 0, ball 0) vs joint inputs with real move commands
    mean0, std0 = old["actor_obs_normalizer._mean"], old["actor_obs_normalizer._std"]
    n = mean0.shape[-1]
    x = mean0 + torch.randn(4096, n) * (std0 + NORMALIZER_EPS)
    ball = indices(L.ACTOR_SLICES, L.BALL_FIELDS)
    move = indices(L.ACTOR_SLICES, MOVE_SCALES)
    x[:, ball] = 0.0
    swing_in = x.clone()
    swing_in[:, move] = 0.0
    joint_in = swing_in.clone()
    joint_in[:, move] = torch.randn(4096, len(move)) * torch.as_tensor(
        [s for name in MOVE_SCALES for s in MOVE_SCALES[name]], dtype=torch.float
    )
    joint_in[:, indices(L.ACTOR_SLICES, ("cmd_heading_err",))[1]] += 1.0  # cos of a small heading error is ~1
    ref = first_layer(old, "actor", swing_in)
    d_swing = (ref - first_layer(sd, "actor", swing_in)).abs().max().item()
    d_joint = (ref - first_layer(sd, "actor", joint_in)).abs().max().item()
    print(
        f"[init_swing_joint] actor first layer vs the original swing policy: swing inputs {d_swing:.2e}, "
        f"joint inputs with random move commands {d_joint:.2e} (output scale {float(ref.abs().mean()):.3f})"
    )
    assert d_swing < 1e-4 and d_joint < 1e-4, "initialisation changed the swing function"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(ckpt, a.out)
    print(f"[init_swing_joint] wrote {a.out}")


if __name__ == "__main__":
    main()
