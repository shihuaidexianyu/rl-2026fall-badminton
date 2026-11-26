"""Build split-actor checkpoints by exact weight transplant (no simulator, no data, no training).

    python scripts/be2e/make_split_actor.py \
        --body_checkpoint logs/rsl_rl/t1_be2e/2026-11-20_23-51-05_s1_polish/model_3200.pt \
        --upper_checkpoint tmp/diag/armbias/model_3200_armconj_joints_racket.pt \
        --mean_obs tmp/diag/armbias/probeobs_model_3200.json \
        --split right_arm upper_body upper_body_waist --output_dir tmp/diag/split

The body branch is ``--body_checkpoint``'s actor blind to the split's joint/racket inputs (pinned to ``--mean_obs``
and folded into the first-layer bias); the upper branch is ``--upper_checkpoint``'s actor. ``log_std``, the std
bounds and the critic come from ``--upper_checkpoint``. Each output is checked against the arm-blind reference
before it is written.
"""

from __future__ import annotations

import argparse
import json
import os

import torch
from badmintonlab_game.be2e.actor_transplant import blind_observation, transplant_split_actor
from badmintonlab_game.be2e.low_level_contract import LOW_LEVEL_CONTRACT_KEY, make_low_level_contract
from badmintonlab_game.be2e.network import build_actor_from_state_dict
from badmintonlab_game.be2e.obs_layout import ACTOR_DIM, ACTOR_SPLITS, actor_split_indices


def _actor(state_dict: dict[str, torch.Tensor]) -> torch.nn.Module:
    actor_sd = {k[len("actor.") :]: v for k, v in state_dict.items() if k.startswith("actor.")}
    actor = build_actor_from_state_dict(actor_sd)
    actor.load_state_dict(actor_sd, strict=True)
    return actor.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--body_checkpoint", required=True)
    parser.add_argument("--upper_checkpoint", required=True)
    parser.add_argument(
        "--mean_obs", required=True, help="JSON with a current-layout 'mean_obs' (plain-pass probe mean)."
    )
    parser.add_argument("--split", nargs="+", choices=sorted(ACTOR_SPLITS), required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--overshoot", type=float, default=1.5, help="Recorded low-level target overshoot scale.")
    args = parser.parse_args()

    body_payload = torch.load(args.body_checkpoint, map_location="cpu", weights_only=False)
    upper_payload = torch.load(args.upper_checkpoint, map_location="cpu", weights_only=False)
    body_sd, upper_sd = body_payload["model_state_dict"], upper_payload["model_state_dict"]
    mean = torch.tensor(json.load(open(args.mean_obs))["mean_obs"], dtype=torch.float32)
    if mean.numel() != ACTOR_DIM:
        raise ValueError(f"{args.mean_obs}: mean_obs has {mean.numel()} entries, expected {ACTOR_DIM}")
    body_ref, upper_ref = _actor(body_sd), _actor(upper_sd)

    gen = torch.Generator().manual_seed(0)
    obs = mean + 0.5 * torch.randn(4096, ACTOR_DIM, generator=gen)
    os.makedirs(args.output_dir, exist_ok=True)
    for split in args.split:
        actor_sd = transplant_split_actor(body_sd, upper_sd, split, mean)
        model_sd = {k: v.clone() for k, v in upper_sd.items() if not k.startswith("actor.")}
        model_sd.update(actor_sd)
        split_actor = _actor(model_sd)
        _, body_act, upper_act = actor_split_indices(split)
        with torch.no_grad():
            out = split_actor(obs)
            err_body = (out[:, body_act] - body_ref(blind_observation(obs, split, mean))[:, body_act]).abs().max()
            err_upper = (out[:, upper_act] - upper_ref(obs)[:, upper_act]).abs().max()
            probe = obs.clone()
            probe[:, actor_split_indices(split)[0]] = obs[0, actor_split_indices(split)[0]]
            coupling = (split_actor(probe)[:, body_act] - split_actor(probe[:1])[:, body_act]).abs().max()
        if max(float(err_body), float(err_upper)) > 1e-4 or float(coupling) > 1e-6:
            raise RuntimeError(f"{split}: transplant check failed ({err_body=}, {err_upper=}, {coupling=})")
        payload = {
            "model_state_dict": model_sd,
            "iter": 0,
            "infos": None,
            LOW_LEVEL_CONTRACT_KEY: make_low_level_contract("legacy_unknown", args.overshoot),
            "split_transplant": {
                "split": split,
                "body_checkpoint": os.path.abspath(args.body_checkpoint),
                "upper_checkpoint": os.path.abspath(args.upper_checkpoint),
                "mean_obs": os.path.abspath(args.mean_obs),
                "hidden_columns": ACTOR_DIM - len(actor_split_indices(split)[0]),
                "max_abs_err_body_vs_blind": float(err_body),
                "max_abs_err_upper_vs_source": float(err_upper),
            },
        }
        path = os.path.join(args.output_dir, f"split_{split}.pt")
        torch.save(payload, path)
        print(
            f"{split}: body {len(body_act)} joints / upper {len(upper_act)} joints, "
            f"{payload['split_transplant']['hidden_columns']} hidden columns; "
            f"max|body - blind|={float(err_body):.2e} max|upper - source|={float(err_upper):.2e} -> {path}"
        )


if __name__ == "__main__":
    main()
