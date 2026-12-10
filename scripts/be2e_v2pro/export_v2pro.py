"""Export a self-contained single-file TorchScript ``V2-Pro`` policy (``(N, 115) -> (N, 23)``) for ``eval-play``.

Supports:
  - Stage 2A + Stage 2B + RuleTacticalBrainV2Pro (zero-shot 4-corner tactical baseline)
  - Stage 2A + Stage 2B + Stage 2C 25-D Dual-Residual adapter + RuleTacticalBrainV2Pro
  - Stage 2A + Stage 2B (+ Stage 2C) + learned Stage 4 5Hz V2ProBrainMLP
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

_REPO_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "source", "badmintonlab_game"))
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from badmintonlab_game.be2e.network import build_ln_mlp, infer_ln_mlp_hidden_dims
from badmintonlab_game.be2e_v2.obs_2b import STAGE2B_ACTION_DIM, STAGE2C_ACTION_DIM
from badmintonlab_game.be2e_v2.obs_v2 import STAGE2A_ACTOR_DIM
from badmintonlab_game.be2e_v2.ready_anchor import NUM_LEG_JOINTS, V2ActionContract
from badmintonlab_game.be2e_v2pro.networks import V2ProBrainMLP, V2ProStage2BFlatActor
from badmintonlab_game.be2e_v2pro.stage4_v2pro_policy import (
    CoopRallyBrainV2Pro,
    RuleTacticalBrainV2Pro,
    Stage4V2ProHierarchicalPolicy,
)


def _load_2a(ckpt_path: str) -> torch.nn.Module:
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"]
    actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
    hdims = infer_ln_mlp_hidden_dims(actor_sd, prefix="")
    actor = build_ln_mlp(STAGE2A_ACTOR_DIM, NUM_LEG_JOINTS, hdims, activation="elu")
    actor.load_state_dict(actor_sd, strict=True)
    return actor.eval()


def _load_2b(ckpt_path: str) -> tuple[V2ProStage2BFlatActor, dict]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload["model_state_dict"]
    actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
    out_dim = int(actor_sd["core.trunk.9.weight"].shape[0])
    actor = V2ProStage2BFlatActor(action_dim=out_dim)
    actor.load_state_dict(actor_sd, strict=True)
    infos = payload.get("infos") if isinstance(payload.get("infos"), dict) else {}
    return actor.eval(), infos


def _load_brain_or_hl76(
    ckpt_path: str | None,
    *,
    brain_mode: str = "rule",
    coop_cfg: dict[str, float] | None = None,
) -> tuple[torch.nn.Module | None, torch.nn.Module | None, str]:
    """Load either a 76-D Stage 4 PFSP LN-MLP (train_l2_pro.py), 74-D V2ProBrainMLP, Rule, or CoopRally brain."""
    if not ckpt_path:
        if brain_mode == "coop":
            cfg = coop_cfg or {}
            brain = CoopRallyBrainV2Pro(**cfg).eval()
            desc = (
                f"CoopRallyBrainV2Pro(stx={brain.serve_tx:.2f},sarc={brain.serve_arc:.2f},"
                f"rtx={brain.rally_tx:.2f},rarc={brain.rally_arc:.2f},hx={brain.home_x:.2f})"
            )
            return brain, None, desc
        return RuleTacticalBrainV2Pro().eval(), None, "RuleTacticalBrainV2Pro"
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload.get("model_state_dict", payload)
    actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
    if not actor_sd:
        actor_sd = sd
    if "0.weight" in actor_sd:
        in_dim = int(actor_sd["0.weight"].shape[1])
        hdims = infer_ln_mlp_hidden_dims(actor_sd, prefix="")
        last_idx = max(int(k.split(".")[0]) for k in actor_sd if k.endswith(".weight"))
        out_dim = int(actor_sd[f"{last_idx}.weight"].shape[0])
        hl76 = build_ln_mlp(in_dim, out_dim, hdims).eval()
        hl76.load_state_dict(actor_sd, strict=True)
        return None, hl76, f"HL76-LNMLP({in_dim}->{hdims}->{out_dim})"
    brain = V2ProBrainMLP()
    brain.load_state_dict(actor_sd, strict=True)
    return brain.eval(), None, "V2ProBrainMLP(74->5)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage2a_checkpoint", required=True)
    parser.add_argument("--stage2b_checkpoint", required=True, help="Stage 2B (13-D) or Stage 2C (25-D) checkpoint.")
    parser.add_argument("--stage2b_base_checkpoint", default=None, help="Explicit Stage 2B base if Stage 2C infos path differs.")
    parser.add_argument(
        "--brain_checkpoint",
        "--stage4_checkpoint",
        dest="brain_checkpoint",
        default=None,
        help="Optional learned Stage 4 76-D PFSP actor or 74-D V2ProBrainMLP checkpoint; uses RuleTacticalBrainV2Pro if omitted.",
    )
    parser.add_argument(
        "--brain_mode",
        choices=("rule", "coop"),
        default="rule",
        help="Fallback L2 brain when --brain_checkpoint is omitted: adversarial 'rule' or cooperative 'coop'.",
    )
    parser.add_argument("--coop_serve_tx", type=float, default=3.45)
    parser.add_argument("--coop_serve_ty", type=float, default=0.0)
    parser.add_argument("--coop_serve_arc", type=float, default=0.65)
    parser.add_argument("--coop_rally_tx", type=float, default=3.45)
    parser.add_argument("--coop_rally_arc", type=float, default=0.70)
    parser.add_argument("--coop_home_x", type=float, default=-3.35)
    parser.add_argument("--coop_opp_track_x", type=float, default=0.30)
    parser.add_argument("--coop_opp_track_y", type=float, default=0.40)
    parser.add_argument("--v_reach", type=float, default=None, help="Override L0 v_reach (auto-read from Stage 2B infos or 2.25).")
    parser.add_argument("--t_react", type=float, default=None, help="Override L0 t_react (auto-read from Stage 2B infos or 0.08).")
    parser.add_argument("--output", required=True, help="Output TorchScript policy.pt path.")
    parser.add_argument(
        "--no_player_cfg",
        action="store_true",
        help="Skip copying the official self-contained eval-play player_cfg.py beside policy.pt.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    actor_2a = _load_2a(args.stage2a_checkpoint)
    loaded_2b, infos = _load_2b(args.stage2b_checkpoint)
    base_2b_path = args.stage2b_base_checkpoint or str(infos.get("stage2b_base_checkpoint", ""))
    residual_actor = None
    upper_s = float(infos.get("upper_residual_scale", 0.0))
    offset_s = float(infos.get("offset_residual_scale", 0.0))
    leg_s = float(infos.get("leg_residual_scale", 0.0))

    if base_2b_path:
        stage2b_actor, base_infos = _load_2b(base_2b_path)
        residual_actor = loaded_2b
        if upper_s <= 0.0 and offset_s <= 0.0 and leg_s <= 0.0:
            upper_s, offset_s, leg_s = 0.25, 0.25, 0.25
    else:
        stage2b_actor = loaded_2b
        base_infos = {}

    v_reach = float(args.v_reach if args.v_reach is not None else infos.get("v_reach", base_infos.get("v_reach", 2.25)))
    t_react = float(args.t_react if args.t_react is not None else infos.get("t_react", base_infos.get("t_react", 0.08)))
    coop_cfg = {
        "serve_tx": args.coop_serve_tx,
        "serve_ty": args.coop_serve_ty,
        "serve_arc": args.coop_serve_arc,
        "rally_tx": args.coop_rally_tx,
        "rally_arc": args.coop_rally_arc,
        "home_x": args.coop_home_x,
        "opp_track_x": args.coop_opp_track_x,
        "opp_track_y": args.coop_opp_track_y,
    }
    brain, hl76, brain_desc = _load_brain_or_hl76(
        args.brain_checkpoint, brain_mode=args.brain_mode, coop_cfg=coop_cfg
    )
    contract = V2ActionContract()
    policy = Stage4V2ProHierarchicalPolicy(
        stage2a_actor=actor_2a,
        stage2b_actor=stage2b_actor,
        brain_actor=brain,
        hl76_actor=hl76,
        contract=contract,
        residual_actor=residual_actor,
        v_reach=v_reach,
        t_react=t_react,
        upper_residual_scale=upper_s,
        offset_residual_scale=offset_s,
        leg_residual_scale=leg_s,
    ).eval()

    scripted = torch.jit.script(policy)
    out_p = Path(args.output).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(out_p))

    # Reload & verify eager-vs-TorchScript numerical parity + exact 180-deg side symmetry!
    reloaded = torch.jit.load(str(out_p), map_location="cpu").eval()
    torch.manual_seed(0)
    raw = torch.zeros((2, 115), dtype=torch.float32)
    raw[:, 1:4] = torch.tensor([[-3.2, 0.2, 0.655], [3.2, -0.2, 0.655]])
    raw[:, 0] = torch.tensor([0.0, 1.0])
    raw[:, 7:11] = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    raw[:, 11:14] = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    raw[:, 63:66] = raw[:, 1:4]
    raw[:, 69:73] = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    raw[:, 85:88] = torch.tensor([[-2.9, -0.1, 1.0], [2.9, 0.1, 1.0]])
    raw[:, 91:95] = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    raw[:, 95:98] = torch.tensor([[3.5, 0.5, 0.655], [-3.5, -0.5, 0.655]])
    raw[:, 101:105] = torch.tensor([[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]])
    raw[:, 105:108] = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    raw[:, 108:111] = torch.tensor([[2.0, -0.4, 2.2], [-2.0, 0.4, 2.2]])
    raw[:, 111:114] = torch.tensor([[-7.5, 0.5, 1.2], [7.5, -0.5, 1.2]])
    raw[:, 114] = 1.0

    with torch.no_grad():
        y_eager = policy(raw)
        y_ts = reloaded(raw)
    parity_err = float((y_eager - y_ts).abs().max().item())
    sym_err = float((y_ts[0] - y_ts[1]).abs().max().item())
    assert parity_err < 1e-5, f"TorchScript parity failed: {parity_err}"
    assert sym_err < 1e-5, f"180-deg side symmetry failed: {sym_err}"

    player_cfg_out = None
    if not args.no_player_cfg:
        cfg_src = Path(__file__).resolve().parent / "player_cfg_v2pro.py"
        if cfg_src.is_file():
            cfg_dst = out_p.parent / "player_cfg.py"
            shutil.copy2(cfg_src, cfg_dst)
            player_cfg_out = str(cfg_dst)

    meta = {
        "policy_pt": str(out_p),
        "player_cfg": player_cfg_out,
        "stage2a_checkpoint": os.path.abspath(args.stage2a_checkpoint),
        "stage2b_checkpoint": os.path.abspath(args.stage2b_checkpoint),
        "stage2b_base_checkpoint": os.path.abspath(base_2b_path) if base_2b_path else None,
        "brain_checkpoint": os.path.abspath(args.brain_checkpoint) if args.brain_checkpoint else brain_desc,
        "brain_arch": brain_desc,
        "v_reach": v_reach,
        "t_react": t_react,
        "scales": [upper_s, offset_s, leg_s],
        "ts_parity_max_err": parity_err,
        "side180_sym_max_err": sym_err,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_p.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[export_v2pro] SAVED {out_p} | parity={parity_err:.2e} | sym180={sym_err:.2e} | {meta['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
