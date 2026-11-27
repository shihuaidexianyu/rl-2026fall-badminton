"""Export ``be2e_v2`` Stage 2A + Stage 2B + Stage 3 (or rule tactical) into one ``eval-play`` TorchScript ``.pt``.

Pure PyTorch export (no Isaac Sim startup needed!). Generates:
  - ``stage4_v2.pt``: single-file TorchScript model accepting ``(N, 115)`` raw obs -> ``(N, 23)`` official actions
  - ``player0_cfg.py``, ``player1_cfg.py``, ``player_cfg.py``: compliant ``eval-play`` player configs
  - ``export_metadata.json``: full provenance, SHA-256 hashes, action contract, and numeric verification summary

Example:
    python scripts/be2e_v2/export_v2.py \
      --stage2a_checkpoint logs/rsl_rl/t1_be2e_v2_s2a/s2a_v2_1ms_lean_polish/model_349.pt \
      --stage2b_checkpoint logs/rsl_rl/t1_be2e_v2_s2b/s2b_v2_1ms/model_1599.pt \
      --stage3_checkpoint logs/rsl_rl/t1_be2e_v2_s3/s3_v2_physx/model_299.pt \
      --output_dir outputs/export_v2/s3_v2_final
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from badmintonlab_game.be2e import obs_layout as OL
from badmintonlab_game.be2e.network import build_ln_mlp, infer_ln_mlp_hidden_dims
from badmintonlab_game.be2e_v2.obs_2b import (
    DEFAULT_LEG_RESIDUAL_SCALE,
    STAGE2B_ACTION_DIM,
    STAGE2B_ACTOR_DIM,
    STAGE2C_ACTION_DIM,
)
from badmintonlab_game.be2e_v2.obs_v2 import STAGE2A_ACTOR_DIM
from badmintonlab_game.be2e_v2.ready_anchor import NUM_LEG_JOINTS, OFFICIAL_T1_JOINT_NAMES, V2ActionContract
from badmintonlab_game.be2e_v2.stage4_v2_policy import (
    RAW_V2_FIELDS,
    RAW_V2_OBS_DIM,
    RuleTacticalActorV2,
    Stage4V2HierarchicalPolicy,
)
from badmintonlab_game.skill.contract import NUM_JOINTS

_TEMPLATE_PATH = Path(__file__).with_name("player_v2_cfg.py.template")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_actor_cpu(
    ckpt_path: Path, in_dim: int, out_dim: int | tuple[int, ...] | None = None
) -> tuple[torch.nn.Module, int, dict]:
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = payload["model_state_dict"] if "model_state_dict" in payload else payload
    infos = payload.get("infos") if isinstance(payload, dict) and isinstance(payload.get("infos"), dict) else {}
    hdims = infer_ln_mlp_hidden_dims(sd, "actor.")
    actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
    if not actor_sd:
        raise KeyError(f"No actor.* weights found in {ckpt_path}")
    last_w_keys = [k for k in actor_sd if k.endswith(".weight") and actor_sd[k].ndim == 2]
    last_w_keys.sort(key=lambda s: int(s.split(".")[0]))
    inferred_out = int(actor_sd[last_w_keys[-1]].shape[0])
    if out_dim is not None:
        allowed = (out_dim,) if isinstance(out_dim, int) else tuple(out_dim)
        if inferred_out not in allowed:
            raise ValueError(f"Expected out_dim in {allowed} in {ckpt_path}, got {inferred_out}")
    actor = build_ln_mlp(in_dim, inferred_out, hdims).eval()
    actor.load_state_dict(actor_sd, strict=True)
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor, inferred_out, infos


def _smoke_raw(batch_size: int, step: int) -> torch.Tensor:
    raw = torch.zeros((batch_size, RAW_V2_OBS_DIM), dtype=torch.float32)
    side = torch.arange(batch_size, dtype=torch.float32) % 2.0
    sign = 1.0 - 2.0 * side
    raw[:, 0] = side
    raw[:, 1] = -2.85 * sign + 0.01 * step
    raw[:, 2] = -0.55 * sign
    raw[:, 3] = 0.654816
    raw[:, 4] = 0.05 * step * sign
    raw[:, 7] = torch.where(side > 0.5, torch.zeros_like(side), torch.ones_like(side))
    raw[:, 10] = torch.where(side > 0.5, torch.ones_like(side), torch.zeros_like(side))
    raw[:, 11:14] = torch.tensor((0.0, 0.0, -1.0))
    raw[:, 17:40] = 0.01 * step
    # pelvis = root
    raw[:, 63:66] = raw[:, 1:4]
    raw[:, 66:69] = raw[:, 4:7]
    raw[:, 69:73] = raw[:, 7:11]
    # feet
    raw[:, 73:76] = raw[:, 1:4] + torch.tensor((0.0, 0.14, -0.62))
    raw[:, 76:79] = raw[:, 1:4] + torch.tensor((0.0, -0.14, -0.62))
    # racket
    raw[:, 85] = -2.55 * sign
    raw[:, 87] = 1.05
    raw[:, 91] = 1.0
    # opponent
    raw[:, 95] = 3.2 * sign
    raw[:, 97] = 0.655
    raw[:, 101] = torch.where(side > 0.5, torch.ones_like(side), torch.zeros_like(side))
    raw[:, 104] = torch.where(side > 0.5, torch.zeros_like(side), torch.ones_like(side))
    raw[:, 105:108] = torch.tensor((0.0, 0.0, -1.0))
    # incoming ball
    raw[:, 108] = (2.0 - 0.15 * step) * sign
    raw[:, 109] = -0.35 * sign
    raw[:, 110] = 2.0 - 0.05 * step
    raw[:, 111] = -8.0 * sign
    raw[:, 113] = 1.2
    raw[:, 114] = 1.0 if step == 0 else 0.0
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage2a_checkpoint", required=True)
    parser.add_argument("--stage2b_checkpoint", required=True, help="Stage 2B (13-D) or Stage 2C (25-D) checkpoint.")
    parser.add_argument("--stage3_checkpoint", default=None, help="Learned Stage 3 actor checkpoint (76D -> 5D/6D).")
    parser.add_argument(
        "--leg_residual_scale",
        type=float,
        default=None,
        help="Override Stage 2C leg residual scale (auto-detected from checkpoint infos or 0.30 for 25-D).",
    )
    parser.add_argument(
        "--use_rule_tactical",
        action="store_true",
        help="Use TorchScriptable 4-corner RuleTacticalActorV2 instead of a learned Stage 3 checkpoint.",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--high_level_period", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.use_rule_tactical and not args.stage3_checkpoint:
        parser.error("Provide --stage3_checkpoint or pass --use_rule_tactical")

    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite non-empty export directory: {output_dir} (use --overwrite)")

    s2a_path = Path(args.stage2a_checkpoint).expanduser().resolve()
    s2b_path = Path(args.stage2b_checkpoint).expanduser().resolve()
    s2a_actor, _, _ = _load_actor_cpu(s2a_path, STAGE2A_ACTOR_DIM, NUM_LEG_JOINTS)
    loaded_2b, s2b_out_dim, s2b_infos = _load_actor_cpu(
        s2b_path, STAGE2B_ACTOR_DIM, (STAGE2B_ACTION_DIM, STAGE2C_ACTION_DIM)
    )
    residual_actor: torch.nn.Module | None = None
    s2b_base_path: Path | None = None
    upper_res_scale = 0.0
    offset_res_scale = 0.0
    if str(s2b_infos.get("residual_mode", "none")) == "dual_frozen":
        s2b_base_path = Path(str(s2b_infos["stage2b_base_checkpoint"])).expanduser().resolve()
        s2b_actor, _, _ = _load_actor_cpu(s2b_base_path, STAGE2B_ACTOR_DIM, STAGE2B_ACTION_DIM)
        residual_actor = loaded_2b
        upper_res_scale = float(s2b_infos.get("upper_residual_scale", 0.25))
        offset_res_scale = float(s2b_infos.get("offset_residual_scale", 0.25))
        leg_res_scale = float(
            args.leg_residual_scale
            if args.leg_residual_scale is not None
            else s2b_infos.get("leg_residual_scale", DEFAULT_LEG_RESIDUAL_SCALE)
        )
    else:
        s2b_actor = loaded_2b
        if args.leg_residual_scale is not None:
            leg_res_scale = float(args.leg_residual_scale)
        elif "leg_residual_scale" in s2b_infos:
            leg_res_scale = float(s2b_infos["leg_residual_scale"])
        else:
            leg_res_scale = DEFAULT_LEG_RESIDUAL_SCALE if s2b_out_dim >= STAGE2C_ACTION_DIM else 0.0

    s3_path: Path | None = None
    if args.use_rule_tactical:
        hl_actor: torch.nn.Module = RuleTacticalActorV2().eval()
        hl_kind = "rule_tactical_v2"
    else:
        s3_path = Path(args.stage3_checkpoint).expanduser().resolve()
        hl_actor, _, _ = _load_actor_cpu(s3_path, OL.HL_DIM, out_dim=None)
        hl_kind = "learned_stage3"

    contract = V2ActionContract()
    eager = Stage4V2HierarchicalPolicy(
        s2a_actor,
        s2b_actor,
        hl_actor,
        contract=contract,
        residual_actor=residual_actor,
        high_level_period=args.high_level_period,
        upper_residual_scale=upper_res_scale,
        offset_residual_scale=offset_res_scale,
        leg_residual_scale=leg_res_scale,
    ).eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "stage4_v2.pt"
    scripted = torch.jit.script(eager)
    scripted.save(str(model_path))
    loaded = torch.jit.load(str(model_path), map_location="cpu").eval()

    # Numeric save/load, partial-reset, dynamic-batch, bounds & CUDA verification
    with torch.inference_mode():
        for step in range(4):
            raw = _smoke_raw(2, step)
            if step == 3:
                raw[1, 114] = 1.0
            expected = eager(raw)
            actual = loaded(raw)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
            if actual.shape != (2, NUM_JOINTS) or not torch.isfinite(actual).all():
                raise RuntimeError(f"Invalid exported action at step {step}")
        for bs in (1, 3):
            raw = _smoke_raw(bs, 0)
            torch.testing.assert_close(loaded(raw), eager(raw), atol=2e-6, rtol=2e-6)
        out1 = loaded(_smoke_raw(2, 1))
        out2 = loaded(_smoke_raw(2, 2))
        q_rec = contract.from_official_action(out1)
        if not torch.isfinite(q_rec).all():
            raise RuntimeError("Reconstructed joint targets contain non-finite values")
        if bool((q_rec < contract.target_lower - 1e-5).any() or (q_rec > contract.target_upper + 1e-5).any()):
            raise RuntimeError("Reconstructed joint targets exceed V2ActionContract bounds")
        if torch.equal(out1, out2):
            raise RuntimeError("Exported policy output did not respond to observation change")
        cuda_ok = False
        if torch.cuda.is_available():
            loaded_cuda = torch.jit.load(str(model_path), map_location="cuda").eval()
            out_cuda = loaded_cuda(_smoke_raw(2, 0).cuda())
            if out_cuda.device.type != "cuda" or not torch.isfinite(out_cuda).all():
                raise RuntimeError("CUDA TorchScript execution failed")
            cuda_ok = True

    template = _TEMPLATE_PATH.read_text(encoding="utf-8")
    for side in (0, 1):
        rendered = template.replace("__SIDE__", str(side))
        if "__SIDE__" in rendered:
            raise RuntimeError(f"Unresolved template token for side {side}")
        (output_dir / f"player{side}_cfg.py").write_text(rendered, encoding="utf-8")
    (output_dir / "player_cfg.py").write_text(template.replace("__SIDE__", "0"), encoding="utf-8")

    metadata = {
        "format": "be2e_v2_stage4_hierarchical_v1",
        "raw_obs_dim": RAW_V2_OBS_DIM,
        "raw_fields": [{"name": k, "width": v} for k, v in RAW_V2_FIELDS.items()],
        "action_dim": NUM_JOINTS,
        "policy_dt_s": 0.02,
        "high_level_kind": hl_kind,
        "high_level_period": args.high_level_period,
        "stage2a_checkpoint": str(s2a_path),
        "stage2a_sha256": _sha256(s2a_path),
        "stage2b_checkpoint": str(s2b_path),
        "stage2b_sha256": _sha256(s2b_path),
        "stage2b_base_checkpoint": str(s2b_base_path) if s2b_base_path is not None else None,
        "stage2b_action_dim": s2b_out_dim,
        "residual_mode": "dual_frozen" if residual_actor is not None else ("leg_only" if leg_res_scale > 0 else "none"),
        "upper_residual_scale": upper_res_scale,
        "offset_residual_scale": offset_res_scale,
        "leg_residual_scale": leg_res_scale,
        "stage3_checkpoint": str(s3_path) if s3_path is not None else None,
        "stage3_sha256": _sha256(s3_path) if s3_path is not None else None,
        "joint_names": list(OFFICIAL_T1_JOINT_NAMES),
        "numeric_check": {
            "eager_vs_torchscript_passed": True,
            "dynamic_batches": [1, 2, 3],
            "cuda_verified": cuda_ok,
            "bounds_respected": True,
        },
        "official_play_command": (
            f"python scripts/rsl_rl/play.py --player0_checkpoint {model_path} --player1_checkpoint {model_path}"
        ),
    }
    (output_dir / "export_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[Stage4-V2] Export + numeric checks passed -> {model_path} (cuda={cuda_ok})", flush=True)


if __name__ == "__main__":
    main()
