"""Export frozen Stage 2 + Stage 3 actors as one official eval-play TorchScript model.

The output directory contains ``stage4.pt``, generated official ``player0_cfg.py`` / ``player1_cfg.py``
(plus the player-0 ``player_cfg.py`` submission copy), and metadata needed to audit the physical action
contract. The exporter performs a save/load, multi-step, reset, and dynamic-batch numeric check; closed-loop
match validation is intentionally left to the official ``scripts/rsl_rl/play.py`` entry point.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--low_level_checkpoint", required=True)
parser.add_argument("--high_level_checkpoint", required=True)
parser.add_argument("--output_dir", required=True)
parser.add_argument(
    "--ll_overshoot_scale",
    type=float,
    default=None,
    help="Explicit legacy low-level target overshoot; otherwise use checkpoint metadata or params/env.yaml.",
)
parser.add_argument(
    "--legacy_5d",
    action="store_true",
    help="Export the 2026-11-21 successful PhysX self-play interface: 5D tactics, always intercept.",
)
parser.add_argument(
    "--high_level_period",
    type=int,
    default=None,
    help="Hold each tactical action for this many 20 ms ticks (default: 10 for --legacy_5d, else 1).",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
if args.high_level_period is None:
    args.high_level_period = 10 if args.legacy_5d else 1
if args.high_level_period < 1:
    parser.error("--high_level_period must be positive")
output_dir = Path(args.output_dir).expanduser().resolve()
if output_dir.exists() and any(output_dir.iterdir()):
    raise FileExistsError(f"Refusing to overwrite non-empty export directory: {output_dir}")
app = AppLauncher(args).app

import torch  # noqa: E402
from badmintonlab_game.assets.robots.booster import BOOSTER_T1_CFG, T1_ACTION_SCALE  # noqa: E402
from badmintonlab_game.be2e import obs_layout as OL  # noqa: E402
from badmintonlab_game.be2e.action_contract import Be2eActionContract, action_overshoot_mask  # noqa: E402
from badmintonlab_game.be2e.low_level_contract import resolve_low_level_contract  # noqa: E402
from badmintonlab_game.be2e.stage4_policy import (  # noqa: E402
    OFFICIAL_T1_JOINT_NAMES,
    RAW_FIELDS,
    RAW_OBS_DIM,
    Stage4HierarchicalPolicy,
)
from badmintonlab_game.be2e.tactical import load_frozen_actor_mlp  # noqa: E402
from badmintonlab_game.skill.contract import NUM_JOINTS  # noqa: E402
from badmintonlab_game.skill.kinematics import T1Kinematics  # noqa: E402

_TEMPLATE_PATH = Path(__file__).with_name("stage4_player_cfg.py.template")


def _resolve_named_values(
    patterns: dict[str, float], names: list[str], label: str, *, unmatched_default: float | None = None
) -> torch.Tensor:
    values = torch.full((len(names),), float("nan"), dtype=torch.float32)
    for name_index, name in enumerate(names):
        for pattern, value in patterns.items():
            if re.fullmatch(pattern, name):
                values[name_index] = float(value)
    missing = [name for name, value in zip(names, values, strict=True) if not math.isfinite(float(value))]
    if missing and unmatched_default is None:
        raise ValueError(f"Unresolved {label} for joints: {missing}")
    if unmatched_default is not None:
        values = torch.nan_to_num(values, nan=float(unmatched_default))
    return values


def _action_contract(low_level_contract: dict) -> tuple[Be2eActionContract, list[str]]:
    train_scale = float(low_level_contract["train_action_scale"])
    if not math.isclose(train_scale, 0.5, abs_tol=1e-9):
        # Stage4HierarchicalPolicy hardcodes ``default_q + 0.5 * a_raw`` (TorchScript cannot read the module
        # constant), so any other training scale would be exported silently wrong instead of failing.
        raise ValueError(
            f"Checkpoint train_action_scale={train_scale} is not the 0.5 hardcoded by Stage4HierarchicalPolicy"
        )
    kinematics = T1Kinematics()
    urdf_joint_names = list(kinematics.revolute)
    joint_names = list(OFFICIAL_T1_JOINT_NAMES)
    if len(joint_names) != NUM_JOINTS or set(joint_names) != set(urdf_joint_names):
        raise ValueError(
            f"Official PhysX joint contract does not match the T1 URDF: official={joint_names}, URDF={urdf_joint_names}"
        )
    if sum(RAW_FIELDS.values()) != RAW_OBS_DIM or RAW_OBS_DIM != 116:
        raise ValueError(f"RAW_FIELDS widths ({sum(RAW_FIELDS.values())}) do not match RAW_OBS_DIM ({RAW_OBS_DIM})")
    default_q = _resolve_named_values(
        BOOSTER_T1_CFG.init_state.joint_pos,
        joint_names,
        "default joint positions",
        unmatched_default=0.0,
    )
    official_scale = _resolve_named_values(T1_ACTION_SCALE, joint_names, "official action scales")
    lower = torch.tensor([kinematics.joints[name].lower for name in joint_names], dtype=torch.float32)
    upper = torch.tensor([kinematics.joints[name].upper for name in joint_names], dtype=torch.float32)
    if not torch.isfinite(lower).all() or not torch.isfinite(upper).all():
        raise ValueError("All exported T1 revolute joints must have finite URDF limits")
    center = 0.5 * (lower + upper)
    half_range = 0.5 * (upper - lower) * float(BOOSTER_T1_CFG.soft_joint_pos_limit_factor)
    contract = Be2eActionContract(
        default_q,
        official_scale,
        center - half_range,
        center + half_range,
        train_scale=float(low_level_contract["train_action_scale"]),
        target_overshoot_scale=float(low_level_contract["target_overshoot_scale"]),
        overshoot_mask=action_overshoot_mask(joint_names),
    )
    return contract, joint_names


def _smoke_raw(batch_size: int, step: int) -> torch.Tensor:
    raw = torch.zeros((batch_size, RAW_OBS_DIM), dtype=torch.float32)
    side = torch.arange(batch_size, dtype=torch.float32) % 2.0
    sign = 1.0 - 2.0 * side
    raw[:, 0] = side
    raw[:, 1] = -3.0 * sign + 0.01 * step
    raw[:, 2] = 0.1
    raw[:, 3] = 0.70
    raw[:, 4] = 0.05 * step * sign
    raw[:, 7] = 1.0
    raw[side.bool(), 7] = 0.0
    raw[side.bool(), 10] = 1.0
    raw[:, 11:14] = torch.tensor((0.0, 0.0, -1.0))
    raw[:, 17:40] = 0.01 * step
    raw[:, 63:86] = 0.02 * step
    raw[:, 86] = -2.7 * sign
    raw[:, 88] = 1.1
    raw[:, 92] = 1.0
    raw[:, 96] = 3.0 * sign
    raw[:, 99] = -0.05 * step * sign
    raw[:, 102] = 1.0
    raw[side.bool(), 102] = 0.0
    raw[side.bool(), 105] = -1.0
    raw[:, 106:109] = torch.tensor((0.0, 0.0, -1.0))
    raw[:, 109] = -2.55 * sign
    raw[:, 111] = 1.2
    raw[:, 114] = -0.5
    raw[:, 115] = 1.0 if step == 0 else 0.0
    return raw


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    low_path = Path(args.low_level_checkpoint).expanduser().resolve()
    high_path = Path(args.high_level_checkpoint).expanduser().resolve()
    low_contract_info = resolve_low_level_contract(str(low_path), target_overshoot_override=args.ll_overshoot_scale)
    contract, joint_names = _action_contract(low_contract_info)
    low_actor = load_frozen_actor_mlp(str(low_path), "cpu", expected_in_dim=OL.ACTOR_DIM, expected_out_dim=NUM_JOINTS)
    high_actor = load_frozen_actor_mlp(
        str(high_path),
        "cpu",
        expected_in_dim=OL.HL_DIM,
        expected_out_dim=5 if args.legacy_5d else OL.HL_ACT_DIM,
    )
    eager = Stage4HierarchicalPolicy(
        low_actor,
        high_actor,
        default_q=contract.default_q,
        official_scale=contract.official_scale,
        target_lower=contract.target_lower,
        target_upper=contract.target_upper,
        legacy_5d=args.legacy_5d,
        high_level_period=args.high_level_period,
    ).eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "stage4.pt"
    scripted = torch.jit.script(eager)
    scripted.save(str(model_path))
    loaded = torch.jit.load(str(model_path), map_location="cpu").eval()
    with torch.inference_mode():
        for step in range(4):
            raw = _smoke_raw(2, step)
            if step == 3:
                raw[1, 115] = 1.0
            expected = eager(raw)
            actual = loaded(raw)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
            if actual.shape != (2, NUM_JOINTS) or not torch.isfinite(actual).all():
                raise RuntimeError(f"Invalid exported action at smoke step {step}: {actual.shape}")
        # A fresh batch size must allocate/reset both implementations identically.
        raw = _smoke_raw(3, 0)
        torch.testing.assert_close(loaded(raw), eager(raw), atol=2e-6, rtol=2e-6)
        # The exported action must map back onto the contract's joint-target bounds and not be a frozen constant.
        exported = loaded(_smoke_raw(2, 1))
        q_exported = contract.default_q + contract.official_scale * exported
        if not torch.isfinite(q_exported).all():
            raise RuntimeError("Exported Stage 4 action reconstructs non-finite joint targets")
        if bool((q_exported < contract.target_lower - 1e-5).any() or (q_exported > contract.target_upper + 1e-5).any()):
            raise RuntimeError("Exported Stage 4 action reconstructs joint targets outside the declared bounds")
        if torch.equal(loaded(_smoke_raw(2, 2)), exported):
            raise RuntimeError("Policy output did not change with the observation; the exported graph may be frozen")
        q_target, a_sent, _ = contract(low_actor(torch.zeros((3, OL.ACTOR_DIM))))
        q_reconstructed = contract.default_q + contract.official_scale * a_sent
        torch.testing.assert_close(q_reconstructed, q_target, atol=1e-6, rtol=1e-6)
        action_check = {
            "train_action_scale_hardcoded": 0.5,
            "joint_target_reconstruction": "default_q + official_scale * a_sent",
            "bounds_respected": True,
            "observation_sensitivity": True,
        }

    template = _TEMPLATE_PATH.read_text(encoding="utf-8")
    for side in (0, 1):
        rendered = template.replace("__SIDE__", str(side))
        if "__SIDE__" in rendered:
            raise RuntimeError(f"Unresolved player template token for side {side}")
        (output_dir / f"player{side}_cfg.py").write_text(rendered, encoding="utf-8")
    (output_dir / "player_cfg.py").write_text(template.replace("__SIDE__", "0"), encoding="utf-8")

    metadata = {
        "format": "be2e_stage4_hierarchical_v2_legacy5d" if args.legacy_5d else "be2e_stage4_hierarchical_v2",
        "raw_obs_dim": RAW_OBS_DIM,
        "raw_fields": [{"name": name, "width": width} for name, width in RAW_FIELDS.items()],
        "action_dim": NUM_JOINTS,
        "policy_dt_s": 0.02,
        "high_level_inference_hz": 50.0 / args.high_level_period,
        "high_level_period": args.high_level_period,
        "legacy_5d": args.legacy_5d,
        "torchscript_runtime": {
            "ball_preview": "built-in TorchScript RK4",
            "feature_device": "cpu",
            "actor_device": "input device",
        },
        "low_level_checkpoint": str(low_path),
        "low_level_checkpoint_sha256": _sha256(low_path),
        "high_level_checkpoint": str(high_path),
        "high_level_checkpoint_sha256": _sha256(high_path),
        "low_level_contract": low_contract_info,
        "joint_names": joint_names,
        "joint_order_source": "official_eval_play_PhysX_articulation_and_training_robot.joint_names",
        "default_q": contract.default_q.tolist(),
        "official_scale": contract.official_scale.tolist(),
        "target_lower": contract.target_lower.tolist(),
        "target_upper": contract.target_upper.tolist(),
        "numeric_check": {
            "scope": "eager_reference_vs_torchscript_save_load",
            "save_load_steps": 4,
            "batch_sizes": [2, 3],
            "max_abs_tolerance": 2e-6,
            "passed": True,
            "official_physx_closed_loop": False,
            "note": "Closed-loop robot/shuttle behaviour is validated only by the official play.py run, not here.",
        },
        "action_contract_check": action_check,
        "official_play_command": (
            f"python scripts/rsl_rl/play.py --player0_checkpoint {model_path} --player1_checkpoint {model_path}"
        ),
    }
    (output_dir / "export_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[Stage4] Export and numeric checks passed -> {model_path}", flush=True)
    print("[Stage4] Install player0_cfg.py/player1_cfg.py in the official evaluator before play.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        app.close()
