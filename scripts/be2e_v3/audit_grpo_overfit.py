"""Zero-update A/B/A replay audit for the fixed-case GRPO overfit diagnostic."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="T1-Be2eV2-SelfPlay-v0")
parser.add_argument("--source_checkpoint", required=True)
parser.add_argument("--diagnostic_actor", required=True)
parser.add_argument("--selected_dir", required=True)
parser.add_argument("--output_dir", required=True)
parser.add_argument("--branches", type=int, default=8)
parser.add_argument("--num_envs", type=int, default=384)
parser.add_argument("--seed", type=int, default=142)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.branches < 3 or args_cli.num_envs < args_cli.branches * 2:
    parser.error("Require >=3 branches and at least two case slots")
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import (  # noqa: E402
    HEAD_JOINT_INDICES,
    LEG_JOINT_INDICES,
    UPPER_JOINT_INDICES,
)
from badmintonlab_game.be2e_v3 import E2E_ACTION_DIM, E2E_FEAT_DIM, V3EndToEndGRUCore  # noqa: E402
from badmintonlab_game.be2e_v3.failure_rewind import FailureCase, FailureCasePool  # noqa: E402
from badmintonlab_game.be2e_v3.grpo_counterfactual import (  # noqa: E402
    GrpoCounterfactualConfig,
    run_vectorized_grpo_step,
)
from badmintonlab_game.be2e_v3.v2_teacher_gpu import CourtRawObsExtractor  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class AuditPool(FailureCasePool):
    def __init__(self, cases: list[FailureCase]):
        super().__init__(capacity=0, max_event_steps=128, held_out_fraction=0.0, max_miss_pool_frac=1.0)
        self.outcomes: list[dict[str, object]] = []
        for original in cases:
            case = copy.deepcopy(original)
            source_split = case.split
            case.split = "train"
            case.review_state = "active"
            case.due_step = 0
            if not self.add(case, assign_split=False):
                raise ValueError(case.case_id)
            case.metadata["diagnostic_original_split"] = source_split

    def record_grpo_outcome(self, case_id: str, **kwargs) -> dict[str, object]:
        result = super().record_grpo_outcome(case_id, **kwargs)
        case = next(c for c in self.cases if c.case_id == case_id)
        self.outcomes.append(
            {
                "case_id": case.case_id,
                "det": int(bool(kwargs["det_recovered"])),
                "stoch": int(kwargs["stoch_recoveries"]),
                "branches": int(kwargs["stoch_branches"]),
            }
        )
        return result


def _eval_cfg() -> GrpoCounterfactualConfig:
    return GrpoCounterfactualConfig(
        branches=args_cli.branches,
        post_contact_steps=20,
        ar1_rho=0.80,
        frontier_frac=0.0,
        max_miss_frac=1.0,
        dead_thresh=0.0,
        max_unrecoverable_strikes=1_000_000,
        min_cases=2,
        min_dist_gain=0.0,
        max_progress_dist=2.5,
        min_return_std=0.0,
        progress_weight=0.35,
        epochs=1,
        minibatch_seqs=64,
        lr=0.0,
        clip_param=0.12,
        kl_leg=0.0,
        kl_upper=0.0,
        head_anchor_coef=2.0,
        target_kl=1.0e9,
        fault_penalty=-0.80,
        out_penalty=-0.20,
        net_penalty=-0.25,
        own_side_landing_penalty=-0.18,
        fall_penalty=-1.20,
        clean_shot_bonus=0.18,
        shot_net_margin_m=0.20,
        shot_net_margin_coef=-0.30,
        shot_side_margin_m=0.25,
        shot_base_margin_m=0.25,
        shot_out_margin_coef=-0.25,
        shot_own_side_coef=-0.20,
        wide_fh_save_bonus=0.14,
        wide_bh_save_bonus=0.22,
        tilt_margin_rad=0.52,
        tilt_margin_coef=-2.5,
        height_margin_m=0.49,
        height_margin_coef=-2.5,
        brake_angvel_coef=-0.12,
        serve_margin_height=1.08,
        serve_margin_coef=-0.50,
        smooth_coef=-0.0001,
    )


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg) -> None:
    source_path = Path(args_cli.source_checkpoint).resolve()
    diagnostic_path = Path(args_cli.diagnostic_actor).resolve()
    selected_dir = Path(args_cli.selected_dir).resolve()
    output_dir = Path(args_cli.output_dir).resolve()
    if output_dir.exists() and any(p.name != "console.log" for p in output_dir.iterdir()):
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    groups = {
        name: FailureCasePool.load(selected_dir / f"{name}_pool.pt").cases
        for name in ("train", "held_out", "retention")
    }
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    env_cfg.sim.physx.gpu_max_rigid_patch_count = 2**19
    env_cfg.sim.physx.gpu_max_rigid_contact_count = 2**23
    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    metrics_handle = (output_dir / "metrics.jsonl").open("a")
    outcomes_handle = (output_dir / "case_outcomes.jsonl").open("a")
    try:
        base = raw_env.unwrapped
        base.defer_reset = True
        base.skip_manager_obs_rew = True
        dev = torch.device(base.device)
        extractor = CourtRawObsExtractor(base)
        raw_env.reset()
        base.scene.write_data_to_sim()
        base.sim.forward()

        source_ckpt = torch.load(source_path, map_location=dev, weights_only=False)
        diagnostic_ckpt = torch.load(diagnostic_path, map_location=dev, weights_only=False)
        if diagnostic_ckpt.get("source_checkpoint_sha256") != _sha256(source_path):
            raise ValueError("Diagnostic actor does not point to this source checkpoint")
        hidden_dim = int(source_ckpt.get("hidden_dim", 256))
        source = V3EndToEndGRUCore(feat_dim=E2E_FEAT_DIM, hidden_dim=hidden_dim, action_dim=E2E_ACTION_DIM).to(dev)
        diagnostic = V3EndToEndGRUCore(feat_dim=E2E_FEAT_DIM, hidden_dim=hidden_dim, action_dim=E2E_ACTION_DIM).to(dev)
        source.load_state_dict(source_ckpt["student_state_dict"], strict=True)
        diagnostic.load_state_dict(diagnostic_ckpt["student_state_dict"], strict=True)
        source.eval()
        diagnostic.eval()
        ref_actor = copy.deepcopy(source).to(dev).eval()
        for parameter in ref_actor.parameters():
            parameter.requires_grad_(False)
        if not torch.equal(source.log_std, diagnostic.log_std):
            raise ValueError("Diagnostic log_std differs from source")

        leg_idx = torch.tensor(LEG_JOINT_INDICES, dtype=torch.long, device=dev)
        upper_idx = torch.tensor(UPPER_JOINT_INDICES, dtype=torch.long, device=dev)
        head_idx = torch.tensor(HEAD_JOINT_INDICES, dtype=torch.long, device=dev)
        active_idx = torch.tensor(sorted(LEG_JOINT_INDICES + UPPER_JOINT_INDICES), dtype=torch.long, device=dev)
        min_log_std = torch.full((E2E_ACTION_DIM,), math.log(0.015), device=dev)
        min_log_std[upper_idx] = math.log(0.025)
        min_log_std[head_idx] = math.log(0.002)
        max_log_std = torch.full((E2E_ACTION_DIM,), math.log(0.055), device=dev)
        max_log_std[upper_idx] = math.log(0.120)
        max_log_std[head_idx] = math.log(0.010)
        base_std = torch.exp(source.log_std.clamp(min_log_std, max_log_std)).detach()
        initial_states = {
            label: {name: p.detach().clone() for name, p in model.named_parameters()}
            for label, model in (("source", source), ("diagnostic", diagnostic))
        }
        group_seed = {"train": 21000, "held_out": 22000, "retention": 23000}

        def run_one(model_label: str, model: V3EndToEndGRUCore, replay_pass: int, group: str) -> None:
            cases = groups[group]
            pool = AuditPool(cases)
            run_seed = args_cli.seed + group_seed[group]
            torch.manual_seed(run_seed)
            started = time.time()
            metrics = run_vectorized_grpo_step(
                raw_env=raw_env,
                base=base,
                extractor=extractor,
                student=model,
                ref_actor=ref_actor,
                base_std=base_std,
                leg_idx=leg_idx,
                upper_idx=upper_idx,
                head_idx=head_idx,
                active_idx=active_idx,
                failure_pool=pool,
                saveability_critic=None,
                cfg=_eval_cfg(),
                iteration=0,
                seed=run_seed,
            )
            if int(metrics.get("GRPO/cases", 0)) != len(cases) or len(pool.outcomes) != len(cases):
                raise RuntimeError(f"Coverage mismatch: {model_label}/{group}")
            record = {
                "model": model_label,
                "pass": replay_pass,
                "group": group,
                "wall_time_s": time.time() - started,
                **metrics,
            }
            metrics_handle.write(json.dumps(record) + "\n")
            metrics_handle.flush()
            for outcome in pool.outcomes:
                outcomes_handle.write(
                    json.dumps({"model": model_label, "pass": replay_pass, "group": group, **outcome}) + "\n"
                )
            outcomes_handle.flush()
            print(
                f"[ReplayAudit] {model_label} pass={replay_pass} {group} n={len(cases)} "
                f"det={metrics['GRPO/det_recovery_rate']:.4f} "
                f"stoch={metrics['GRPO/stoch_recovery_rate']:.4f} "
                f"any={metrics['GRPO/any_stoch_recovery_rate']:.4f}",
                flush=True,
            )

        for replay_pass, model_label, model in (
            (0, "source", source),
            (0, "diagnostic", diagnostic),
            (1, "source", source),
        ):
            for group in ("train", "held_out", "retention"):
                run_one(model_label, model, replay_pass, group)

        unchanged = {
            label: all(
                torch.equal(p, dict(model.named_parameters())[name]) for name, p in initial_states[label].items()
            )
            for label, model in (("source", source), ("diagnostic", diagnostic))
        }
        if not all(unchanged.values()):
            raise RuntimeError(f"Zero-update audit changed weights: {unchanged}")
        (output_dir / "summary.json").write_text(
            json.dumps(
                {
                    "source_checkpoint": str(source_path),
                    "source_sha256": _sha256(source_path),
                    "diagnostic_actor": str(diagnostic_path),
                    "diagnostic_sha256": _sha256(diagnostic_path),
                    "zero_weight_change_verified": unchanged,
                    "case_counts": {name: len(cases) for name, cases in groups.items()},
                    "num_envs": args_cli.num_envs,
                    "branches": args_cli.branches,
                    "seed": args_cli.seed,
                },
                indent=2,
            )
            + "\n"
        )
        print("[ReplayAudit] DONE", flush=True)
    finally:
        metrics_handle.close()
        outcomes_handle.close()
        raw_env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
