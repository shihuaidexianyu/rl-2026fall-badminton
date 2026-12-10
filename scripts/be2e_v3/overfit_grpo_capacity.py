"""Small fixed-case GRPO-CF overfit diagnostic for the V3 recurrent actor.

This is a diagnostic, not a candidate-model training recipe. It selects missed-return
cases that fail deterministically but have at least one successful stochastic branch,
then repeatedly trains that fixed set. Original held-out misses and independently
recovered non-miss cases are evaluated without weight updates at matched checkpoints.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="T1-Be2eV2-SelfPlay-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--failure_pool", required=True)
parser.add_argument("--output_dir", required=True)
parser.add_argument("--iterations", type=int, default=20)
parser.add_argument("--eval_every", type=int, default=5)
parser.add_argument("--candidate_cases", type=int, default=48)
parser.add_argument("--retention_candidates", type=int, default=48)
parser.add_argument("--train_cases", type=int, default=12)
parser.add_argument("--retention_cases", type=int, default=12)
parser.add_argument("--branches", type=int, default=8)
parser.add_argument("--epochs", type=int, default=4)
parser.add_argument("--minibatch_seqs", type=int, default=64)
parser.add_argument("--lr", type=float, default=2.0e-5)
parser.add_argument("--target_kl", type=float, default=1.0)
parser.add_argument("--seed", type=int, default=142)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.iterations < 1 or args_cli.eval_every < 1 or args_cli.branches < 3:
    parser.error("Require iterations/eval_every >= 1 and branches >= 3")
if min(args_cli.candidate_cases, args_cli.retention_candidates, args_cli.train_cases, args_cli.retention_cases) < 2:
    parser.error("Require at least two cases in every candidate/evaluation group")
if args_cli.train_cases > args_cli.candidate_cases or args_cli.retention_cases > args_cli.retention_candidates:
    parser.error("Selected case counts cannot exceed candidate counts")
if args_cli.epochs < 1 or args_cli.minibatch_seqs < 1 or not math.isfinite(args_cli.lr) or args_cli.lr <= 0.0:
    parser.error("Require positive epochs/minibatch_seqs/lr")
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
from badmintonlab_game.be2e_v3 import (  # noqa: E402
    E2E_ACTION_DIM,
    E2E_FEAT_DIM,
    V3EndToEndGRUCore,
)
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


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _case_brief(case: FailureCase) -> dict[str, object]:
    return {
        "case_id": case.case_id,
        "failure_kind": case.failure_kind,
        "original_split": str(case.metadata.get("diagnostic_original_split", case.split)),
        "learner_side": int(case.learner_side),
        "opponent_group": case.opponent_group,
        "source_iteration": int(case.source_iteration),
        "source_court": int(case.source_court),
        "source_step": int(case.source_step),
        "length": int(case.length),
    }


class InstrumentedPool(FailureCasePool):
    """Capture the per-case outcomes already passed through the production hook."""

    def __init__(self, cases: list[FailureCase], group: str):
        super().__init__(capacity=0, max_event_steps=128, held_out_fraction=0.0, max_miss_pool_frac=1.0)
        self.group = group
        self.outcomes: list[dict[str, object]] = []
        for original in cases:
            case = copy.deepcopy(original)
            case.metadata["diagnostic_original_split"] = case.split
            case.split = (
                "train"  # Held-out refers to the source split; this runtime copy is never trained when evaluating.
            )
            case.review_state = "active"
            case.due_step = 0
            if not self.add(case, assign_split=False):
                raise ValueError(f"Could not copy case into diagnostic pool: {case.case_id}")

    def record_grpo_outcome(self, case_id: str, **kwargs) -> dict[str, object]:
        result = super().record_grpo_outcome(case_id, **kwargs)
        case = next(c for c in self.cases if c.case_id == case_id)
        self.outcomes.append(
            {
                "group": self.group,
                **_case_brief(case),
                "det_recovered": bool(kwargs["det_recovered"]),
                "stoch_recoveries": int(kwargs["stoch_recoveries"]),
                "stoch_branches": int(kwargs["stoch_branches"]),
                "stoch_rate": float(result["stoch_rate"]),
                "uses_after": int(case.uses),
            }
        )
        return result


def _save_selected_pool(path: Path, cases: list[FailureCase]) -> None:
    pool = FailureCasePool(capacity=0, max_event_steps=128, held_out_fraction=0.0, max_miss_pool_frac=1.0)
    for case in cases:
        if not pool.add(copy.deepcopy(case), assign_split=False):
            raise ValueError(f"Could not save selected case: {case.case_id}")
    pool.save(path)


def _sample_cases(cases: list[FailureCase], count: int, seed: int) -> list[FailureCase]:
    selected = list(cases)
    random.Random(seed).shuffle(selected)
    return selected[: min(count, len(selected))]


def _grpo_cfg(train: bool) -> GrpoCounterfactualConfig:
    # V7 launcher's actual physical/reward settings. Only optimization and case
    # gating are deliberately relaxed for this diagnostic overfit.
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
        epochs=args_cli.epochs if train else 1,
        minibatch_seqs=args_cli.minibatch_seqs,
        lr=args_cli.lr if train else 0.0,
        clip_param=0.12,
        kl_leg=0.0,
        kl_upper=0.0,
        head_anchor_coef=2.0,
        target_kl=args_cli.target_kl if train else 1.0e9,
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
    torch.manual_seed(args_cli.seed)
    checkpoint_path = Path(args_cli.checkpoint).expanduser().resolve()
    source_pool_path = Path(args_cli.failure_pool).expanduser().resolve()
    output_dir = Path(args_cli.output_dir).expanduser().resolve()
    if output_dir.exists() and any(p.name != "console.log" for p in output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not a fresh diagnostic directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    source_checkpoint_sha = _sha256(checkpoint_path)
    source_pool_sha = _sha256(source_pool_path)
    _write_json(
        output_dir / "run_config.json",
        {
            "args": vars(args_cli),
            "hydra_args": hydra_args,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": source_checkpoint_sha,
            "failure_pool": str(source_pool_path),
            "failure_pool_sha256": source_pool_sha,
            "script_sha256": _sha256(Path(__file__).resolve()),
            "diagnostic_only": True,
            "selection": "missed_return, deterministic failure, >=1 successful stochastic branch",
            "held_out": "all original held-out missed_return cases; never trained",
            "retention": "original non-miss training cases recovered by the deterministic baseline",
        },
    )

    source_pool = FailureCasePool.load(source_pool_path)
    train_miss = [
        c
        for c in source_pool.cases
        if c.split == "train" and c.review_state == "active" and c.failure_kind == "missed_return"
    ]
    held_out = [c for c in source_pool.cases if c.split == "held_out" and c.failure_kind == "missed_return"]
    non_miss = [c for c in source_pool.cases if c.split == "train" and c.failure_kind != "missed_return"]
    candidates = _sample_cases(train_miss, args_cli.candidate_cases, args_cli.seed + 101)
    retention_candidates = _sample_cases(non_miss, args_cli.retention_candidates, args_cli.seed + 102)
    if len(candidates) < 2 or len(held_out) < 2 or len(retention_candidates) < 2:
        raise ValueError("Not enough missed-return/held-out/non-miss cases for the diagnostic")

    max_cases = max(len(candidates), len(held_out), len(retention_candidates), args_cli.train_cases)
    env_cfg.scene.num_envs = max_cases * args_cli.branches
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    env_cfg.sim.physx.gpu_max_rigid_patch_count = 2**19
    env_cfg.sim.physx.gpu_max_rigid_contact_count = 2**23
    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    metrics_path = output_dir / "metrics.jsonl"
    outcomes_path = output_dir / "case_outcomes.jsonl"
    metrics_handle = metrics_path.open("a")
    outcomes_handle = outcomes_path.open("a")
    try:
        base = raw_env.unwrapped
        base.defer_reset = True
        base.skip_manager_obs_rew = True
        dev = torch.device(base.device)
        extractor = CourtRawObsExtractor(base)
        raw_env.reset()
        base.scene.write_data_to_sim()
        base.sim.forward()

        checkpoint = torch.load(checkpoint_path, map_location=dev, weights_only=False)
        hidden_dim = int(checkpoint.get("hidden_dim", 256))
        student = V3EndToEndGRUCore(feat_dim=E2E_FEAT_DIM, hidden_dim=hidden_dim, action_dim=E2E_ACTION_DIM).to(dev)
        student.load_state_dict(checkpoint["student_state_dict"], strict=True)
        student.eval()
        ref_actor = copy.deepcopy(student).to(dev).eval()
        for parameter in ref_actor.parameters():
            parameter.requires_grad_(False)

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
        base_std = torch.exp(student.log_std.clamp(min_log_std, max_log_std)).detach()
        initial_actor = {
            name: parameter.detach().clone()
            for name, parameter in student.named_parameters()
            if not name.startswith("aux_head.") and name != "log_std"
        }

        group_seed = {
            "select_train": 11000,
            "select_retention": 12000,
            "train": 21000,
            "held_out": 22000,
            "retention": 23000,
        }

        def run_group(group: str, cases: list[FailureCase], *, iteration: int, train: bool) -> dict[str, object]:
            pool = InstrumentedPool(cases, group)
            torch.manual_seed(args_cli.seed + group_seed[group] if not train else args_cli.seed * 100003 + iteration)
            started = time.time()
            metrics = run_vectorized_grpo_step(
                raw_env=raw_env,
                base=base,
                extractor=extractor,
                student=student,
                ref_actor=ref_actor,
                base_std=base_std,
                leg_idx=leg_idx,
                upper_idx=upper_idx,
                head_idx=head_idx,
                active_idx=active_idx,
                failure_pool=pool,
                saveability_critic=None,
                cfg=_grpo_cfg(train),
                iteration=iteration,
                seed=args_cli.seed + group_seed[group] if not train else args_cli.seed * 100003 + iteration,
            )
            if int(metrics.get("GRPO/cases", 0)) != len(cases) or len(pool.outcomes) != len(cases):
                raise RuntimeError(
                    f"Fixed-group coverage failed for {group}: requested={len(cases)}, "
                    f"metrics={metrics.get('GRPO/cases')}, outcomes={len(pool.outcomes)}"
                )
            record: dict[str, object] = {
                "group": group,
                "iteration": int(iteration),
                "train": bool(train),
                "wall_time_s": float(time.time() - started),
                **metrics,
            }
            metrics_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            metrics_handle.flush()
            for outcome in pool.outcomes:
                outcomes_handle.write(
                    json.dumps({"iteration": iteration, "train": train, **outcome}, ensure_ascii=False) + "\n"
                )
            outcomes_handle.flush()
            print(
                f"[Overfit] {group} iter={iteration} train={train} n={len(cases)} "
                f"det={metrics.get('GRPO/det_recovery_rate', 0.0):.4f} "
                f"stoch={metrics.get('GRPO/stoch_recovery_rate', 0.0):.4f} "
                f"any={metrics.get('GRPO/any_stoch_recovery_rate', 0.0):.4f} "
                f"active={metrics.get('GRPO/active_recovery_cases', 0.0):.0f} "
                f"progress={metrics.get('GRPO/active_progress_cases', 0.0):.0f} "
                f"updates={metrics.get('GRPO/updates', 0.0):.0f}",
                flush=True,
            )
            return {"metrics": record, "outcomes": pool.outcomes}

        before_eval = {name: value.clone() for name, value in initial_actor.items()}
        candidate_result = run_group("select_train", candidates, iteration=0, train=False)
        eval_no_weight_change = all(
            torch.equal(before_eval[name], dict(student.named_parameters())[name]) for name in before_eval
        )
        if not eval_no_weight_change:
            raise RuntimeError("Zero-LR evaluation changed actor weights")
        candidate_outcomes = {row["case_id"]: row for row in candidate_result["outcomes"]}
        recoverable = [
            c
            for c in candidates
            if not candidate_outcomes[c.case_id]["det_recovered"]
            and int(candidate_outcomes[c.case_id]["stoch_recoveries"]) > 0
        ]
        recoverable = _sample_cases(recoverable, args_cli.train_cases, args_cli.seed + 103)
        if len(recoverable) < 2:
            raise RuntimeError(
                "Fewer than two cases had deterministic failure plus stochastic recovery; "
                "increase exploration/candidates rather than calling this a capacity result"
            )

        retention_result = run_group("select_retention", retention_candidates, iteration=0, train=False)
        retention_outcomes = {row["case_id"]: row for row in retention_result["outcomes"]}
        retention = [c for c in retention_candidates if retention_outcomes[c.case_id]["det_recovered"]]
        retention = _sample_cases(retention, args_cli.retention_cases, args_cli.seed + 104)
        if len(retention) < 2:
            raise RuntimeError("Fewer than two deterministic recovery cases are available for retention auditing")

        _write_json(
            output_dir / "selection.json",
            {
                "train_cases": [_case_brief(c) for c in recoverable],
                "held_out_cases": [_case_brief(c) for c in held_out],
                "retention_cases": [_case_brief(c) for c in retention],
                "candidate_counts": {
                    "train_candidates": len(candidates),
                    "recoverable_candidates": sum(
                        not row["det_recovered"] and int(row["stoch_recoveries"]) > 0
                        for row in candidate_result["outcomes"]
                    ),
                    "retention_candidates": len(retention_candidates),
                    "retention_recovered": sum(bool(row["det_recovered"]) for row in retention_result["outcomes"]),
                    "held_out": len(held_out),
                },
                "eval_no_weight_change_verified": eval_no_weight_change,
            },
        )
        _save_selected_pool(output_dir / "train_pool.pt", recoverable)
        _save_selected_pool(output_dir / "held_out_pool.pt", held_out)
        _save_selected_pool(output_dir / "retention_pool.pt", retention)
        print(
            f"[Overfit] selected train={len(recoverable)} held_out={len(held_out)} retention={len(retention)}; "
            f"total_params={sum(p.numel() for p in student.parameters())}",
            flush=True,
        )

        milestones = sorted(
            {0, args_cli.iterations, *range(args_cli.eval_every, args_cli.iterations, args_cli.eval_every)}
        )
        for milestone in milestones:
            if milestone == 0:
                run_group("train", recoverable, iteration=0, train=False)
                run_group("held_out", held_out, iteration=0, train=False)
                run_group("retention", retention, iteration=0, train=False)
                continue
            # A fresh disposable pool prevents review graduation from silently
            # reducing exposure. Source case statistics are never modified.
            previous = milestones[milestones.index(milestone) - 1]
            for iteration in range(previous + 1, milestone + 1):
                run_group("train", recoverable, iteration=iteration, train=True)
            run_group("train", recoverable, iteration=milestone, train=False)
            run_group("held_out", held_out, iteration=milestone, train=False)
            run_group("retention", retention, iteration=milestone, train=False)

        final_actor = {
            name: parameter.detach().cpu() for name, parameter in student.named_parameters() if name in initial_actor
        }
        delta_l2 = math.sqrt(
            sum(
                float((final_actor[name].float() - initial_actor[name].detach().cpu().float()).square().sum())
                for name in final_actor
            )
        )
        param_l2 = math.sqrt(
            sum(float(value.detach().cpu().float().square().sum()) for value in initial_actor.values())
        )
        diagnostic_checkpoint = {
            "format": "be2e_v3_grpo_capacity_overfit_diagnostic",
            "source_checkpoint": str(checkpoint_path),
            "source_checkpoint_sha256": source_checkpoint_sha,
            "source_iteration": int(checkpoint.get("iteration", 1519)),
            "overfit_iterations": int(args_cli.iterations),
            "hidden_dim": hidden_dim,
            "student_state_dict": {name: value.detach().cpu() for name, value in student.state_dict().items()},
            "train_case_ids": [c.case_id for c in recoverable],
            "note": "Diagnostic actor only; not a release candidate and not a full optimizer-resume checkpoint.",
        }
        tmp_path = output_dir / "diagnostic_actor.pt.tmp"
        torch.save(diagnostic_checkpoint, tmp_path)
        os.replace(tmp_path, output_dir / "diagnostic_actor.pt")
        source_pool_sha_after = _sha256(source_pool_path)
        if source_pool_sha_after != source_pool_sha:
            raise RuntimeError("The source failure pool changed during the diagnostic")
        final_summary = {
            "source_checkpoint_sha256": source_checkpoint_sha,
            "source_pool_sha256_before": source_pool_sha,
            "source_pool_sha256_after": source_pool_sha_after,
            "actor_delta_l2": delta_l2,
            "actor_relative_delta_l2": delta_l2 / max(param_l2, 1.0e-12),
            "train_cases": len(recoverable),
            "held_out_cases": len(held_out),
            "retention_cases": len(retention),
            "iterations": args_cli.iterations,
            "branches": args_cli.branches,
            "epochs": args_cli.epochs,
            "lr": args_cli.lr,
            "diagnostic_only": True,
        }
        _write_json(output_dir / "final_summary.json", final_summary)
        print("[Overfit] DONE " + json.dumps(final_summary), flush=True)
    finally:
        metrics_handle.close()
        outcomes_handle.close()
        raw_env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
