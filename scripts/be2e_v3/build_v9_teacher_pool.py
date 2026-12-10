"""Build a V9 teacher pool by serial deterministic donor counterfactual replay.

The base V8-best donor always runs first.  A base success is retained as-is; only
when it fails are V2/V3/V4/V5/V6/V7/V8-final repair donors attempted.  The source
failure pools are read-only and no simulator is started until AppLauncher is built.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DONORS = ("v8-best", "v2", "v3", "v4", "v5", "v6", "v7", "v8-final")

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="T1-Be2eV2-SelfPlay-v0")
parser.add_argument("--output_dir", required=True, help="New or empty output directory.")
parser.add_argument(
    "--base_checkpoint",
    default=str(REPO_ROOT / "logs/be2e_v3/v8_polish_v7/model_best.pt"),
    help="V8-best source/base checkpoint (iteration 1539).",
)
parser.add_argument("--source_pool", default=str(REPO_ROOT / "logs/be2e_v3/v7_reward_grpo_v7/failure_pool.pt"))
parser.add_argument(
    "--retention_pool",
    default=str(REPO_ROOT / "logs/be2e_v3/v7_grpo_overfit_capacity_seed142/retention_pool.pt"),
)
parser.add_argument(
    "--case_outcomes",
    default=str(REPO_ROOT / "logs/be2e_v3/v7_grpo_overfit_capacity_seed142/case_outcomes.jsonl"),
)
parser.add_argument("--repo_root", default=str(REPO_ROOT), help="Explicit checkout used by V2TeacherGPU.")
parser.add_argument("--v3_checkpoint", default=str(REPO_ROOT / "logs/be2e_v3/v3_pfsp_rl_gru_v3/model_best.pt"))
parser.add_argument("--v4_checkpoint", default=str(REPO_ROOT / "logs/be2e_v3/v3_709_upgrade_v1/model_final.pt"))
parser.add_argument("--v5_checkpoint", default=str(REPO_ROOT / "logs/be2e_v3/v4_low_error_v4_cont/model_959.pt"))
parser.add_argument("--v6_checkpoint", default=str(REPO_ROOT / "logs/be2e_v3/v5_v2_netmargin_v6/model_final.pt"))
parser.add_argument("--v7_checkpoint", default=str(REPO_ROOT / "logs/be2e_v3/v7_reward_grpo_v7/model_final.pt"))
parser.add_argument("--v8_final_checkpoint", default=str(REPO_ROOT / "logs/be2e_v3/v8_polish_v7/model_final.pt"))
parser.add_argument("--donors", nargs="+", choices=(*DEFAULT_DONORS, "v2-coach"), default=list(DEFAULT_DONORS))
parser.add_argument("--max_cases", type=int, default=None, help="Limit selected 37+12 cases for a smoke run.")
parser.add_argument("--expected_zero_cases", type=int, default=37)
parser.add_argument("--expected_retention_cases", type=int, default=12)
parser.add_argument("--seed", type=int, default=154)
parser.add_argument(
    "--validate_successes",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Require a fresh-restore independent repeat before admitting every successful trajectory.",
)
parser.add_argument(
    "--restore_hard_reset",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Hard-reset PhysX before every source/donor restore.",
)
parser.add_argument("--source_outcome_tolerance", type=int, default=4)
parser.add_argument("--contact_deadline_extra", type=int, default=4)
parser.add_argument("--post_contact_steps", type=int, default=20)
parser.add_argument("--fall_recovery_steps", type=int, default=25)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.max_cases is not None and args_cli.max_cases < 1:
    parser.error("--max_cases must be positive")
if not args_cli.validate_successes:
    parser.error("V9 teacher pools require --validate_successes; unverified rollouts are not trainable")
if min(args_cli.expected_zero_cases, args_cli.expected_retention_cases) < 0:
    parser.error("Expected case counts must be non-negative")
if min(args_cli.source_outcome_tolerance, args_cli.contact_deadline_extra, args_cli.post_contact_steps) < 0:
    parser.error("Timing tolerances/post-contact steps must be non-negative")
if args_cli.fall_recovery_steps < 1:
    parser.error("--fall_recovery_steps must be positive")
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e_v3.donor_counterfactual import (  # noqa: E402
    V9_DONOR_PROTOCOL,
    DonorRolloutConfig,
    RecurrentDonorAdapter,
    SerialDonorRollout,
    V2CoachDonorAdapter,
    V2DonorAdapter,
    default_v2_components,
    failure_case_sha256,
    independent_success_validation,
    label_student_visited_sequence,
    normalize_donor_order,
    prepare_output_dir,
    read_case_outcomes,
    select_v9_cases,
    warmup_metadata,
)
from badmintonlab_game.be2e_v3.failure_rewind import FailureCasePool  # noqa: E402
from badmintonlab_game.be2e_v3.teacher_trajectory import TeacherTrajectoryPool, sha256_file  # noqa: E402
from badmintonlab_game.be2e_v3.v2_teacher_gpu import CourtRawObsExtractor  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402


def _write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _coverage_common(case, case_hash: str, group: str) -> dict[str, object]:
    return {
        "case_id": case.case_id,
        "case_sha256": case_hash,
        "source_group": group,
        "failure_kind": case.failure_kind,
        "window_kind": case.window_kind,
        "source_length": int(case.length),
        "learner_side": int(case.learner_side),
        "split": case.split,
    }


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg) -> None:
    torch.manual_seed(args_cli.seed)
    output_dir = prepare_output_dir(args_cli.output_dir)
    source_pool_path = Path(args_cli.source_pool).expanduser().resolve()
    retention_pool_path = Path(args_cli.retention_pool).expanduser().resolve()
    outcomes_path = Path(args_cli.case_outcomes).expanduser().resolve()
    base_path = Path(args_cli.base_checkpoint).expanduser().resolve()
    requested_donors = normalize_donor_order(args_cli.donors)

    checkpoint_args = {
        "v8-best": base_path,
        "v3": Path(args_cli.v3_checkpoint).expanduser().resolve(),
        "v4": Path(args_cli.v4_checkpoint).expanduser().resolve(),
        "v5": Path(args_cli.v5_checkpoint).expanduser().resolve(),
        "v6": Path(args_cli.v6_checkpoint).expanduser().resolve(),
        "v7": Path(args_cli.v7_checkpoint).expanduser().resolve(),
        "v8-final": Path(args_cli.v8_final_checkpoint).expanduser().resolve(),
    }
    required_inputs = [source_pool_path, retention_pool_path, outcomes_path]
    required_inputs.extend(checkpoint_args[name] for name in requested_donors if name not in ("v2", "v2-coach"))
    if any(name in requested_donors for name in ("v2", "v2-coach")):
        required_inputs.extend(default_v2_components(args_cli.repo_root).values())
    for path in required_inputs:
        if not path.is_file():
            raise FileNotFoundError(f"Required V9 input does not exist: {path}")
    source_hashes_before = {str(path): sha256_file(path) for path in required_inputs}

    # Loading only constructs CPU copies.  No source statistic, review schedule, or
    # pool file is ever passed to record_grpo_outcome/discard/save.
    source_pool = FailureCasePool.load(source_pool_path)
    retention_pool = FailureCasePool.load(retention_pool_path)
    outcome_rows = read_case_outcomes(outcomes_path)
    selected = select_v9_cases(
        source_pool.cases,
        retention_pool.cases,
        outcome_rows,
        expected_zero_cases=args_cli.expected_zero_cases,
        expected_retention_cases=args_cli.expected_retention_cases,
        max_cases=args_cli.max_cases,
    )
    selected = [(copy.deepcopy(case), group) for case, group in selected]
    teacher_pool = TeacherTrajectoryPool(case for case, _ in selected)
    student_dagger_pool = TeacherTrajectoryPool(case for case, _ in selected)

    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    env_cfg.sim.physx.gpu_max_rigid_patch_count = 2**16
    env_cfg.sim.physx.gpu_max_rigid_contact_count = 2**20
    env_cfg.sim.physx.gpu_found_lost_pairs_capacity = 2**16
    env_cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 2**20
    env_cfg.sim.physx.gpu_total_aggregate_pairs_capacity = 2**16
    env_cfg.sim.physx.gpu_collision_stack_size = 2**22
    env_cfg.sim.physx.gpu_heap_capacity = 2**22
    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    coverage_path = output_dir / "coverage.jsonl"
    coverage_counts = {
        "source_rejected": 0,
        "prefix_rejected": 0,
        "admitted": 0,
        "student_dagger_admitted": 0,
        "validation_failed": 0,
    }
    try:
        base = raw_env.unwrapped
        base.defer_reset = True
        base.skip_manager_obs_rew = True
        device = torch.device(base.device)
        extractor = CourtRawObsExtractor(base)
        raw_env.reset()
        base.scene.write_data_to_sim()
        base.sim.forward()
        engine = SerialDonorRollout(
            raw_env=raw_env,
            base=base,
            extractor=extractor,
            config=DonorRolloutConfig(
                restore_hard_reset=args_cli.restore_hard_reset,
                source_outcome_tolerance=args_cli.source_outcome_tolerance,
                contact_deadline_extra=args_cli.contact_deadline_extra,
                post_contact_steps=args_cli.post_contact_steps,
                fall_recovery_steps=args_cli.fall_recovery_steps,
            ),
        )
        adapters = {}
        for name in requested_donors:
            if name in ("v2", "v2-coach"):
                adapter_cls = V2CoachDonorAdapter if name == "v2-coach" else V2DonorAdapter
                adapters[name] = adapter_cls.from_default_v2(
                    name, device, base._robots[0], repo_root=args_cli.repo_root
                )
            else:
                adapters[name] = RecurrentDonorAdapter.from_checkpoint(name, checkpoint_args[name], device)
        base_iteration = int(adapters["v8-best"].checkpoint_manifest.get("iteration", -1))

        with coverage_path.open("x", encoding="utf-8") as coverage_handle:
            for case_index, (case, group) in enumerate(selected):
                case_hash = failure_case_sha256(case)
                common = _coverage_common(case, case_hash, group)
                try:
                    prefix = warmup_metadata(case)
                except ValueError as exc:
                    coverage_counts["prefix_rejected"] += 1
                    coverage_handle.write(
                        json.dumps(
                            {
                                **common,
                                "event": "case_rejected",
                                "donor": None,
                                "donor_sha256": None,
                                "outcome": "rejected",
                                "reason": str(exc),
                                "initialization_quality": "prefix_approximation",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    coverage_handle.flush()
                    continue

                source_result = engine.validate_source(case)
                coverage_handle.write(
                    json.dumps(
                        {
                            **common,
                            "event": "source_validation",
                            "donor": "original_two_player_tape",
                            "donor_sha256": None,
                            **source_result,
                            "warmup": prefix,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                coverage_handle.flush()
                if not source_result["accepted"]:
                    coverage_counts["source_rejected"] += 1
                    print(f"[V9] source reject {case.case_id}: {source_result['reason']}", flush=True)
                    continue

                base_admitted = False
                student_result = None
                for donor_name in requested_donors:
                    donor = adapters[donor_name]
                    result = engine.run(case, donor)
                    if donor_name == "v8-best":
                        # This is also the actual student-visited sequence.  Repair
                        # donors are queried on these states without another physics rollout.
                        student_result = result
                    role = "retention" if donor_name == "v8-best" else "repair"
                    validation = {"performed": False, "recovered": result.recovered}
                    repeat_result = None
                    if result.recovered and args_cli.validate_successes:
                        repeat_result, validation = independent_success_validation(engine, case, donor, result)
                    admitted = result.recovered and bool(validation["recovered"])
                    result.outcome["validation"] = validation
                    row = {
                        **common,
                        "event": "donor_rollout",
                        "attempt": "generation",
                        "role": role,
                        **result.coverage(),
                        "admitted": admitted,
                        "validation": validation,
                    }
                    coverage_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    coverage_handle.flush()
                    if repeat_result is not None:
                        coverage_handle.write(
                            json.dumps(
                                {
                                    **common,
                                    "event": "donor_rollout",
                                    "attempt": "independent_validation",
                                    "role": role,
                                    **repeat_result.coverage(),
                                    "admitted": False,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        coverage_handle.flush()
                    if result.recovered and not admitted:
                        coverage_counts["validation_failed"] += 1
                    if admitted:
                        teacher_pool.add(result.to_teacher_record(role))
                        coverage_counts["admitted"] += 1
                        if student_result is None:
                            raise RuntimeError("V8-best student rollout must precede every donor")
                        student_labels = label_student_visited_sequence(
                            donor=donor,
                            case=case,
                            successful_donor_rollout=result,
                            student_raw_obs=student_result.raw_obs,
                            student_last_a=student_result.last_a,
                            student_resets=student_result.resets,
                            student_alive_mask=student_result.alive_mask,
                            actionable_mask=student_result.mask,
                            student_sequence_recovered=student_result.recovered,
                        )
                        student_dagger_pool.add(student_labels.to_teacher_record(role))
                        coverage_counts["student_dagger_admitted"] += 1
                        coverage_handle.write(
                            json.dumps(
                                {
                                    **common,
                                    "event": "student_state_labels",
                                    "attempt": "offline_relabel_without_extra_physics",
                                    "donor": donor_name,
                                    "donor_sha256": donor.sha256,
                                    "role": role,
                                    "admitted": True,
                                    "state_source": student_labels.state_source,
                                    "supervision_mode": student_labels.supervision_mode,
                                    "student_sequence_recovered": student_result.recovered,
                                    "recovery_certifies": "original_donor_rollout",
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        coverage_handle.flush()
                        print(
                            f"[V9] admit case={case_index + 1}/{len(selected)} donor={donor_name} "
                            f"role={role} return={result.outcome['strict_branch_return']:.4f}",
                            flush=True,
                        )
                    if donor_name == "v8-best" and admitted:
                        # Retention preserves the base's own successful style; no
                        # alternative donor may replace this trajectory.
                        base_admitted = True
                        break
                if not base_admitted:
                    print(f"[V9] case complete {case_index + 1}/{len(selected)} {case.case_id}", flush=True)

        source_hashes_after = {str(path): sha256_file(path) for path in required_inputs}
        if source_hashes_after != source_hashes_before:
            raise RuntimeError("A V9 source checkpoint/pool/outcome file changed during generation")
        manifest = {
            "format": V9_DONOR_PROTOCOL,
            "source_checkpoint": str(base_path),
            "source_checkpoint_sha256": source_hashes_before[str(base_path)],
            "source_iteration": base_iteration,
            "source_pool": str(source_pool_path),
            "source_pool_sha256": source_hashes_before[str(source_pool_path)],
            "source_pool_sha256_before": source_hashes_before[str(source_pool_path)],
            "source_pool_sha256_after": source_hashes_after[str(source_pool_path)],
            "retention_pool": str(retention_pool_path),
            "retention_pool_sha256": source_hashes_before[str(retention_pool_path)],
            "case_outcomes": str(outcomes_path),
            "case_outcomes_sha256": source_hashes_before[str(outcomes_path)],
            "donors": {
                name: {
                    "kind": adapters[name].kind,
                    "donor_sha256": adapters[name].sha256,
                    **adapters[name].checkpoint_manifest,
                }
                for name in requested_donors
            },
            "protocol": {
                "serial_cases_and_donors": True,
                "deterministic_actions": True,
                "fresh_restore_per_donor": True,
                "source_two_player_tape_validated": True,
                "opponent_tape": "fixed_with_last_action_extension",
                "extra_scene_writes": "exact_marked_post_step_boundaries",
                "base_first": True,
                "base_success_role": "retention_without_style_replacement",
                "repair_role_only_after_base_failure": True,
                "strict_scoring": "score_grpo_branch_returns_with_post_contact_and_stable_verification",
                "time_limit_alone_is_success": False,
                "successes_independently_repeated": bool(args_cli.validate_successes),
                "source_pool_mutation": False,
                "state_source": "donor_rollout",
                "supervision_mode": "bc",
                "student_state_dagger_generation": (
                    "matched_pool_relabels_actual_v8_base_raw_last_action_reset_sequences_without_extra_physics"
                ),
                "student_sequence_recovery_kept_separate": True,
            },
            "approximation_limits": {
                "initialization_quality": "prefix_approximation",
                "original_donor_hidden_or_v2_state_available": False,
                "missing_prefix_non_reset_cases": "rejected",
                "prefix_actions_executed": False,
                "cross_court_physx_drift_may_remain": True,
                "independent_repeat_requires_success_not_bitwise_identity": True,
            },
            "selection": {
                "expected_zero_cases": args_cli.expected_zero_cases,
                "expected_retention_cases": args_cli.expected_retention_cases,
                "selected_cases": len(selected),
                "case_ids": [case.case_id for case, _ in selected],
                "groups": {
                    group: sum(item_group == group for _, item_group in selected)
                    for group in set(g for _, g in selected)
                },
                "max_cases": args_cli.max_cases,
                "requested_donors": list(requested_donors),
            },
            "coverage": coverage_counts,
            "pool_summary": teacher_pool.summary(),
            "student_dagger_pool_summary": student_dagger_pool.summary(),
            "student_dagger_pool_file": "student_dagger_pool.pt",
            "student_dagger_manifest_file": "student_dagger_manifest.json",
            "config": {
                "seed": args_cli.seed,
                "post_contact_steps": args_cli.post_contact_steps,
                "fall_recovery_steps": args_cli.fall_recovery_steps,
                "source_outcome_tolerance": args_cli.source_outcome_tolerance,
                "contact_deadline_extra": args_cli.contact_deadline_extra,
                "restore_hard_reset": args_cli.restore_hard_reset,
            },
        }
        teacher_pool.save(output_dir / "teacher_pool.pt", manifest=manifest)
        _write_json(output_dir / "manifest.json", manifest)
        dagger_manifest = copy.deepcopy(manifest)
        dagger_manifest["format"] = V9_DONOR_PROTOCOL + "_student_state_dagger"
        dagger_manifest["protocol"]["state_source"] = "student_rollout"
        dagger_manifest["protocol"]["supervision_mode"] = "dagger"
        dagger_manifest["protocol"]["recovery_certifies"] = "original_donor_rollout_only"
        dagger_manifest["pool_summary"] = student_dagger_pool.summary()
        student_dagger_pool.save(output_dir / "student_dagger_pool.pt", manifest=dagger_manifest)
        _write_json(output_dir / "student_dagger_manifest.json", dagger_manifest)
        print(
            "[V9] DONE "
            + json.dumps(
                {
                    "donor_bc": teacher_pool.summary(),
                    "student_dagger": student_dagger_pool.summary(),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    finally:
        # Check input identity on exceptional exits too; never silently continue after
        # an input mutation.  Outputs remain in their own fresh directory.
        current_hashes = {str(path): sha256_file(path) for path in required_inputs}
        if current_hashes != source_hashes_before:
            raise RuntimeError("A V9 source input changed before generation shut down")
        raw_env.close()


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        rc = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
    simulation_app.close()
    os._exit(rc)
