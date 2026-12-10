"""Independent small-scene counterfactual PPO over a persistent local failure pool.

The normal ``train_rl_v3.py`` process captures local failure cases. This separate
process validates and trains them in one dedicated court, so no active general rally
is rewound, hard-reset, or otherwise perturbed. Run normal full-rally training again
from the resulting checkpoint to combine specialist recovery with overall ability.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="T1-Be2eV2-SelfPlay-v0")
parser.add_argument("--checkpoint", required=True, help="Phase-2 RL checkpoint with student and critic.")
parser.add_argument("--failure_pool", required=True)
parser.add_argument("--output_dir", required=True)
parser.add_argument("--export_dir", default="")
parser.add_argument("--iterations", type=int, default=1)
parser.add_argument("--cases_per_iter", type=int, default=4)
parser.add_argument("--branches", type=int, default=2)
parser.add_argument("--schedule_step", type=int, default=0, help="Starting logical cycle for spaced review.")
parser.add_argument("--review_cases_per_iter", type=int, default=4)
parser.add_argument("--review_branches", type=int, default=4)
parser.add_argument("--review_pass_rate", type=float, default=0.75)
parser.add_argument("--review_strong_rate", type=float, default=1.0)
parser.add_argument("--review_initial_interval", type=int, default=1)
parser.add_argument("--review_growth", type=float, default=2.0)
parser.add_argument("--review_max_interval", type=int, default=32)
parser.add_argument("--held_out_interval", type=int, default=8, help="Held-out audit interval; 0 disables.")
parser.add_argument("--held_out_cases_per_iter", type=int, default=4)
parser.add_argument(
    "--eval_only",
    action="store_true",
    help="Roll out and score branches without optimizer updates (for controlled exploration/recovery comparisons).",
)
parser.add_argument("--branch_leg_std_scale", type=float, default=1.0)
parser.add_argument(
    "--exploration_policy",
    choices=("fixed", "balanced", "ucb"),
    default="fixed",
    help="Fixed scales or per-case UCB over base/upper/leg/both exploration interventions.",
)
parser.add_argument("--exploration_ucb_coef", type=float, default=1.0)
parser.add_argument(
    "--exploration_decay",
    type=float,
    default=0.98,
    help="Per-branch discount for old UCB outcomes as the learner policy changes.",
)
parser.add_argument(
    "--resume_optimizer",
    action="store_true",
    help="Load full-rally Adam state before specialization and carry it into the updated checkpoint.",
)
parser.add_argument(
    "--freeze_log_std",
    action="store_true",
    help="Keep source exploration std fixed during specialist updates for controlled before/after comparisons.",
)
parser.add_argument(
    "--branch_upper_std_scale",
    type=float,
    default=1.0,
    help="Behavior-policy upper-body exploration scale for counterfactual discovery; PPO scores this same behavior std.",
)
parser.add_argument(
    "--branch_ar1_rho",
    type=float,
    default=0.0,
    help="Temporally correlated latent exploration; requires --freeze_log_std for exact behavior KL checks.",
)
parser.add_argument("--epochs", type=int, default=4)
parser.add_argument("--minibatch_seqs", type=int, default=32)
parser.add_argument("--seed", type=int, default=142)
parser.add_argument("--gamma", type=float, default=0.996)
parser.add_argument("--lam", type=float, default=0.97)
parser.add_argument("--clip_param", type=float, default=0.12)
parser.add_argument("--lr_actor", type=float, default=5e-6)
parser.add_argument("--lr_critic", type=float, default=5e-4)
parser.add_argument("--entropy_coef", type=float, default=0.0005)
parser.add_argument("--kl_leg", type=float, default=0.015)
parser.add_argument("--kl_upper", type=float, default=0.005)
parser.add_argument("--head_anchor_coef", type=float, default=2.0)
parser.add_argument("--target_kl", type=float, default=0.012)
parser.add_argument("--recovery_bonus", type=float, default=1.0)
parser.add_argument("--unrecovered_penalty", type=float, default=-0.5)
parser.add_argument("--fall_recovery_steps", type=int, default=8)
parser.add_argument(
    "--source_outcome_tolerance",
    type=int,
    default=4,
    help="Allowed post-contact outcome timing error in control steps; contact and pre-contact events stay exact.",
)
parser.add_argument(
    "--restore_hard_reset",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Reset PhysX before restoring each specialist case; disable only for deterministic-replay diagnostics.",
)
parser.add_argument("--smooth_coef", type=float, default=-0.0001)
parser.add_argument("--win_reward", type=float, default=1.0)
parser.add_argument("--fault_penalty", type=float, default=-0.50)
parser.add_argument("--out_penalty", type=float, default=-0.12)
parser.add_argument("--net_penalty", type=float, default=-0.05)
parser.add_argument("--fall_penalty", type=float, default=-0.25)
parser.add_argument("--own_side_landing_penalty", type=float, default=0.0)
parser.add_argument("--aux_ballistic_coef", type=float, default=0.0)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.iterations < 1 or args_cli.cases_per_iter < 1 or args_cli.branches < 2:
    parser.error("--iterations/--cases_per_iter must be positive and --branches must be >= 2")
if args_cli.epochs < 1 or args_cli.minibatch_seqs < 1 or args_cli.fall_recovery_steps < 1:
    parser.error("--epochs/--minibatch_seqs/--fall_recovery_steps must be positive")
if args_cli.source_outcome_tolerance < 0 or args_cli.schedule_step < 0 or args_cli.held_out_interval < 0:
    parser.error("--source_outcome_tolerance/--schedule_step/--held_out_interval must be non-negative")
if args_cli.review_cases_per_iter < 1 or args_cli.review_branches < 1 or args_cli.held_out_cases_per_iter < 1:
    parser.error("--review_cases_per_iter/--review_branches/--held_out_cases_per_iter must be positive")
if not 0.0 <= args_cli.review_pass_rate <= args_cli.review_strong_rate <= 1.0:
    parser.error("Require 0 <= --review_pass_rate <= --review_strong_rate <= 1")
if args_cli.review_initial_interval < 1 or args_cli.review_max_interval < args_cli.review_initial_interval:
    parser.error("Require 1 <= --review_initial_interval <= --review_max_interval")
if not math.isfinite(args_cli.review_growth) or args_cli.review_growth < 1.0:
    parser.error("--review_growth must be finite and >= 1")
if not math.isfinite(args_cli.exploration_ucb_coef) or args_cli.exploration_ucb_coef < 0.0:
    parser.error("--exploration_ucb_coef must be finite and non-negative")
if not math.isfinite(args_cli.exploration_decay) or not 0.0 < args_cli.exploration_decay <= 1.0:
    parser.error("--exploration_decay must be in (0, 1]")
for flag, value in (
    ("--branch_leg_std_scale", args_cli.branch_leg_std_scale),
    ("--branch_upper_std_scale", args_cli.branch_upper_std_scale),
):
    if not math.isfinite(value) or value <= 0.0:
        parser.error(f"{flag} must be finite and positive")
if not 0.0 <= args_cli.branch_ar1_rho <= 0.95:
    parser.error("--branch_ar1_rho must be in [0, 0.95]")
if args_cli.branch_ar1_rho > 0.0 and not args_cli.freeze_log_std:
    parser.error("AR(1) counterfactual exploration requires --freeze_log_std")
if args_cli.recovery_bonus < 0.0 or args_cli.unrecovered_penalty > 0.0 or args_cli.smooth_coef > 0.0:
    parser.error("Recovery bonus must be >= 0; unrecovered/smooth penalties must be <= 0")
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
    PRIV_CRITIC_EXTRA_DIM,
    V3EndToEndGRUCore,
    V3PrivilegedCritic,
    preprocess_raw_115_to_140,
)
from badmintonlab_game.be2e_v3.failure_rewind import (  # noqa: E402
    CONTACT_OUTCOME_KINDS,
    EXPLORATION_ARM_NAMES,
    FailureCase,
    FailureCasePool,
    ar1_sequence_kl,
    ar1_sequence_log_prob,
    attribute_own_failures,
    balanced_exploration_arm,
    compute_gae,
    counterfactual_outcome,
    failure_kind_from_attribution,
    flatten_dual_actions,
    gaussian_log_prob,
    is_actionable_branch_step,
    masked_mean,
    masked_whiten,
    restore_court_state,
    sample_ar1_clipped_gaussian,
    sample_clipped_gaussian,
)
from badmintonlab_game.be2e_v3.rewards import (  # noqa: E402
    compute_ballistic_aux_loss,
    outgoing_shot_quality_reward,
    own_side_landing_loss,
    rally_win_loss_reward,
)
from badmintonlab_game.be2e_v3.v2_teacher_gpu import (  # noqa: E402
    CourtRawObsExtractor,
    build_privileged_critic_feats,
)
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from export_v3 import export_checkpoint_to_dir  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _clone_frozen_actor(src: V3EndToEndGRUCore, device: torch.device) -> V3EndToEndGRUCore:
    dup = copy.deepcopy(src).to(device).eval()
    for parameter in dup.parameters():
        parameter.requires_grad_(False)
    return dup


def _save_checkpoint(path: Path, source_iteration: int, **payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "format": "be2e_v3_rl_ckpt",
            "iteration": int(source_iteration),
            "training_stage": "counterfactual_failure_specialist",
            **payload,
        },
        tmp,
    )
    os.replace(tmp, path)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg) -> None:
    torch.manual_seed(args_cli.seed)
    output_dir = Path(args_cli.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pool = FailureCasePool.load(args_cli.failure_pool)
    output_pool = output_dir / "failure_pool.pt"
    if len(pool) == 0:
        raise ValueError("Failure pool is empty; collect full-rally failures before specialist training")

    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    # Small specialist scene; the production V2 reservations target a 98 GB GPU.
    env_cfg.sim.physx.gpu_max_rigid_patch_count = 2**16
    env_cfg.sim.physx.gpu_max_rigid_contact_count = 2**20
    env_cfg.sim.physx.gpu_found_lost_pairs_capacity = 2**16
    env_cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 2**20
    env_cfg.sim.physx.gpu_total_aggregate_pairs_capacity = 2**16
    env_cfg.sim.physx.gpu_collision_stack_size = 2**22
    env_cfg.sim.physx.gpu_heap_capacity = 2**22
    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        base = raw_env.unwrapped
        base.defer_reset = True
        base.skip_manager_obs_rew = True
        dev = torch.device(base.device)
        target = torch.tensor([0], dtype=torch.long, device=dev)
        extractor = CourtRawObsExtractor(base)
        raw_env.reset()
        base.scene.write_data_to_sim()
        base.sim.forward()

        checkpoint = torch.load(args_cli.checkpoint, map_location=dev, weights_only=False)
        hidden_dim = int(checkpoint.get("hidden_dim", 256))
        student = V3EndToEndGRUCore(feat_dim=E2E_FEAT_DIM, hidden_dim=hidden_dim, action_dim=E2E_ACTION_DIM).to(dev)
        student.load_state_dict(checkpoint["student_state_dict"], strict=True)
        critic = V3PrivilegedCritic(feat_dim=E2E_FEAT_DIM, hidden_dim=hidden_dim, priv_dim=PRIV_CRITIC_EXTRA_DIM).to(
            dev
        )
        critic.load_state_dict(checkpoint["critic_state_dict"], strict=True)
        ref_actor = _clone_frozen_actor(student, dev)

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

        def _std() -> torch.Tensor:
            return torch.exp(student.log_std.clamp(min_log_std, max_log_std))

        actor_net_params = [
            parameter
            for name, parameter in student.named_parameters()
            if not name.startswith("aux_head.") and name != "log_std"
        ]
        actor_params = actor_net_params + [student.log_std]
        actor_opt = torch.optim.AdamW(
            [
                {"params": actor_net_params, "weight_decay": 1e-5},
                {
                    "params": [student.log_std],
                    "weight_decay": 0.0,
                    "lr": 0.0 if args_cli.freeze_log_std else args_cli.lr_actor,
                },
            ],
            lr=args_cli.lr_actor,
        )
        critic_opt = torch.optim.AdamW(critic.parameters(), lr=args_cli.lr_critic, weight_decay=1e-4)
        if args_cli.resume_optimizer:
            try:
                actor_opt.load_state_dict(checkpoint["actor_opt_state_dict"])
                critic_opt.load_state_dict(checkpoint["critic_opt_state_dict"])
            except KeyError as exc:
                raise ValueError("--resume_optimizer requires a full Phase-2 optimizer checkpoint") from exc
            for group in actor_opt.param_groups:
                group["lr"] = args_cli.lr_actor
            actor_opt.param_groups[1]["lr"] = 0.0 if args_cli.freeze_log_std else args_cli.lr_actor
            for group in critic_opt.param_groups:
                group["lr"] = args_cli.lr_critic
        aux_opt = (
            torch.optim.AdamW(student.aux_head.parameters(), lr=1e-4, weight_decay=1e-4)
            if args_cli.aux_ballistic_coef > 0.0
            else None
        )

        def _features_priv(raw: torch.Tensor, last_a: torch.Tensor, side: torch.Tensor):
            feats, _ = preprocess_raw_115_to_140(raw, last_a)
            priv = build_privileged_critic_feats(
                base,
                target,
                side,
                feats[:, 125:128],
                feats[:, 128:131],
                feats[:, 14:17],
                torch.atan2(feats[:, 21], feats[:, 20]),
                feats[:, 2],
                feats[:, 8:11],
                feats[:, 112:115],
                feats[:, 122:125],
            )
            return feats, priv

        def _raw_for_case(resets: torch.Tensor) -> torch.Tensor:
            return torch.stack((extractor.build_raw_115(0, resets), extractor.build_raw_115(1, resets)), dim=1)

        def _restore(case: FailureCase) -> None:
            restore_court_state(base, case.state, court_ids=target, reset_sim=args_cli.restore_hard_reset)

        def _extra_writer(case: FailureCase, step: int) -> None:
            if step < case.length and case.extra_scene_writes[step]:
                base.scene.write_data_to_sim()
                base.sim.forward()

        def _update_min_distance(case: FailureCase, minimum: torch.Tensor) -> torch.Tensor:
            if bool(base.just_hit[0, 1 - case.learner_side]):
                minimum.fill_(9.9)
            origin = base.scene.env_origins[target]
            shuttle = base._shuttle.data.root_pos_w[target] - origin
            sign = 1.0 if case.learner_side == 0 else -1.0
            if bool(((shuttle[:, 0] * sign) < 0.0)[0]):
                racket = (
                    base._robots[case.learner_side].data.body_link_pos_w[
                        target, extractor._sweet_ids[case.learner_side]
                    ]
                    - origin
                )
                distance = (racket - shuttle).norm(dim=-1)
                minimum = torch.minimum(minimum, distance)
            return minimum

        def _attribute_case(
            case: FailureCase,
            fell: torch.Tensor,
            done: torch.Tensor,
            tout: torch.Tensor,
            minimum: torch.Tensor,
        ) -> object:
            side_tensor = torch.tensor([case.learner_side], dtype=torch.long, device=dev)
            return attribute_own_failures(
                done_mask=done,
                tout_mask=tout,
                rally_loser=base.rally_loser[target],
                learner_side=side_tensor,
                learner_fell=fell[:, case.learner_side],
                serve_height_fault=base.serve_height_fault[target],
                double_hit_fault=base.double_hit_fault[target],
                out_fault=base.out_fault[target],
                net_fault=base.net_fault[target],
                shuttle_landed=base.shuttle_landed[target],
                last_hitter=base.last_hitter[target],
                racket_distance=minimum,
                max_racket_distance=float(case.metadata.get("miss_max_dist", 1.5)),
            )

        def _fall_state(fell: torch.Tensor, side: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            robot = base._robots[side].data
            height = robot.root_pos_w[target, 2] - base.scene.env_origins[target, 2]
            tilt = torch.acos((-robot.projected_gravity_b[target, 2]).clamp(-1.0, 1.0))
            already = fell[:, side]
            newly = (~already) & ((height < 0.45) | (tilt > 1.25))
            fell[:, side] |= newly
            return newly, height, tilt, already

        @torch.no_grad()
        def _validate_source(case: FailureCase) -> tuple[bool, str]:
            """Require the original failure type and contact at the original boundaries."""
            _restore(case)
            if case.window_kind == "rally_start" and case.failure_kind == "missed_return":
                if int(base.initial_hitter[0]) != case.learner_side or int(base.hit_count[0, case.learner_side]) != 0:
                    return False, "invalid_opening_miss"
            fell = case.court_fell.clone()
            minimum = case.min_racket_distance.clone()
            contact_seen = -1
            for step in range(case.length):
                both = case.action_both[step].to(dev).unsqueeze(0)
                raw_env.step(flatten_dual_actions(both))
                _extra_writer(case, step)
                if bool(base.just_hit[0, case.learner_side]):
                    contact_seen = step
                minimum = _update_min_distance(case, minimum)
                newly, _, _, _ = _fall_state(fell, case.learner_side)
                if bool(newly[0]):
                    if case.failure_kind == "fall":
                        return step == case.length - 1, f"new_fall@{step}"
                    if contact_seen < 0:
                        return False, f"precontact_fall@{step}"
                    # Shot cases only learn through first contact. A later robot
                    # pose difference is irrelevant if contact and shuttle outcome
                    # still reproduce exactly at the recorded boundaries.
                if case.failure_kind == "fall" and bool(fell[0, case.learner_side]):
                    return False, f"already_fallen@{step}"
                term = base.rally_resolved[target] | base.reset_terminated[target]
                tout = (~term) & base.reset_time_outs[target]
                done = term | tout
                failure = _attribute_case(case, fell, done, tout, minimum)
                kind = failure_kind_from_attribution(failure, 0)
                if kind is not None:
                    if kind != case.failure_kind:
                        return False, f"failure_mismatch:{kind}@{step}"
                    timing_error = abs(step - (case.length - 1))
                    timing_tolerance = (
                        args_cli.source_outcome_tolerance
                        if case.window_kind == "opponent_hit"
                        and case.failure_kind in CONTACT_OUTCOME_KINDS
                        and contact_seen >= 0
                        else 0
                    )
                    if timing_error > timing_tolerance:
                        return False, f"outcome_timing:{kind}@{step}"
                    if case.window_kind == "opponent_hit":
                        if case.failure_kind in CONTACT_OUTCOME_KINDS and contact_seen != case.learner_contact_offset:
                            return False, f"contact_mismatch:{contact_seen}!={case.learner_contact_offset}"
                    if case.failure_kind == "missed_return" and contact_seen >= 0:
                        return False, f"miss_has_contact:{contact_seen}"
                    return True, "ok"
                if bool(done[0]):
                    return False, f"unattributed_done@{step}"
            return False, f"no_terminal_failure:contact={contact_seen}"

        @torch.no_grad()
        def _run_branch(case: FailureCase, old_std_active: torch.Tensor) -> tuple[dict, bool, bool, int, int]:
            _restore(case)
            side_tensor = torch.tensor([case.learner_side], dtype=torch.long, device=dev)
            h = case.learner_h.clone()
            ref_h = case.ref_h.clone()
            last_a = case.learner_last_a.clone()
            resets = case.court_reset.clone()
            fell = case.court_fell.clone()
            minimum = case.min_racket_distance.clone()
            branch_steps = (
                max(case.length, args_cli.fall_recovery_steps) if case.failure_kind == "fall" else case.length
            )
            horizon = max(pool.max_event_steps, args_cli.fall_recovery_steps)
            batch = 1
            rb = {
                "feats": torch.zeros((horizon, batch, E2E_FEAT_DIM), device=dev),
                "priv": torch.zeros((horizon, batch, PRIV_CRITIC_EXTRA_DIM), device=dev),
                "resets": torch.zeros((horizon, batch), dtype=torch.bool, device=dev),
                "actions": torch.zeros((horizon, batch, E2E_ACTION_DIM), device=dev),
                "old_mu": torch.zeros((horizon, batch, E2E_ACTION_DIM), device=dev),
                "logp": torch.zeros((horizon, batch), device=dev),
                "values": torch.zeros((horizon, batch), device=dev),
                "rewards": torch.zeros((horizon, batch), device=dev),
                "dones": torch.zeros((horizon, batch), dtype=torch.bool, device=dev),
                "ref_mu": torch.zeros((horizon, batch, E2E_ACTION_DIM), device=dev),
                "mask": torch.zeros((horizon, batch), dtype=torch.bool, device=dev),
            }
            success = False
            had_failure = False
            stable_run = 0
            stable_target = args_cli.fall_recovery_steps
            first_contact_step = -1
            valid_steps = 0
            physical_steps = 0
            prev_eps = torch.zeros((1, len(active_idx)), device=dev)
            ar1_rho = torch.full((1,), float(args_cli.branch_ar1_rho), device=dev)
            for step in range(branch_steps):
                physical_steps = step + 1
                raw_both = _raw_for_case(resets)
                raw = raw_both[target, side_tensor]
                la = torch.where(resets.unsqueeze(-1), torch.zeros_like(last_a), last_a)
                feats, priv = _features_priv(raw, la, side_tensor)
                mu, h_next, _ = student.step_features(feats, h, resets)
                value = critic(student.obs_norm(feats), student.gru_ln(h_next), priv)
                ref_mu, ref_h_next, _ = ref_actor.step_features(feats, ref_h, resets)
                if args_cli.branch_ar1_rho > 0.0:
                    latent, act, logp, prev_eps = sample_ar1_clipped_gaussian(
                        mu, old_std_active, active_idx, prev_eps, ar1_rho, (step == 0) | resets
                    )
                else:
                    latent, act, logp = sample_clipped_gaussian(mu, old_std_active, active_idx)
                tape_step = min(step, case.length - 1)
                both = case.action_both[tape_step].clone().unsqueeze(0)
                both[:, case.learner_side] = act
                smooth = args_cli.smooth_coef * (act - last_a).square().sum(dim=-1) * (~resets).float()

                raw_env.step(flatten_dual_actions(both))
                _extra_writer(case, step)
                minimum = _update_min_distance(case, minimum)
                rew = smooth.clone()
                newly, height, tilt, _ = _fall_state(fell, case.learner_side)
                rew += args_cli.fall_penalty * newly.float()
                term = base.rally_resolved[target] | base.reset_terminated[target]
                tout = (~term) & base.reset_time_outs[target]
                done = term | tout
                failure = _attribute_case(case, fell, done, tout, minimum)
                rew += rally_win_loss_reward(
                    failure.won,
                    failure.lost,
                    fell[:, case.learner_side],
                    win_reward=args_cli.win_reward,
                    void_win_on_fall=True,
                )
                foul = base.serve_height_fault[target] | base.double_hit_fault[target]
                rew += args_cli.fault_penalty * (failure.lost & foul).float()
                rew += args_cli.out_penalty * (failure.lost & base.out_fault[target]).float()
                rew += args_cli.net_penalty * (failure.lost & base.net_fault[target]).float()
                own_side = own_side_landing_loss(
                    base.shuttle_landed[target],
                    base.rally_loser[target],
                    base.last_hitter[target],
                    foul | base.out_fault[target] | base.net_fault[target],
                )
                rew += args_cli.own_side_landing_penalty * (failure.lost & own_side).float()

                clean_hit = torch.zeros(1, dtype=torch.bool, device=dev)
                learner_hit = base.just_hit[target, case.learner_side]
                if bool(learner_hit[0]):
                    origin = base.scene.env_origins[target]
                    pos = (base._shuttle.data.root_pos_w[target] - origin).clone()
                    vel = base._shuttle.data.root_lin_vel_w[target].clone()
                    sign = 1.0 if case.learner_side == 0 else -1.0
                    pos[:, :2] *= sign
                    vel[:, :2] *= sign
                    _, shot_info = outgoing_shot_quality_reward(pos, vel)
                    clean_hit = shot_info["clean_legal"] & ~foul
                    if first_contact_step < 0:
                        first_contact_step = step

                had_failure = had_failure or bool(newly[0]) or bool(failure.any[0])
                if case.failure_kind == "fall":
                    stable = (height >= 0.50) & (tilt <= 0.65) & ~newly
                    stable_run = stable_run + 1 if bool(stable[0]) else 0

                actionable = is_actionable_branch_step(
                    window_kind=case.window_kind,
                    failure_kind=case.failure_kind,
                    step=step,
                    first_contact_step=first_contact_step,
                )
                if actionable:
                    valid_steps = step + 1
                is_last = step == branch_steps - 1
                success, terminal, outcome_reward = counterfactual_outcome(
                    failure_kind=case.failure_kind,
                    clean_legal_hit=bool(clean_hit[0]),
                    stable_run=stable_run,
                    stable_target=stable_target,
                    had_failure=had_failure,
                    is_last=is_last,
                    done=bool(done[0]),
                    newly_fell=bool(newly[0]),
                    own_failure=bool(failure.any[0]),
                    recovery_bonus=args_cli.recovery_bonus,
                    unrecovered_penalty=args_cli.unrecovered_penalty,
                )
                rew += outcome_reward

                if actionable:
                    rb["feats"][step] = feats
                    rb["priv"][step] = priv
                    rb["resets"][step] = resets
                    rb["actions"][step] = latent
                    rb["old_mu"][step] = mu
                    rb["logp"][step] = logp
                    rb["values"][step] = value
                    rb["rewards"][step] = rew
                    rb["ref_mu"][step] = ref_mu
                    rb["mask"][step] = True
                    rb["dones"][step] = terminal
                elif terminal:
                    # The outgoing ball is already beyond learner control. Assign
                    # its adjudicated result to contact and exclude later actions.
                    rb["rewards"][first_contact_step] += rew - smooth
                    rb["dones"][first_contact_step] = True
                    valid_steps = first_contact_step + 1
                h = h_next.detach()
                ref_h = ref_h_next.detach()
                last_a = act.detach()
                resets = torch.zeros_like(resets)
                if terminal:
                    break
            rb["h0"] = case.learner_h.clone()
            rb["next_value"] = torch.zeros(1, device=dev)
            return rb, success, had_failure, valid_steps, physical_steps

        review_events: list[dict] = []

        def _source_case(original_case: FailureCase) -> FailureCase | None:
            case = original_case.to(dev)
            if not original_case.validated:
                source_valid, rejection_reason = _validate_source(case)
                if not source_valid:
                    print(f"[CF-V3] reject {case.case_id}: {rejection_reason}", flush=True)
                    pool.discard(original_case.case_id)
                    return None
                original_case.validated = True
            return case

        def _independent_evaluate(
            original_case: FailureCase, *, phase: str, step: int, schedule: bool = True
        ) -> dict | None:
            """Score fresh branches and update review state without an optimizer step."""
            case = _source_case(original_case)
            if case is None:
                return None
            eval_std = _std().detach()[active_idx]
            eval_successes = 0
            for _ in range(args_cli.review_branches):
                _, branch_success, _, _, _ = _run_branch(case, eval_std)
                eval_successes += int(branch_success)
            event = pool.record_evaluation(
                original_case.case_id,
                step=step,
                successes=eval_successes,
                branches=args_cli.review_branches,
                pass_rate=args_cli.review_pass_rate,
                strong_rate=args_cli.review_strong_rate,
                initial_interval=args_cli.review_initial_interval,
                growth=args_cli.review_growth,
                max_interval=args_cli.review_max_interval,
                schedule=schedule,
            )
            event["phase"] = phase
            event["split"] = original_case.split
            review_events.append(event)
            schedule_text = (
                f"state={event['state']} interval={event['interval']} due={event['next_due_step']} "
                f"lapses={event['lapses']}"
                if event["scheduled"]
                else "held_out(no reschedule)"
            )
            print(
                f"[CF-V3-REVIEW] phase={phase} case={case.case_id} "
                f"recovery={eval_successes}/{args_cli.review_branches} pass={event['passed']} {schedule_text}",
                flush=True,
            )
            return event

        def _with_schedule_metrics(metrics: dict, now: int, events: list[dict]) -> dict:
            for phase in ("review", "baseline", "post_train", "held_out"):
                selected = [event for event in events if event["phase"] == phase]
                metrics[f"Counterfactual/{phase}_evaluations"] = float(len(selected))
                metrics[f"Counterfactual/{phase}_pass_rate"] = sum(event["passed"] for event in selected) / max(
                    1, len(selected)
                )
            for key, value in pool.stats(now).items():
                metrics[f"FailurePool/{key}"] = float(value)
            return metrics

        def _with_exploration_metrics(metrics: dict, events: list[dict]) -> dict:
            arms = EXPLORATION_ARM_NAMES if args_cli.exploration_policy in ("balanced", "ucb") else ("fixed",)
            for arm in arms:
                selected = [event for event in events if event["arm"] == arm]
                metrics[f"Counterfactual/exploration/{arm}_branches"] = float(len(selected))
                metrics[f"Counterfactual/exploration/{arm}_recovery_rate"] = sum(
                    event["success"] for event in selected
                ) / max(1, len(selected))
            return metrics

        t_start = time.time()
        iteration_history: list[dict] = []
        exploration_events: list[dict] = []
        final_metrics = {}
        for iteration in range(args_cli.iterations):
            student.eval()
            critic.eval()
            schedule_now = args_cli.schedule_step + iteration
            event_start = len(review_events)
            exploration_event_start = len(exploration_events)
            source_rejected = 0
            if not args_cli.eval_only:
                review_candidates = [
                    (case, "review", True)
                    for case in pool.due_reviews(
                        schedule_now, args_cli.review_cases_per_iter, seed=args_cli.seed + iteration
                    )
                ]
                review_candidates.extend(
                    (case, "baseline", True)
                    for case in pool.new_cases(args_cli.review_cases_per_iter, seed=args_cli.seed + 10007 + iteration)
                )
                if args_cli.held_out_interval > 0 and schedule_now % args_cli.held_out_interval == 0:
                    review_candidates.extend(
                        (case, "held_out", False)
                        for case in pool.held_out_cases(
                            args_cli.held_out_cases_per_iter, seed=args_cli.seed + 20011 + iteration
                        )
                    )
                for original_case, phase, schedule in review_candidates:
                    if _independent_evaluate(original_case, phase=phase, step=schedule_now, schedule=schedule) is None:
                        source_rejected += 1
                pool.save(output_pool)

            fixed_scale = torch.ones_like(student.log_std)
            fixed_scale[leg_idx] = args_cli.branch_leg_std_scale
            fixed_scale[upper_idx] = args_cli.branch_upper_std_scale
            base_scale = torch.ones_like(student.log_std)
            upper_scale = base_scale.clone()
            upper_scale[upper_idx] = args_cli.branch_upper_std_scale
            leg_scale = base_scale.clone()
            leg_scale[leg_idx] = args_cli.branch_leg_std_scale
            both_scale = base_scale.clone()
            both_scale[leg_idx] = args_cli.branch_leg_std_scale
            both_scale[upper_idx] = args_cli.branch_upper_std_scale
            exploration_scales = {
                "fixed": fixed_scale,
                "base": base_scale,
                "upper": upper_scale,
                "leg": leg_scale,
                "both": both_scale,
            }
            selected = pool.sample(
                args_cli.cases_per_iter,
                seed=args_cli.seed + iteration,
                include_review=args_cli.eval_only,
                require_evaluation=not args_cli.eval_only,
            )
            valid_cases = []
            batches = []
            successes = 0
            own_errors = 0
            valid_transition_count = 0
            physical_transition_count = 0
            for original_case in selected:
                case = _source_case(original_case)
                if case is None:
                    source_rejected += 1
                    continue
                valid_cases.append(original_case)
                for branch_index in range(args_cli.branches):
                    if args_cli.exploration_policy == "ucb":
                        arm = pool.select_exploration_arm(
                            original_case.case_id,
                            ucb_coef=args_cli.exploration_ucb_coef,
                        )
                    elif args_cli.exploration_policy == "balanced":
                        arm = balanced_exploration_arm(branch_index)
                    else:
                        arm = "fixed"
                    behavior_scale = exploration_scales[arm]
                    old_std_active = (_std().detach() * behavior_scale)[active_idx].detach()
                    batch, success, had_failure, valid_steps, physical_steps = _run_branch(case, old_std_active)
                    batch["behavior_scale"] = behavior_scale[active_idx].detach().clone()
                    batch["behavior_std"] = old_std_active.clone()
                    batches.append(batch)
                    successes += int(success)
                    own_errors += int(had_failure)
                    valid_transition_count += valid_steps
                    physical_transition_count += physical_steps
                    event = {
                        "case_id": original_case.case_id,
                        "step": schedule_now,
                        "branch": branch_index,
                        "arm": arm,
                        "success": bool(success),
                    }
                    if args_cli.exploration_policy == "ucb" and not args_cli.eval_only:
                        event["stats"] = pool.record_exploration(
                            original_case.case_id,
                            arm,
                            success=success,
                            decay=args_cli.exploration_decay,
                        )
                    exploration_events.append(event)
            pool.mark_used(valid_cases)
            pool.save(output_pool)
            if not batches:
                final_metrics = _with_schedule_metrics(
                    {
                        "Counterfactual/branches": 0.0,
                        "Counterfactual/source_rejected": float(source_rejected),
                        "Counterfactual/n_actor_updates": 0.0,
                    },
                    schedule_now,
                    review_events[event_start:],
                )
                final_metrics = _with_exploration_metrics(final_metrics, exploration_events[exploration_event_start:])
                iteration_history.append(final_metrics)
                print(f"[CF-V3] iter {iteration}: no active source-valid cases; skip update", flush=True)
                continue

            keys = (
                "feats",
                "priv",
                "resets",
                "actions",
                "old_mu",
                "logp",
                "values",
                "rewards",
                "dones",
                "ref_mu",
                "mask",
            )
            data = {key: torch.cat([batch[key] for batch in batches], dim=1) for key in keys}
            h0 = torch.cat([batch["h0"] for batch in batches], dim=0)
            next_value = torch.cat([batch["next_value"] for batch in batches], dim=0)
            behavior_scales = torch.stack([batch["behavior_scale"] for batch in batches], dim=0)
            old_std_seqs = torch.stack([batch["behavior_std"] for batch in batches], dim=0)
            mask = data["mask"]
            for key in ("feats", "priv", "actions", "old_mu", "logp", "values", "rewards", "ref_mu"):
                if not bool(torch.isfinite(data[key][mask]).all().item()):
                    raise FloatingPointError(f"Non-finite valid counterfactual tensor: {key}")

            if args_cli.eval_only:
                final_metrics = {
                    "Counterfactual/cases": float(len(valid_cases)),
                    "Counterfactual/branches": float(len(batches)),
                    "Counterfactual/recovery_rate": successes / max(1, len(batches)),
                    "Counterfactual/own_error_rate": own_errors / max(1, len(batches)),
                    "Counterfactual/valid_transitions": float(valid_transition_count),
                    "Counterfactual/physical_transitions": float(physical_transition_count),
                    "Counterfactual/post_contact_masked": float(physical_transition_count - valid_transition_count),
                    "Counterfactual/source_rejected": float(source_rejected),
                    "Counterfactual/n_actor_updates": 0.0,
                    "Counterfactual/eval_only": 1.0,
                    "FailurePool/size": float(len(pool)),
                    "FailurePool/validated": float(pool.stats()["validated"]),
                }
                final_metrics = _with_schedule_metrics(final_metrics, schedule_now, review_events[event_start:])
                final_metrics = _with_exploration_metrics(final_metrics, exploration_events[exploration_event_start:])
                iteration_history.append(final_metrics)
                print(
                    f"[CF-V3-EVAL] iter {iteration} | cases={len(valid_cases)} branches={len(batches)} "
                    f"recovery={successes}/{len(batches)} ownErr={own_errors} updates=0 "
                    f"upper_std_x={args_cli.branch_upper_std_scale:g} leg_std_x={args_cli.branch_leg_std_scale:g}",
                    flush=True,
                )
                continue

            advantages, returns = compute_gae(
                data["rewards"],
                data["values"],
                data["dones"],
                next_value,
                gamma=args_cli.gamma,
                lam=args_cli.lam,
                sample_mask=mask,
            )
            data["adv"] = masked_whiten(advantages, mask)
            data["returns"] = returns
            n_seqs = mask.shape[1]
            student.train()
            critic.train()
            actor_updates = 0
            pi_loss_sum = 0.0
            vf_loss_sum = 0.0
            approx_kl_sum = 0.0
            early_stop = False
            for _epoch in range(args_cli.epochs):
                if early_stop:
                    break
                permutation = torch.randperm(n_seqs, device=dev)
                for start in range(0, n_seqs, args_cli.minibatch_seqs):
                    indices = permutation[start : start + args_cli.minibatch_seqs]
                    mb = {key: value[:, indices] for key, value in data.items()}
                    mb_mask = mb["mask"]
                    if not bool(mb_mask.any().item()):
                        continue
                    mu, h_norms, _, aux = student.forward_sequence(
                        mb["feats"], h0[indices], mb["resets"], return_aux=aux_opt is not None
                    )
                    values = critic(student.obs_norm(mb["feats"]).detach(), h_norms.detach(), mb["priv"])
                    old_values = mb["values"]
                    clipped_values = old_values + (values - old_values).clamp(-0.2, 0.2)
                    vf_element = 0.5 * torch.maximum(
                        (values - mb["returns"]).square(), (clipped_values - mb["returns"]).square()
                    )
                    vf_loss = masked_mean(vf_element, mb_mask)
                    critic_opt.zero_grad(set_to_none=True)
                    vf_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    critic_opt.step()

                    std_active = _std()[active_idx].unsqueeze(0) * behavior_scales[indices]
                    old_std_active = old_std_seqs[indices]
                    mb_rho = torch.full((len(indices),), float(args_cli.branch_ar1_rho), device=dev)
                    if args_cli.branch_ar1_rho > 0.0:
                        new_logp = ar1_sequence_log_prob(
                            mb["actions"][..., active_idx],
                            mu[..., active_idx],
                            std_active,
                            mb_rho,
                            mb["resets"],
                            mask=mb_mask,
                        )
                    else:
                        new_logp = gaussian_log_prob(mb["actions"][..., active_idx], mu[..., active_idx], std_active)
                    ratio = torch.exp((new_logp - mb["logp"]).clamp(-10.0, 10.0))
                    surrogate = torch.minimum(
                        mb["adv"] * ratio,
                        mb["adv"] * ratio.clamp(1.0 - args_cli.clip_param, 1.0 + args_cli.clip_param),
                    )
                    pi_loss = -masked_mean(surrogate, mb_mask)
                    with torch.no_grad():
                        if args_cli.branch_ar1_rho > 0.0:
                            kl = ar1_sequence_kl(
                                mb["old_mu"][..., active_idx],
                                mu[..., active_idx],
                                old_std_active,
                                mb_rho,
                                mb["resets"],
                                mask=mb_mask,
                            )
                        else:
                            kl = (
                                torch.log(std_active / old_std_active.clamp_min(1e-6))
                                + (old_std_active.square() + (mb["old_mu"][..., active_idx] - mu[..., active_idx]).square())
                                / (2.0 * std_active.square().clamp_min(1e-8))
                                - 0.5
                            ).sum(dim=-1)
                        kl_value = float(masked_mean(kl, mb_mask).item())
                    if kl_value > args_cli.target_kl * 5.0:
                        early_stop = True
                        break

                    difference = (mu - mb["ref_mu"]).square()
                    std_all = _std().detach()
                    leg_kl = masked_mean(
                        (0.5 * difference[..., leg_idx] / std_all[leg_idx].square().clamp_min(1e-6)).sum(dim=-1),
                        mb_mask,
                    )
                    upper_kl = masked_mean(
                        (0.5 * difference[..., upper_idx] / std_all[upper_idx].square().clamp_min(1e-6)).sum(dim=-1),
                        mb_mask,
                    )
                    head_mse = masked_mean(difference[..., head_idx].sum(dim=-1), mb_mask)
                    entropy = (0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(std_active)).mean(dim=0).sum()
                    total = (
                        pi_loss
                        + args_cli.kl_leg * leg_kl
                        + args_cli.kl_upper * upper_kl
                        + args_cli.head_anchor_coef * head_mse
                        - args_cli.entropy_coef * entropy
                    )
                    if aux is not None:
                        aux_loss, _ = compute_ballistic_aux_loss(aux, mb["priv"], sample_mask=mb_mask)
                        total = total + args_cli.aux_ballistic_coef * aux_loss
                    actor_opt.zero_grad(set_to_none=True)
                    if aux_opt is not None:
                        aux_opt.zero_grad(set_to_none=True)
                    total.backward()
                    if not all(
                        parameter.grad is None or bool(torch.isfinite(parameter.grad).all().item())
                        for parameter in actor_params
                    ):
                        raise FloatingPointError("Non-finite counterfactual actor gradient")
                    torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
                    actor_opt.step()
                    if aux_opt is not None:
                        torch.nn.utils.clip_grad_norm_(student.aux_head.parameters(), 1.0)
                        aux_opt.step()
                    actor_updates += 1
                    pi_loss_sum += float(pi_loss.item())
                    vf_loss_sum += float(vf_loss.item())
                    approx_kl_sum += kl_value

            student.eval()
            critic.eval()
            for original_case in valid_cases:
                if _independent_evaluate(original_case, phase="post_train", step=schedule_now) is None:
                    source_rejected += 1
            pool.save(output_pool)

            final_metrics = {
                "Counterfactual/cases": float(len(valid_cases)),
                "Counterfactual/branches": float(len(batches)),
                "Counterfactual/recovery_rate": successes / max(1, len(batches)),
                "Counterfactual/own_error_rate": own_errors / max(1, len(batches)),
                "Counterfactual/valid_transitions": float(valid_transition_count),
                "Counterfactual/physical_transitions": float(physical_transition_count),
                "Counterfactual/post_contact_masked": float(physical_transition_count - valid_transition_count),
                "Counterfactual/source_rejected": float(source_rejected),
                "Counterfactual/pi_loss": pi_loss_sum / max(1, actor_updates),
                "Counterfactual/vf_loss": vf_loss_sum / max(1, actor_updates),
                "Counterfactual/approx_kl": approx_kl_sum / max(1, actor_updates),
                "Counterfactual/n_actor_updates": float(actor_updates),
                "FailurePool/size": float(len(pool)),
                "FailurePool/validated": float(pool.stats()["validated"]),
            }
            final_metrics = _with_schedule_metrics(final_metrics, schedule_now, review_events[event_start:])
            final_metrics = _with_exploration_metrics(final_metrics, exploration_events[exploration_event_start:])
            iteration_history.append(final_metrics)
            explore_text = ""
            if args_cli.exploration_policy in ("balanced", "ucb"):
                current_exploration = exploration_events[exploration_event_start:]
                explore_text = " explore=" + ",".join(
                    f"{arm}:{sum(event['success'] for event in current_exploration if event['arm'] == arm)}"
                    f"/{sum(event['arm'] == arm for event in current_exploration)}"
                    for arm in EXPLORATION_ARM_NAMES
                )
            print(
                f"[CF-V3] iter {iteration} | cases={len(valid_cases)} branches={len(batches)} "
                f"recovery={successes}/{len(batches)} ownErr={own_errors} "
                f"updates={actor_updates} rejected={source_rejected} "
                f"masked_post_contact={physical_transition_count - valid_transition_count}{explore_text}",
                flush=True,
            )

        final_checkpoint = output_dir / "model_final.pt"
        _save_checkpoint(
            final_checkpoint,
            int(checkpoint.get("iteration", 0)),
            hidden_dim=hidden_dim,
            student_state_dict=student.state_dict(),
            critic_state_dict=critic.state_dict(),
            actor_opt_state_dict=actor_opt.state_dict(),
            critic_opt_state_dict=critic_opt.state_dict(),
            metrics=final_metrics,
        )
        export_meta = None
        if args_cli.export_dir:
            export_meta = export_checkpoint_to_dir(
                final_checkpoint,
                Path(args_cli.export_dir).expanduser().resolve(),
                stage_label="v3_counterfactual_failure_specialist",
                write_zip=True,
            )
        summary = {
            "source_checkpoint": str(Path(args_cli.checkpoint).resolve()),
            "source_failure_pool": str(Path(args_cli.failure_pool).resolve()),
            "output_failure_pool": str(output_pool),
            "final_metrics": final_metrics,
            "iteration_history": iteration_history,
            "review_events": review_events,
            "exploration_events": exploration_events,
            "pool_stats": pool.stats(args_cli.schedule_step + args_cli.iterations - 1),
            "config": {key: value for key, value in vars(args_cli).items() if key != "hydra_args"},
            "export": export_meta,
            "elapsed_sec": time.time() - t_start,
        }
        (output_dir / "counterfactual_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[CF-V3] DONE -> {final_checkpoint}", flush=True)
    finally:
        raw_env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    simulation_app.close()
    os._exit(0)
