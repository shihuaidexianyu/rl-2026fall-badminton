"""Phase 2: End-to-End 1 ms PhysX Recurrent PFSP PPO Fine-Tuning of Pure Single-GRU (``be2e_v3``).

Initializes all 870K parameters from Phase 1 DAgger (frozen RunningMeanStd), warms up the asymmetric
privileged Critic for 10 iterations, then jointly fine-tunes the entire pure-GRU network on 4,096 real
1 ms x 20 PhysX courts against a 4-way PFSP opponent pool:
  - 35% Latest Self-Play
  - 25% PFSP Historical V3 Snapshots (prioritized by (1 - win_rate)^2)
  - 20% Frozen V2-50Hz Teacher
  - 20% Frozen V1 Champion (be2e_s3_physx_alphago_iter75)

Uses gentle behavior-anchor regularization to the frozen Phase-1 distilled actor so 0% serve/double-hit
legality and upright stability stay intact while unlocking full 23-DoF whole-body coordination.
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
parser.add_argument("--init_checkpoint", required=True, help="Phase 1 DAgger checkpoint (.pt).")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=142)
parser.add_argument("--max_iterations", type=int, default=120)
parser.add_argument("--critic_warmup_iters", type=int, default=8)
parser.add_argument(
    "--resume_critic_warmup_iters",
    type=int,
    default=0,
    help="Additional critic-only warmup iterations immediately after --resume (useful when changing rewards).",
)
parser.add_argument("--horizon", type=int, default=128, help="Rollout steps per iter (must be multiple of chunk_len).")
parser.add_argument("--chunk_len", type=int, default=32)
parser.add_argument("--epochs", type=int, default=4)
parser.add_argument("--minibatch_seqs", type=int, default=2048)
parser.add_argument("--gamma", type=float, default=0.996)
parser.add_argument("--lam", type=float, default=0.97)
parser.add_argument("--clip_param", type=float, default=0.12)
parser.add_argument("--lr_actor", type=float, default=5e-6)
parser.add_argument("--lr_actor_min", type=float, default=1e-6)
parser.add_argument("--lr_actor_max", type=float, default=1.5e-5)
parser.add_argument("--lr_critic", type=float, default=5e-4)
parser.add_argument("--init_std_leg", type=float, default=0.032)
parser.add_argument("--init_std_upper", type=float, default=0.055)
parser.add_argument(
    "--init_std_head", type=float, default=0.0, help="Unused: head joints are deterministic & excluded from PPO."
)
parser.add_argument(
    "--override_std_on_resume",
    action="store_true",
    help="Reset student.log_std to init_std_leg/upper after loading --resume.",
)
parser.add_argument(
    "--override_lr_on_resume",
    action="store_true",
    help="Reset actor LR to --lr_actor after loading --resume.",
)
parser.add_argument("--entropy_coef", type=float, default=0.0005)
parser.add_argument("--kl_anchor_leg_start", type=float, default=0.015)
parser.add_argument("--kl_anchor_leg_end", type=float, default=0.004)
parser.add_argument("--kl_anchor_upper_start", type=float, default=0.005)
parser.add_argument("--kl_anchor_upper_end", type=float, default=0.0005)
parser.add_argument(
    "--ref_anchor_mode",
    choices=("init", "resume"),
    default="init",
    help="Which checkpoint initializes the frozen KL reference anchor: Phase-1 init or resumed checkpoint.",
)
parser.add_argument(
    "--ref_refresh_interval",
    type=int,
    default=0,
    help="If > 0, refresh the KL reference anchor to the live student every N healthy iterations.",
)
parser.add_argument("--head_anchor_coef", type=float, default=2.0)
parser.add_argument("--target_kl", type=float, default=0.012)
parser.add_argument("--frac_self", type=float, default=0.35, help="Court fraction for latest self-play opponent.")
parser.add_argument("--frac_hist", type=float, default=0.25, help="Court fraction for PFSP historical snapshots.")
parser.add_argument("--frac_v2", type=float, default=0.20, help="Court fraction for frozen V2-50Hz opponent.")
parser.add_argument("--frac_v1", type=float, default=0.20, help="Court fraction for frozen V1 champion opponent.")
parser.add_argument(
    "--frac_coach",
    type=float,
    default=0.0,
    help="Court fraction for the opt-in Super-V2 coach opponent (0.0 disables the coach entirely).",
)
parser.add_argument(
    "--enable_coach_buff",
    action="store_true",
    help="Enable the training-only 4-layer Super-V2 coach buff on the --frac_coach courts.",
)
parser.add_argument("--coach_init_level", type=float, default=0.50, help="Initial coach difficulty in [0, 1].")
parser.add_argument("--coach_v_cap_min", type=float, default=1.95, help="Coach horizontal speed cap at level 0 (m/s).")
parser.add_argument("--coach_v_cap_max", type=float, default=2.55, help="Coach horizontal speed cap at level 1 (m/s).")
parser.add_argument("--coach_aim_alpha", type=float, default=1.0, help="Blend of aimed vs raw launch velocity [0, 1].")
parser.add_argument(
    "--coach_max_aim_angle_deg",
    type=float,
    default=0.0,
    help="Max 3D launch deflection from raw physics in degrees (0 disables angle bound; e.g. 14.0 for natural polish).",
)
parser.add_argument(
    "--coach_max_aim_speed_rel",
    type=float,
    default=0.0,
    help="Max relative launch speed change vs raw physics (0 disables speed bound; e.g. 0.22 for natural polish).",
)
parser.add_argument(
    "--coach_num_candidates",
    type=int,
    default=4,
    help="Number of vectorized inverse-RK4 candidate targets scored per coach contact (e.g. 8 for in-cone search).",
)
parser.add_argument(
    "--coach_champion_frac",
    type=float,
    default=0.0,
    help=(
        "Fraction of --frac_coach courts driven by Champion-VR+ (best RL policy body with zero kinematic velocity "
        "assist + natural bounded VR+ weakness aiming); remaining coach courts run upgraded V2-VR+."
    ),
)
parser.add_argument(
    "--coach_anti_pos_prob", type=float, default=0.30, help="Fraction of coach shots biasing away from the learner."
)
parser.add_argument(
    "--coach_target_win_lo", type=float, default=0.32, help="Lower win-rate edge of the challenge band."
)
parser.add_argument(
    "--coach_target_win_hi", type=float, default=0.58, help="Upper win-rate edge of the challenge band."
)
parser.add_argument(
    "--coach_failure_capture",
    action="store_true",
    help=(
        "Also instrument coach courts for failure capture. OFF by default because the coach buff is applied "
        "outside the recorded action tape and therefore cannot be replayed bit-exactly."
    ),
)
parser.add_argument("--win_reward", type=float, default=1.0)
parser.add_argument(
    "--void_win_on_fall",
    action="store_true",
    help="Zero out +win_reward on rallies where the learner fell so winning falls never yield positive reward.",
)
parser.add_argument("--fault_penalty", type=float, default=-0.50)
parser.add_argument("--out_penalty", type=float, default=-0.12)
parser.add_argument("--net_penalty", type=float, default=-0.05)
parser.add_argument("--fall_penalty", type=float, default=-0.25)
parser.add_argument(
    "--own_side_landing_penalty",
    type=float,
    default=0.0,
    help="Additional loss penalty when the learner's shot lands on its own half without another fault call.",
)
parser.add_argument(
    "--tilt_margin_rad", type=float, default=0.65, help="Deadzone trunk tilt (rad) before dense penalty."
)
parser.add_argument("--tilt_margin_coef", type=float, default=0.0, help="Dense pre-fall tilt penalty coef (<= 0).")
parser.add_argument(
    "--height_margin_m", type=float, default=0.50, help="Deadzone root height (m) before dense penalty."
)
parser.add_argument(
    "--height_margin_coef", type=float, default=0.0, help="Dense pre-fall low-height penalty coef (<= 0)."
)
parser.add_argument(
    "--brake_angvel_coef", type=float, default=0.0, help="Dense leaning ang-vel spike penalty coef (<= 0)."
)
parser.add_argument(
    "--serve_margin_height", type=float, default=1.08, help="Safe serve contact height (m) before margin penalty."
)
parser.add_argument(
    "--serve_margin_coef", type=float, default=0.0, help="One-shot legal serve near-1.15m penalty coef (<= 0)."
)
parser.add_argument(
    "--serve_approach_coef",
    type=float,
    default=0.0,
    help="Per-second racket-to-shuttle distance shaping before the server's first contact (<= 0).",
)
parser.add_argument(
    "--clean_shot_bonus",
    type=float,
    default=0.0,
    help="Zero-delay bonus on learner contact for clean in-bounds crossing (>= 0).",
)
parser.add_argument(
    "--clean_shot_max_hits",
    type=int,
    default=8,
    help="Max learner hits per rally eligible for +clean_shot_bonus (0 = unlimited).",
)
parser.add_argument(
    "--placement_bonus",
    type=float,
    default=0.0,
    help="Small gated reward for legal outgoing shots into opponent-conditioned open court (>= 0).",
)
parser.add_argument(
    "--shot_net_margin_m", type=float, default=0.16, help="Safe net-crossing clearance (m) before shot-contact penalty."
)
parser.add_argument(
    "--shot_net_margin_coef", type=float, default=0.0, help="Zero-delay net-clearance margin penalty coef (<= 0)."
)
parser.add_argument(
    "--shot_side_margin_m", type=float, default=0.30, help="Safe sideline inset (m) before shot-contact penalty."
)
parser.add_argument(
    "--shot_base_margin_m", type=float, default=0.30, help="Safe baseline inset (m) before shot-contact penalty."
)
parser.add_argument(
    "--shot_out_margin_coef", type=float, default=0.0, help="Zero-delay sideline/baseline margin penalty coef (<= 0)."
)
parser.add_argument(
    "--shot_own_side_coef", type=float, default=0.0, help="Zero-delay own-side drop/shank penalty coef (<= 0)."
)
parser.add_argument(
    "--wide_fh_save_bonus",
    type=float,
    default=0.0,
    help="Extra bonus for cleanly returning right-forehand (y < -1.0m) wide balls (>= 0).",
)
parser.add_argument(
    "--wide_bh_save_bonus",
    type=float,
    default=0.0,
    help="Extra bonus for cleanly returning left-backhand (y > +1.0m) wide balls (>= 0).",
)
parser.add_argument(
    "--miss_prox_coef", type=float, default=0.0, help="Terminal standing-miss racket-distance penalty coef (<= 0)."
)
parser.add_argument(
    "--miss_prox_fh_mult", type=float, default=1.5, help="Forehand (y < -0.9m) weight multiplier for miss_prox_coef."
)
parser.add_argument(
    "--miss_prox_bh_mult", type=float, default=1.0, help="Backhand (y > +0.9m) weight multiplier for miss_prox_coef."
)
parser.add_argument(
    "--eval_own_err_weight",
    type=float,
    default=0.0,
    help="Penalty weight on (own_net+own_out+own_onside) in model_best selection score (>= 0).",
)
parser.add_argument(
    "--eval_v2_weight",
    type=float,
    default=0.50,
    help="Weight of win_v2 in win_term when both V1 and V2 courts are active (0..1).",
)
parser.add_argument(
    "--aux_ballistic_coef",
    type=float,
    default=0.0,
    help="Weight of training-only 4-D physics aux_head loss (land_xy, t_land, should_hit); dropped at export.",
)
parser.add_argument("--smooth_coef", type=float, default=-0.0001)
parser.add_argument("--pre_rollout_steps", type=int, default=150, help="Steady-state desync steps before iter 0.")
parser.add_argument(
    "--det_eval_interval", type=int, default=15, help="Periodic zero-noise eval interval (0 to disable)."
)
parser.add_argument("--det_eval_steps", type=int, default=200, help="Steps per zero-noise deterministic evaluation.")
parser.add_argument("--max_snapshots", type=int, default=12)
parser.add_argument(
    "--fixed_init_benchmark", action="store_true",
    help="Keep the init actor as the sole history opponent and champion Coach body; score against its unassisted courts.",
)
parser.add_argument(
    "--rated_coach_checkpoint", help="Freeze this rated league member as champion Coach; use the supplied league history pool."
)
parser.add_argument(
    "--kl_schedule_range", nargs=2, type=int, metavar=("START", "END"),
    help="Global iteration range for KL annealing across rated league blocks.",
)
parser.add_argument("--archive_interval", type=int, default=15)
parser.add_argument("--save_interval", type=int, default=20)
parser.add_argument("--log_dir", default="/personal_fast_storage/BadmintonLab-Game/logs/be2e_v3/v3_pfsp_rl_gru")
parser.add_argument("--export_dir", default="/personal_fast_storage/BadmintonLab-Game/outputs/export_v3/v3_final_e2e")
parser.add_argument(
    "--skip_export",
    action="store_true",
    help="Skip optional TorchScript export/verification; still write the full RL checkpoint and phase2 summary.",
)
parser.add_argument(
    "--v1_checkpoint",
    default="/personal_fast_storage/BadmintonLab-Game/outputs/submissions/ready_to_submit/v1_be2e_iter75/policy.pt",
)
parser.add_argument("--resume", default=None, help="Optional Phase 2 RL checkpoint to resume from.")
parser.add_argument(
    "--history_checkpoint",
    action="append",
    default=[],
    help="Seed a PFSP historical opponent from a saved V3 checkpoint. May be repeated.",
)
parser.add_argument(
    "--eval_resume_baseline",
    action="store_true",
    help="Measure the starting checkpoint with the current number of courts and opponents.",
)
parser.add_argument(
    "--eval_resume_only",
    action="store_true",
    help="Evaluate a resumed checkpoint from a fresh start and record losses by opponent.",
)
parser.add_argument(
    "--failure_pool_path",
    default="",
    help="Enable local failure capture and persist this cross-iteration pool (empty disables).",
)
parser.add_argument(
    "--failure_capture_courts", type=int, default=16, help="Instrumented courts, stratified by opponent."
)
parser.add_argument("--failure_pool_size", type=int, default=0, help="Retention cap; 0 keeps all validated cases.")
parser.add_argument(
    "--failure_held_out_fraction",
    type=float,
    default=0.1,
    help="Fraction of source court/iteration groups reserved for evaluation only.",
)
parser.add_argument("--failure_events_per_iter", type=int, default=8)
parser.add_argument(
    "--failure_max_event_steps",
    "--rewind_steps",
    dest="failure_max_event_steps",
    type=int,
    default=128,
    help="Safety cap for a complete opponent-hit/rally event window at 50 Hz (not a failure-backward offset).",
)
parser.add_argument(
    "--failure_miss_max_dist",
    type=float,
    default=1.5,
    help="Only classify missed returns within this racket/ball approach distance as own failures (m).",
)
parser.add_argument(
    "--failure_pool_sliding",
    action="store_true",
    help="Enable sliding eviction with missed_return quota so bounded pools stay fresh and balanced.",
)
parser.add_argument(
    "--failure_pool_max_miss_frac",
    type=float,
    default=0.40,
    help="Maximum fraction of bounded pool capacity reserved for missed_return when sliding eviction is on.",
)
parser.add_argument(
    "--failure_prefix_steps",
    type=int,
    default=10,
    help="Pre-window raw obs steps recorded per failure case for R2D2-style GRU burn-in (0 disables).",
)
parser.add_argument(
    "--enable_saveability_critic",
    action="store_true",
    help="Train online 3-head Saveability Critic (pi/V2/frontier) across all PFSP courts.",
)
parser.add_argument("--saveability_train_steps", type=int, default=16)
parser.add_argument("--saveability_post_contact_steps", type=int, default=15)
parser.add_argument(
    "--grpo_cf_interval",
    type=int,
    default=0,
    help="Run in-process vectorized Critic-Free GRPO counterfactual update every N iters (0 disables).",
)
parser.add_argument("--grpo_cf_branches", type=int, default=8)
parser.add_argument("--grpo_cf_epochs", type=int, default=2)
parser.add_argument("--grpo_cf_minibatch_seqs", type=int, default=64)
parser.add_argument("--grpo_cf_lr", type=float, default=3.5e-6)
parser.add_argument("--grpo_cf_kl_leg", type=float, default=0.01)
parser.add_argument("--grpo_cf_kl_upper", type=float, default=0.005)
parser.add_argument("--grpo_cf_target_kl", type=float, default=0.008)
parser.add_argument("--grpo_cf_post_contact_steps", type=int, default=20)
parser.add_argument("--grpo_cf_ar1_rho", type=float, default=0.80)
parser.add_argument("--grpo_cf_leg_scale", type=float, default=1.35)
parser.add_argument("--grpo_cf_upper_scale", type=float, default=1.45)
parser.add_argument("--grpo_cf_max_unrecoverable_strikes", type=int, default=2)
parser.add_argument("--grpo_cf_frontier_frac", type=float, default=0.15)
parser.add_argument("--grpo_cf_dead_thresh", type=float, default=0.15)
parser.add_argument("--grpo_cf_max_miss_frac", type=float, default=0.30)
parser.add_argument("--grpo_cf_progress_weight", type=float, default=0.35)
parser.add_argument("--grpo_cf_desync_steps", type=int, default=60)
parser.add_argument(
    "--teacher_trajectory_pool",
    default="",
    help="Validated V9 successful-donor trajectories for local BC + retention/KL updates.",
)
parser.add_argument(
    "--serve_spawn_curriculum",
    action="store_true",
    help="Widen the V8 server box after at least 64 deterministic learner serves and >95% clean.",
)
parser.add_argument("--teacher_update_interval", type=int, default=0, help="0 disables donor supervision.")
parser.add_argument("--teacher_batch_size", type=int, default=16)
parser.add_argument("--teacher_lr", type=float, default=2e-6)
parser.add_argument("--teacher_retention_weight", type=float, default=1.0)
parser.add_argument("--teacher_anchor_coef", "--teacher_kl_coef", type=float, default=0.01)
parser.add_argument("--teacher_grad_clip", type=float, default=1.0)
parser.add_argument(
    "--metrics_jsonl",
    default="",
    help="Optional append-only per-iteration metrics JSONL for auditable local runs.",
)
parser.add_argument("--swanlab", action="store_true")
parser.add_argument("--swanlab_project", default="badmintonlab-be2e-v3")
parser.add_argument("--swanlab_name", default="v3_phase2_pfsp_rl_gru256")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if len(args_cli.history_checkpoint) >= args_cli.max_snapshots:
    parser.error("--max_snapshots must leave room for the Phase 1 historical opponent")
if args_cli.rated_coach_checkpoint and (
    args_cli.fixed_init_benchmark or not args_cli.enable_coach_buff or args_cli.coach_champion_frac != 1.0
):
    parser.error("Rated league Coach requires champion-only Coach courts and a league history pool")
if args_cli.fixed_init_benchmark and args_cli.history_checkpoint:
    parser.error("--fixed_init_benchmark uses only --init_checkpoint for historical opponents")
if args_cli.eval_resume_only and (not args_cli.resume or args_cli.det_eval_steps <= 0):
    parser.error("--eval_resume_only requires --resume and a positive --det_eval_steps")
if args_cli.ref_anchor_mode == "resume" and not args_cli.resume:
    parser.error("--ref_anchor_mode resume requires --resume")
for _flag, _val in (
    ("--own_side_landing_penalty", args_cli.own_side_landing_penalty),
    ("--tilt_margin_coef", args_cli.tilt_margin_coef),
    ("--height_margin_coef", args_cli.height_margin_coef),
    ("--brake_angvel_coef", args_cli.brake_angvel_coef),
    ("--serve_margin_coef", args_cli.serve_margin_coef),
    ("--shot_net_margin_coef", args_cli.shot_net_margin_coef),
    ("--shot_out_margin_coef", args_cli.shot_out_margin_coef),
    ("--shot_own_side_coef", args_cli.shot_own_side_coef),
    ("--miss_prox_coef", args_cli.miss_prox_coef),
):
    if not math.isfinite(_val) or _val > 0.0:
        parser.error(f"{_flag} must be finite and non-positive")
for _flag, _val in (
    ("--clean_shot_bonus", args_cli.clean_shot_bonus),
    ("--placement_bonus", args_cli.placement_bonus),
    ("--wide_fh_save_bonus", args_cli.wide_fh_save_bonus),
    ("--wide_bh_save_bonus", args_cli.wide_bh_save_bonus),
    ("--eval_own_err_weight", args_cli.eval_own_err_weight),
):
    if not math.isfinite(_val) or _val < 0.0:
        parser.error(f"{_flag} must be finite and non-negative")
if not math.isfinite(args_cli.eval_v2_weight) or not (0.0 <= args_cli.eval_v2_weight <= 1.0):
    parser.error("--eval_v2_weight must be in [0, 1]")
if not math.isfinite(args_cli.aux_ballistic_coef) or args_cli.aux_ballistic_coef < 0.0:
    parser.error("--aux_ballistic_coef must be finite and non-negative")
if args_cli.failure_pool_path:
    if args_cli.failure_capture_courts < 0 or args_cli.failure_pool_size < 0:
        parser.error("--failure_capture_courts and --failure_pool_size must be >= 0")
    if args_cli.failure_events_per_iter < 1 or args_cli.failure_max_event_steps < 1:
        parser.error("--failure_events_per_iter and --failure_max_event_steps must be positive")
    if not 0.0 <= args_cli.failure_held_out_fraction < 1.0:
        parser.error("--failure_held_out_fraction must be in [0, 1)")
    if not math.isfinite(args_cli.failure_miss_max_dist) or args_cli.failure_miss_max_dist <= 0.0:
        parser.error("--failure_miss_max_dist must be finite and positive")
    if not 0.0 <= args_cli.failure_pool_max_miss_frac <= 1.0:
        parser.error("--failure_pool_max_miss_frac must be in [0, 1]")
    if args_cli.failure_prefix_steps < 0:
        parser.error("--failure_prefix_steps must be non-negative")
if args_cli.grpo_cf_interval < 0:
    parser.error("--grpo_cf_interval must be >= 0")
if args_cli.grpo_cf_interval > 0:
    if not args_cli.failure_pool_path:
        parser.error("--grpo_cf_interval > 0 requires --failure_pool_path")
    if args_cli.grpo_cf_branches < 3:
        parser.error("--grpo_cf_branches must be >= 3")
    if not (0.0 <= args_cli.grpo_cf_ar1_rho <= 0.95):
        parser.error("--grpo_cf_ar1_rho must be in [0, 0.95]")
    if args_cli.grpo_cf_leg_scale <= 0.0 or args_cli.grpo_cf_upper_scale <= 0.0:
        parser.error("GRPO-CF exploration scales must be positive")
    if args_cli.grpo_cf_max_unrecoverable_strikes < 0:
        parser.error("--grpo_cf_max_unrecoverable_strikes must be >= 0")
    if not (0.0 <= args_cli.grpo_cf_frontier_frac <= 1.0 and 0.0 <= args_cli.grpo_cf_max_miss_frac <= 1.0):
        parser.error("--grpo_cf_frontier_frac and --grpo_cf_max_miss_frac must be in [0, 1]")
    if not (0.0 <= args_cli.grpo_cf_dead_thresh <= 1.0):
        parser.error("--grpo_cf_dead_thresh must be in [0, 1]")
if bool(args_cli.teacher_trajectory_pool) != bool(args_cli.teacher_update_interval > 0):
    parser.error("--teacher_trajectory_pool and --teacher_update_interval > 0 must be used together")
if args_cli.teacher_update_interval < 0:
    parser.error("--teacher_update_interval must be >= 0")
if args_cli.teacher_trajectory_pool:
    if not args_cli.resume:
        parser.error("V9 donor supervision requires --resume and a fixed source checkpoint identity")
    if not Path(args_cli.teacher_trajectory_pool).expanduser().is_file():
        parser.error("--teacher_trajectory_pool does not exist")
    if args_cli.teacher_batch_size < 1:
        parser.error("--teacher_batch_size must be positive")
    if args_cli.ref_anchor_mode != "resume" or args_cli.ref_refresh_interval != 0:
        parser.error("Donor supervision requires --ref_anchor_mode resume --ref_refresh_interval 0")
for _flag, _val in (
    ("--teacher_lr", args_cli.teacher_lr),
    ("--teacher_retention_weight", args_cli.teacher_retention_weight),
    ("--teacher_anchor_coef", args_cli.teacher_anchor_coef),
    ("--teacher_grad_clip", args_cli.teacher_grad_clip),
):
    if not math.isfinite(_val) or _val < 0.0:
        parser.error(f"{_flag} must be finite and non-negative")
if args_cli.teacher_lr <= 0.0 and args_cli.teacher_update_interval > 0:
    parser.error("--teacher_lr must be positive when donor supervision is enabled")
if any(f < 0.0 for f in (args_cli.frac_self, args_cli.frac_hist, args_cli.frac_v2, args_cli.frac_v1)) or (
    args_cli.frac_self + args_cli.frac_hist + args_cli.frac_v2 + args_cli.frac_v1 <= 0.0
):
    parser.error("--frac_{self,hist,v2,v1} must be non-negative with positive sum")
if not math.isfinite(args_cli.frac_coach) or args_cli.frac_coach < 0.0:
    parser.error("--frac_coach must be finite and non-negative")
if not (0.0 <= args_cli.coach_init_level <= 1.0):
    parser.error("--coach_init_level must be in [0, 1]")
if not (0.0 <= args_cli.coach_aim_alpha <= 1.0):
    parser.error("--coach_aim_alpha must be in [0, 1]")
if not math.isfinite(args_cli.coach_max_aim_angle_deg) or args_cli.coach_max_aim_angle_deg < 0.0:
    parser.error("--coach_max_aim_angle_deg must be finite and non-negative")
if not math.isfinite(args_cli.coach_max_aim_speed_rel) or args_cli.coach_max_aim_speed_rel < 0.0:
    parser.error("--coach_max_aim_speed_rel must be finite and non-negative")
if args_cli.coach_num_candidates < 1:
    parser.error("--coach_num_candidates must be >= 1")
if not (0.0 <= args_cli.coach_champion_frac <= 1.0):
    parser.error("--coach_champion_frac must be in [0, 1]")
if not (0.0 <= args_cli.coach_anti_pos_prob <= 1.0):
    parser.error("--coach_anti_pos_prob must be in [0, 1]")
if not math.isfinite(args_cli.coach_v_cap_min) or not math.isfinite(args_cli.coach_v_cap_max):
    parser.error("--coach_v_cap_{min,max} must be finite")
if args_cli.coach_v_cap_min <= 0.0 or args_cli.coach_v_cap_max < args_cli.coach_v_cap_min:
    parser.error("--coach_v_cap_min must be positive and <= --coach_v_cap_max")
if not (0.0 <= args_cli.coach_target_win_lo <= args_cli.coach_target_win_hi <= 1.0):
    parser.error("--coach_target_win_lo <= --coach_target_win_hi must hold inside [0, 1]")
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e import ball_state as BS  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import (  # noqa: E402
    HEAD_JOINT_INDICES,
    LEG_JOINT_INDICES,
    UPPER_JOINT_INDICES,
)
from badmintonlab_game.be2e_v2.spawn_robustness import ServeSpawnCurriculum, curriculum_serve_bounds  # noqa: E402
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
    FailureCasePool,
    FailureRewindRing,
    RewindRecord,
    attribute_own_failures,
    capture_court_state,
    failure_kind_from_attribution,
    sample_clipped_gaussian,
    stratified_capture_ids,
)
from badmintonlab_game.be2e_v3.failure_rewind import (  # noqa: E402
    gaussian_log_prob as _gaussian_log_prob,
)
from badmintonlab_game.be2e_v3.grpo_counterfactual import (  # noqa: E402
    GrpoCounterfactualConfig,
    run_vectorized_grpo_step,
)
from badmintonlab_game.be2e_v3.rewards import (  # noqa: E402
    compute_ballistic_aux_loss,
    dynamic_placement_reward,
    miss_proximity_penalty,
    outgoing_shot_quality_reward,
    own_side_landing_loss,
    rally_win_loss_reward,
    serve_height_margin_penalty,
    stability_margin_penalty,
    wide_save_bonus,
)
from badmintonlab_game.be2e_v3.saveability_critic import (  # noqa: E402
    POL_LEARNER,
    POL_OTHER,
    POL_V2,
    SAVEABILITY_FEAT_DIM,
    OnlineSaveabilityTracker,
    ThreeHeadSaveabilityCritic,
)
from badmintonlab_game.be2e_v3.teacher_trajectory import (  # noqa: E402
    TeacherTrajectoryPool,
    deployment_actor_parameters,
    run_teacher_supervision_step,
    sha256_file,
)
from badmintonlab_game.be2e_v3.v2_coach_buff import (  # noqa: E402
    CoachBuffConfig,
    WeaknessTargetingCoach,
    compute_coach_kinematic_assist,
    partition_5way_courts,
)
from badmintonlab_game.be2e_v3.v2_teacher_gpu import (  # noqa: E402
    CourtRawObsExtractor,
    V2TeacherGPU,
    build_privileged_critic_feats,
    reset_v1_side_pose,
)
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from export_v3 import export_checkpoint_to_dir  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _cosine_sched(it: int, start_it: int, total_iters: int, v_start: float, v_end: float) -> float:
    if it <= start_it:
        return v_start
    span = max(1, total_iters - 1 - start_it)
    frac = min(1.0, max(0.0, float(it - start_it) / float(span)))
    return v_end + 0.5 * (v_start - v_end) * (1.0 + math.cos(math.pi * frac))


def _init_swanlab(args: argparse.Namespace, config: dict):
    if not args.swanlab:
        return None
    try:
        import swanlab

        return swanlab.init(
            project=args.swanlab_project,
            experiment_name=args.swanlab_name,
            config=config,
            mode="cloud",
        )
    except Exception as exc:
        print(f"[RL-V3] SwanLab init failed ({exc}), continuing without SwanLab.", flush=True)
        return None


def _save_rl_ckpt(
    path: Path,
    student: V3EndToEndGRUCore,
    critic: V3PrivilegedCritic,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    iteration: int,
    metrics: dict,
    saveability_critic: ThreeHeadSaveabilityCritic | None = None,
    coach_buff: WeaknessTargetingCoach | None = None,
    teacher_opt: torch.optim.Optimizer | None = None,
    teacher_source_sha256: str | None = None,
    teacher_pool_path: str | None = None,
    ref_actor: V3EndToEndGRUCore | None = None,
) -> None:
    tmp = path.with_suffix(".pt.tmp")
    payload = {
        "format": "be2e_v3_rl_ckpt",
        "iteration": int(iteration),
        "hidden_dim": int(student.hidden_dim),
        "student_state_dict": student.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "actor_opt_state_dict": actor_opt.state_dict(),
        "critic_opt_state_dict": critic_opt.state_dict(),
        "metrics": metrics,
    }
    if ref_actor is not None:
        payload["ref_actor_state_dict"] = ref_actor.state_dict()
    if saveability_critic is not None:
        payload["saveability_critic"] = saveability_critic.state_dict_bundle()
    if coach_buff is not None:
        payload["coach_buff"] = coach_buff.state_dict()
    if teacher_opt is not None:
        payload["teacher_objective"] = "retention_active_mse"
        payload["teacher_opt_state_dict"] = teacher_opt.state_dict()
        payload["teacher_source_checkpoint_sha256"] = teacher_source_sha256
        payload["teacher_pool_path"] = teacher_pool_path
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _clone_frozen_actor(src: V3EndToEndGRUCore, device: torch.device) -> V3EndToEndGRUCore:
    dup = copy.deepcopy(src).to(device).eval()
    for p in dup.parameters():
        p.requires_grad_(False)
    return dup


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg):
    assert args_cli.horizon % args_cli.chunk_len == 0, "horizon must be divisible by chunk_len"
    torch.manual_seed(args_cli.seed)
    n_courts = int(args_cli.num_envs)
    env_cfg.scene.num_envs = n_courts
    if n_courts >= 4096:
        env_cfg.sim.physx.gpu_max_rigid_patch_count = max(env_cfg.sim.physx.gpu_max_rigid_patch_count, 2**23)
        env_cfg.sim.physx.gpu_max_rigid_contact_count = max(env_cfg.sim.physx.gpu_max_rigid_contact_count, 2**24)
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed

    log_dir = Path(args_cli.log_dir).expanduser().resolve()
    export_dir = Path(args_cli.export_dir).expanduser().resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)
    reward_weights = {
        "win_reward": args_cli.win_reward,
        "void_win_on_fall": args_cli.void_win_on_fall,
        "fault_penalty": args_cli.fault_penalty,
        "out_penalty": args_cli.out_penalty,
        "net_penalty": args_cli.net_penalty,
        "fall_penalty": args_cli.fall_penalty,
        "own_side_landing_penalty": args_cli.own_side_landing_penalty,
        "tilt_margin_rad": args_cli.tilt_margin_rad,
        "tilt_margin_coef": args_cli.tilt_margin_coef,
        "height_margin_m": args_cli.height_margin_m,
        "height_margin_coef": args_cli.height_margin_coef,
        "brake_angvel_coef": args_cli.brake_angvel_coef,
        "serve_margin_height": args_cli.serve_margin_height,
        "serve_margin_coef": args_cli.serve_margin_coef,
        "serve_approach_coef": args_cli.serve_approach_coef,
        "clean_shot_bonus": args_cli.clean_shot_bonus,
        "placement_bonus": args_cli.placement_bonus,
        "shot_net_margin_m": args_cli.shot_net_margin_m,
        "shot_net_margin_coef": args_cli.shot_net_margin_coef,
        "shot_side_margin_m": args_cli.shot_side_margin_m,
        "shot_base_margin_m": args_cli.shot_base_margin_m,
        "shot_out_margin_coef": args_cli.shot_out_margin_coef,
        "shot_own_side_coef": args_cli.shot_own_side_coef,
        "wide_fh_save_bonus": args_cli.wide_fh_save_bonus,
        "wide_bh_save_bonus": args_cli.wide_bh_save_bonus,
        "miss_prox_coef": args_cli.miss_prox_coef,
        "miss_prox_fh_mult": args_cli.miss_prox_fh_mult,
        "miss_prox_bh_mult": args_cli.miss_prox_bh_mult,
        "eval_own_err_weight": args_cli.eval_own_err_weight,
        "aux_ballistic_coef": args_cli.aux_ballistic_coef,
        "smooth_coef": args_cli.smooth_coef,
    }

    # 5-way opponent pool partition across n_courts (coach defaults to 0 courts unless opted in)
    n_self, n_hist, n_v2, n_coach, n_v1 = partition_5way_courts(
        n_courts,
        args_cli.frac_self,
        args_cli.frac_hist,
        args_cli.frac_v2,
        args_cli.frac_coach,
        args_cli.frac_v1,
    )
    if args_cli.fixed_init_benchmark and n_hist == 0:
        raise ValueError("--fixed_init_benchmark needs at least one history court")
    c_self_end = n_self
    c_hist_end = c_self_end + n_hist
    c_v2_end = c_hist_end + n_v2
    c_coach_end = c_v2_end + n_coach

    print(
        f"[RL-V3] courts={n_courts} (self={n_self}, hist={n_hist}, v2={n_v2}, coach={n_coach}, v1={n_v1}) | "
        f"horizon={args_cli.horizon}, chunk={args_cli.chunk_len}, ref={args_cli.ref_anchor_mode}, "
        f"init={args_cli.init_checkpoint}",
        flush=True,
    )
    if not args_cli.eval_resume_only:
        print(f"[RL-V3] Reward weights: {json.dumps(reward_weights)}", flush=True)

    sw_run = _init_swanlab(
        args_cli,
        {
            "stage": "phase2_pfsp_rl",
            "num_envs": n_courts,
            "n_self": n_self,
            "n_hist": n_hist,
            "n_v2": n_v2,
            "n_v1": n_v1,
            "horizon": args_cli.horizon,
            "chunk_len": args_cli.chunk_len,
            "max_iterations": args_cli.max_iterations,
            "lr_actor": args_cli.lr_actor,
            "init_std_leg": args_cli.init_std_leg,
            "init_std_upper": args_cli.init_std_upper,
            "kl_anchor_leg_start": args_cli.kl_anchor_leg_start,
            "kl_anchor_upper_start": args_cli.kl_anchor_upper_start,
            "init_checkpoint": args_cli.init_checkpoint,
            "failure_pool_path": args_cli.failure_pool_path,
            "failure_held_out_fraction": args_cli.failure_held_out_fraction,
            "failure_capture_courts": args_cli.failure_capture_courts,
            "failure_pool_size": args_cli.failure_pool_size,
            "failure_events_per_iter": args_cli.failure_events_per_iter,
            "failure_max_event_steps": args_cli.failure_max_event_steps,
            "failure_miss_max_dist": args_cli.failure_miss_max_dist,
            **reward_weights,
        },
    )

    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        base = raw_env.unwrapped
        base.defer_reset = True
        base.skip_manager_obs_rew = True
        dev = torch.device(base.device)

        init_ck = torch.load(args_cli.init_checkpoint, map_location=dev, weights_only=False)
        hidden_dim = int(init_ck.get("hidden_dim", 256))
        student = V3EndToEndGRUCore(
            feat_dim=E2E_FEAT_DIM,
            hidden_dim=hidden_dim,
            action_dim=E2E_ACTION_DIM,
        ).to(dev)
        student.load_state_dict(init_ck["student_state_dict"], strict=True)

        # Active 21-DoF body subspace for PPO (2 head joints are deterministic & excluded from log_prob
        # to eliminate 1/std^2 gradient amplification and KL explosion on useless head DOFs).
        leg_idx_t = torch.tensor(LEG_JOINT_INDICES, dtype=torch.long, device=dev)
        upper_idx_t = torch.tensor(UPPER_JOINT_INDICES, dtype=torch.long, device=dev)
        head_idx_t = torch.tensor(HEAD_JOINT_INDICES, dtype=torch.long, device=dev)
        active_idx_t = torch.tensor(
            sorted(list(LEG_JOINT_INDICES) + list(UPPER_JOINT_INDICES)), dtype=torch.long, device=dev
        )
        assert len(active_idx_t) + len(head_idx_t) == E2E_ACTION_DIM

        init_std_vec = torch.full((E2E_ACTION_DIM,), args_cli.init_std_leg, device=dev)
        init_std_vec[upper_idx_t] = args_cli.init_std_upper
        init_std_vec[head_idx_t] = 0.005  # unused in PPO sampling/log_prob

        min_log_std_vec = torch.full((E2E_ACTION_DIM,), math.log(0.015), device=dev)
        min_log_std_vec[upper_idx_t] = math.log(0.025)
        min_log_std_vec[head_idx_t] = math.log(0.002)

        max_log_std_vec = torch.full((E2E_ACTION_DIM,), math.log(0.055), device=dev)
        max_log_std_vec[upper_idx_t] = math.log(0.120)
        max_log_std_vec[head_idx_t] = math.log(0.010)

        with torch.no_grad():
            student.log_std.copy_(torch.log(init_std_vec))

        def _get_std() -> torch.Tensor:
            return torch.exp(student.log_std.clamp(min_log_std_vec, max_log_std_vec))

        # Frozen Phase-1 reference actor for smooth behavior KL anchoring (zero RK4 overhead!)
        ref_actor = _clone_frozen_actor(student, dev)
        # Live self-play opponent copy (updated every iteration)
        self_opp_actor = _clone_frozen_actor(student, dev)
        # Historical PFSP snapshots
        hist_snapshots: list[V3EndToEndGRUCore] = [_clone_frozen_actor(student, dev)]
        hist_win_ema: list[float] = [0.5]

        critic = V3PrivilegedCritic(
            feat_dim=E2E_FEAT_DIM,
            hidden_dim=hidden_dim,
            priv_dim=PRIV_CRITIC_EXTRA_DIM,
        ).to(dev)

        actor_net_params = [
            p for n, p in student.named_parameters() if (not n.startswith("aux_head.")) and (n != "log_std")
        ]
        actor_params = actor_net_params + [student.log_std]
        actor_opt = torch.optim.AdamW(
            [
                {"params": actor_net_params, "weight_decay": 1e-5},
                {"params": [student.log_std], "weight_decay": 0.0},
            ],
            lr=args_cli.lr_actor,
        )
        critic_opt = torch.optim.AdamW(critic.parameters(), lr=args_cli.lr_critic, weight_decay=1e-4)
        aux_opt = (
            torch.optim.AdamW(student.aux_head.parameters(), lr=1e-4, weight_decay=1e-4)
            if args_cli.aux_ballistic_coef > 0.0
            else None
        )
        saveability_critic = ThreeHeadSaveabilityCritic().to(dev) if args_cli.enable_saveability_critic else None

        start_iter = 0
        best_score = -1e9
        best_det_score = -1e9
        coach_champ_best_score = -1e9
        lr_act_now = float(args_cli.lr_actor)
        if args_cli.resume:
            ck = torch.load(args_cli.resume, map_location=dev, weights_only=False)
            student.load_state_dict(ck["student_state_dict"], strict=True)
            critic.load_state_dict(ck["critic_state_dict"], strict=True)
            actor_opt.load_state_dict(ck["actor_opt_state_dict"])
            critic_opt.load_state_dict(ck["critic_opt_state_dict"])
            if saveability_critic is not None and "saveability_critic" in ck:
                saveability_critic.load_state_dict_bundle(ck["saveability_critic"])
            if args_cli.override_std_on_resume:
                with torch.no_grad():
                    student.log_std.copy_(torch.log(init_std_vec))
            lr_act_now = (
                float(args_cli.lr_actor) if args_cli.override_lr_on_resume else float(actor_opt.param_groups[0]["lr"])
            )
            lr_act_now = min(max(lr_act_now, args_cli.lr_actor_min), args_cli.lr_actor_max)
            for pg in actor_opt.param_groups:
                pg["lr"] = lr_act_now
            if args_cli.ref_anchor_mode == "resume":
                if "ref_actor_state_dict" in ck:
                    ref_actor.load_state_dict(ck["ref_actor_state_dict"], strict=True)
                else:
                    # Legacy checkpoints did not save the anchor; their resume weights
                    # are the best available reference.  New V9 saves preserve it exactly.
                    ref_actor = _clone_frozen_actor(student, dev)
            self_opp_actor = _clone_frozen_actor(student, dev)
            start_iter = int(ck.get("iteration", 0)) + 1
            std_r = _get_std()
            print(
                f"[RL-V3] Resumed from {args_cli.resume} at iter {start_iter} "
                f"(lr={lr_act_now:.2e}, ref={args_cli.ref_anchor_mode}, "
                f"std={std_r[leg_idx_t].mean().item():.3f}/{std_r[upper_idx_t].mean().item():.3f})",
                flush=True,
            )

        teacher_pool: TeacherTrajectoryPool | None = None
        teacher_opt: torch.optim.Optimizer | None = None
        teacher_source_sha256: str | None = None
        teacher_pool_path: str | None = None
        if args_cli.teacher_trajectory_pool:
            teacher_pool_path = str(Path(args_cli.teacher_trajectory_pool).expanduser().resolve())
            teacher_pool = TeacherTrajectoryPool.load(teacher_pool_path)
            expected_source = str(teacher_pool.manifest.get("source_checkpoint_sha256", ""))
            if len(expected_source) != 64:
                raise ValueError("Teacher pool manifest lacks source_checkpoint_sha256")
            protocol = teacher_pool.manifest.get("protocol", {})
            if protocol.get("successes_independently_repeated") is not True:
                raise ValueError("V9 training requires independently repeated donor successes")
            for record in teacher_pool.records:
                certified = record.outcome.get("original_donor_outcome", record.outcome)
                validation = certified.get("validation", {})
                if validation.get("performed") is not True or validation.get("recovered") is not True:
                    raise ValueError(f"Teacher record lacks successful independent validation: {record.case_id}")
            teacher_source_sha256 = str(ck.get("teacher_source_checkpoint_sha256") or sha256_file(args_cli.resume))
            if teacher_source_sha256 != expected_source:
                raise ValueError(
                    "Teacher pool/source mismatch: "
                    f"expected {expected_source}, resume lineage has {teacher_source_sha256}"
                )
            teacher_opt = torch.optim.AdamW(deployment_actor_parameters(student), lr=args_cli.teacher_lr)
            saved_teacher_opt = (
                ck.get("teacher_opt_state_dict") if ck.get("teacher_objective") == "retention_active_mse" else None
            )
            if saved_teacher_opt is not None:
                teacher_opt.load_state_dict(saved_teacher_opt)
            if not teacher_pool.select(max(1, len(teacher_pool.records)), seed=args_cli.seed):
                raise ValueError("Teacher pool has no train-split repair/retention trajectories")
            print(
                f"[RL-V3] Teacher supervision: {teacher_pool.summary()} "
                f"lr={args_cli.teacher_lr:.2e} interval={args_cli.teacher_update_interval} "
                f"source={teacher_source_sha256[:12]} restored_opt={saved_teacher_opt is not None}",
                flush=True,
            )

        for path in args_cli.history_checkpoint:
            saved = torch.load(path, map_location="cpu", weights_only=False)
            snapshot = _clone_frozen_actor(student, dev)
            snapshot.load_state_dict(saved["student_state_dict"], strict=True)
            hist_snapshots.append(snapshot)
            hist_win_ema.append(0.5)
        if args_cli.history_checkpoint:
            print(f"[RL-V3] Historical opponent pool seeded with {len(hist_snapshots)} checkpoints", flush=True)

        extractor = CourtRawObsExtractor(base)
        repo_root = Path(__file__).resolve().parents[2]

        # Training-only dual-body VR+ coach (strictly opt-in; never exported into policy.pt).
        coach_buff: WeaknessTargetingCoach | None = None
        coach_cfg: CoachBuffConfig | None = None
        n_coach_champ = 0
        n_coach_v2 = n_coach
        if args_cli.enable_coach_buff and n_coach > 0:
            coach_cfg = CoachBuffConfig(
                init_level=args_cli.coach_init_level,
                v_cap_min=args_cli.coach_v_cap_min,
                v_cap_max=args_cli.coach_v_cap_max,
                aim_alpha=args_cli.coach_aim_alpha,
                anti_pos_prob=args_cli.coach_anti_pos_prob,
                target_win_lo=args_cli.coach_target_win_lo,
                target_win_hi=args_cli.coach_target_win_hi,
                num_candidates=args_cli.coach_num_candidates,
                max_aim_angle_deg=args_cli.coach_max_aim_angle_deg,
                max_aim_speed_rel=args_cli.coach_max_aim_speed_rel,
            )
            n_coach_champ = min(n_coach, max(0, int(round(n_coach * float(args_cli.coach_champion_frac)))))
            n_coach_v2 = n_coach - n_coach_champ
            coach_buff = WeaknessTargetingCoach(coach_cfg, device=dev, num_courts=n_coach)
            print(
                f"[RL-V3] Coach buff ENABLED on {n_coach} courts "
                f"(v2={n_coach_v2}, champ={n_coach_champ}, cands={coach_cfg.num_candidates}, "
                f"level={coach_buff.coach_level:.2f}, v_cap={coach_buff.v_cap:.2f} m/s, "
                f"margin={coach_buff.margin_m:.2f} m, aim_alpha={coach_cfg.aim_alpha:.2f}, "
                f"max_ang={coach_cfg.max_aim_angle_deg:.1f}deg, max_spd_rel={coach_cfg.max_aim_speed_rel:.2f})",
                flush=True,
            )

        # Shared frozen V2 teacher drives pure V2 + V2-VR+ courts; Champion-VR+ courts run a frozen
        # best-RL body (zero kinematic velocity assist) with bounded natural weakness aiming.
        n_v2_slots = n_v2 + n_coach_v2
        v2_opp = (
            V2TeacherGPU.from_default_v2(n_v2_slots, dev, base._robots[0], repo_root=str(repo_root))
            if n_v2_slots > 0
            else None
        )
        target_lead_mask = (
            torch.cat(
                (
                    torch.zeros(n_v2, dtype=torch.bool, device=dev),
                    torch.ones(n_coach_v2, dtype=torch.bool, device=dev),
                )
            )
            if (coach_buff is not None and n_coach_v2 > 0)
            else None
        )
        coach_champ_actor = _clone_frozen_actor(student, dev) if n_coach_champ > 0 else None
        if args_cli.rated_coach_checkpoint:
            if coach_champ_actor is None or n_hist == 0:
                raise ValueError("Rated league requires champion Coach and history courts")
            rated = torch.load(args_cli.rated_coach_checkpoint, map_location="cpu", weights_only=False)
            coach_champ_actor.load_state_dict(rated["student_state_dict"], strict=True)
            print(f"[RL-V3] Rated Coach body: {args_cli.rated_coach_checkpoint}", flush=True)
        if args_cli.fixed_init_benchmark:
            if n_coach_champ:
                coach_champ_actor = hist_snapshots[0]
            print(f"[RL-V3] Fixed benchmark: {args_cli.init_checkpoint} ({n_hist} unassisted courts)", flush=True)
        v1_opp = torch.jit.load(args_cli.v1_checkpoint, map_location=dev).eval() if n_v1 > 0 else None
        if args_cli.resume and coach_buff is not None:
            ck_coach = torch.load(args_cli.resume, map_location="cpu", weights_only=False)
            if "coach_buff" in ck_coach:
                coach_buff.load_state_dict(ck_coach["coach_buff"])
                print(
                    f"[RL-V3] Restored coach state from {args_cli.resume} "
                    f"(level={coach_buff.coach_level:.2f}, ema_win={coach_buff.ema_win_coach})",
                    flush=True,
                )

        all_courts = torch.arange(n_courts, dtype=torch.long, device=dev)
        failure_pool = None
        failure_capture_ids = torch.empty(0, dtype=torch.long, device=dev)
        if args_cli.failure_pool_path:
            failure_pool_path = Path(args_cli.failure_pool_path).expanduser().resolve()
            failure_pool = (
                FailureCasePool.load(failure_pool_path)
                if failure_pool_path.is_file()
                else FailureCasePool(
                    args_cli.failure_pool_size,
                    args_cli.failure_max_event_steps,
                    args_cli.failure_held_out_fraction,
                )
            )
            # These acquisition settings apply to new cases; existing splits/states are preserved.
            failure_pool.capacity = args_cli.failure_pool_size
            failure_pool.held_out_fraction = args_cli.failure_held_out_fraction
            failure_pool.sliding_eviction = bool(args_cli.failure_pool_sliding)
            failure_pool.max_miss_pool_frac = float(args_cli.failure_pool_max_miss_frac)
            if failure_pool.max_event_steps != args_cli.failure_max_event_steps:
                raise ValueError(
                    f"Pool max_event_steps={failure_pool.max_event_steps} != "
                    f"requested {args_cli.failure_max_event_steps}"
                )
            failure_capture_ids = stratified_capture_ids(
                (n_self, n_hist, n_v2, n_coach, n_v1), args_cli.failure_capture_courts
            ).to(dev)
            if n_coach > 0 and not args_cli.coach_failure_capture:
                keep = ~((failure_capture_ids >= c_v2_end) & (failure_capture_ids < c_coach_end))
                failure_capture_ids = failure_capture_ids[keep]
            print(
                f"[RL-V3] Failure capture: {len(failure_capture_ids)} courts, "
                f"pool={len(failure_pool)}/{failure_pool.capacity} "
                f"(sliding={failure_pool.sliding_eviction}, prefix={args_cli.failure_prefix_steps}), "
                f"path={failure_pool_path}",
                flush=True,
            )
        self_courts = all_courts[:c_self_end]
        hist_courts = all_courts[c_self_end:c_hist_end]
        v2_courts = all_courts[c_hist_end:c_v2_end]
        coach_courts = all_courts[c_v2_end:c_coach_end]
        coach_v2_courts = coach_courts[:n_coach_v2]
        coach_champ_courts = coach_courts[n_coach_v2:]
        v2_and_coach_courts = all_courts[c_hist_end : c_v2_end + n_coach_v2]
        v1_courts = all_courts[c_coach_end:]
        # Live V2-VR+ coach slots inside the shared V2 teacher (trailing block after pure V2).
        coach_v2_slot_ids = torch.arange(n_v2, n_v2_slots, dtype=torch.long, device=dev)
        coach_tgt_xy = torch.zeros((n_coach_v2, 2), device=dev)
        coach_should_hit = torch.zeros(n_coach_v2, dtype=torch.bool, device=dev)
        coach_is_serve = torch.zeros(n_coach_v2, dtype=torch.bool, device=dev)
        coach_last_target_xy = torch.zeros((n_coach_v2, 2), device=dev)
        if n_coach_v2 > 0:
            coach_last_target_xy[:, 0] = 3.5
        coach_plan_xy = torch.zeros((n_coach, 2), device=dev)
        coach_plan_arc = torch.zeros(n_coach, device=dev)
        coach_plan_valid = torch.zeros(n_coach, dtype=torch.bool, device=dev)

        learner_side = torch.randint(0, 2, (n_courts,), device=dev, dtype=torch.long)
        hist_assign = torch.zeros(n_hist, dtype=torch.long, device=dev)

        curriculum = None
        if args_cli.serve_spawn_curriculum:
            if args_cli.det_eval_interval < 1:
                raise ValueError("Serve curriculum requires deterministic evaluation")
            saved = ck.get("metrics", {}) if args_cli.resume else {}
            curriculum = ServeSpawnCurriculum(
                stage=int(saved.get("Curriculum/stage", 0)),
                attempts=int(saved.get("Curriculum/pending_attempts", 0)),
                clean=int(saved.get("Curriculum/pending_clean", 0)),
            )
            spawn_cfg = base.cfg.selfplay
            spawn_cfg.role_aware_spawn = True
            spawn_cfg.role_aware_spawn_probability = 1.0
            spawn_cfg.serve_spawn_x, spawn_cfg.serve_spawn_y, spawn_cfg.serve_spawn_yaw = curriculum_serve_bounds(curriculum.stage)
        raw_env.reset()
        if n_v1 > 0:
            v1_opp_side = 1 - learner_side[v1_courts]
            for s in (0, 1):
                m = v1_opp_side == s
                if m.any():
                    reset_v1_side_pose(base, v1_courts[m], s)
        base.scene.write_data_to_sim()
        base.sim.forward()

        court_reset = torch.ones(n_courts, dtype=torch.bool, device=dev)
        learner_h = torch.zeros((n_courts, hidden_dim), device=dev)
        learner_last_a = torch.zeros((n_courts, E2E_ACTION_DIM), device=dev)
        ref_h = torch.zeros((n_courts, hidden_dim), device=dev)
        v3_opp_h = torch.zeros((c_hist_end, hidden_dim), device=dev)
        v3_opp_last_a = torch.zeros((c_hist_end, E2E_ACTION_DIM), device=dev)
        coach_champ_h = torch.zeros((n_coach_champ, hidden_dim), device=dev)
        coach_champ_last_a = torch.zeros((n_coach_champ, E2E_ACTION_DIM), device=dev)
        v1_last_a = torch.zeros((n_v1, E2E_ACTION_DIM), device=dev)
        court_fell = torch.zeros((n_courts, 2), dtype=torch.bool, device=dev)
        first_fall_phase = torch.full((n_courts, 2), -1, dtype=torch.long, device=dev)
        court_min_rk_dist = torch.full((n_courts,), 9.9, device=dev)
        court_age = torch.zeros(n_courts, dtype=torch.long, device=dev)
        # Incoming-shot windows begin at the first decision after opponent contact.
        # Ages are zero-based offsets into the ring; -1 means no active window.
        incoming_age = torch.full((n_courts,), -1, dtype=torch.long, device=dev)
        incoming_pending = torch.zeros(n_courts, dtype=torch.bool, device=dev)
        incoming_contact_age = torch.full((n_courts,), -1, dtype=torch.long, device=dev)
        incoming_save_feats = torch.zeros((n_courts, SAVEABILITY_FEAT_DIM), dtype=torch.float32, device=dev)
        incoming_save_valid = torch.zeros(n_courts, dtype=torch.bool, device=dev)
        saveability_tracker = (
            OnlineSaveabilityTracker(n_courts, dev, post_contact_steps=args_cli.saveability_post_contact_steps)
            if saveability_critic is not None
            else None
        )
        side_pol_ids_buf = torch.full((n_courts, 2), POL_OTHER, dtype=torch.long, device=dev)
        coach_pending_xy = torch.zeros((n_coach, 2), dtype=torch.float32, device=dev)
        coach_pending_active = torch.zeros(n_coach, dtype=torch.bool, device=dev)

        # Rollout storage
        h_steps = int(args_cli.horizon)
        c_len = int(args_cli.chunk_len)
        n_chunks_per_court = h_steps // c_len
        buf_feats = torch.empty((h_steps, n_courts, E2E_FEAT_DIM), device=dev)
        buf_priv = torch.empty((h_steps, n_courts, PRIV_CRITIC_EXTRA_DIM), device=dev)
        buf_resets = torch.empty((h_steps, n_courts), dtype=torch.bool, device=dev)
        buf_actions = torch.empty((h_steps, n_courts, E2E_ACTION_DIM), device=dev)
        buf_old_mu = torch.empty((h_steps, n_courts, E2E_ACTION_DIM), device=dev)
        buf_logp = torch.empty((h_steps, n_courts), device=dev)
        buf_values = torch.empty((h_steps, n_courts), device=dev)
        buf_rewards = torch.empty((h_steps, n_courts), device=dev)
        buf_dones = torch.empty((h_steps, n_courts), dtype=torch.bool, device=dev)
        buf_ref_mu = torch.empty((h_steps, n_courts, E2E_ACTION_DIM), device=dev)
        buf_h_inits = torch.empty((n_chunks_per_court, n_courts, hidden_dim), device=dev)
        failure_ring = FailureRewindRing(args_cli.failure_max_event_steps) if failure_pool is not None else None
        failure_run_id = f"{time.time_ns():x}"
        failure_capture_counts = {name: 0 for name in ("fall", "foul", "out", "net", "own_side", "missed_return")}
        failure_window_rejections = {
            name: 0
            for name in ("missing_incoming", "missing_contact", "inconsistent_miss", "window_overrun", "invalid_window")
        }

        def _opponent_group(court_id: int) -> str:
            if court_id < c_self_end:
                return "self"
            if court_id < c_hist_end:
                return "hist"
            if court_id < c_v2_end:
                return "v2"
            if court_id < c_coach_end:
                return "coach"
            return "v1"

        def _capture_failure_cases(
            it: int,
            step: int,
            newly_fell_learner: torch.Tensor,
            done_mask: torch.Tensor,
            tout_mask: torch.Tensor,
            max_new: int,
        ) -> int:
            """Move only failed instrumented courts to the persistent CPU pool."""
            if failure_ring is None or failure_pool is None or len(failure_capture_ids) == 0:
                return 0
            terminal = attribute_own_failures(
                done_mask=done_mask[failure_capture_ids],
                tout_mask=tout_mask[failure_capture_ids],
                rally_loser=base.rally_loser[failure_capture_ids],
                learner_side=learner_side[failure_capture_ids],
                learner_fell=court_fell[failure_capture_ids, learner_side[failure_capture_ids]],
                serve_height_fault=base.serve_height_fault[failure_capture_ids],
                double_hit_fault=base.double_hit_fault[failure_capture_ids],
                out_fault=base.out_fault[failure_capture_ids],
                net_fault=base.net_fault[failure_capture_ids],
                shuttle_landed=base.shuttle_landed[failure_capture_ids],
                last_hitter=base.last_hitter[failure_capture_ids],
                racket_distance=court_min_rk_dist[failure_capture_ids],
                max_racket_distance=args_cli.failure_miss_max_dist,
            )
            added = 0
            for local_idx, global_id_t in enumerate(failure_capture_ids):
                if added >= max_new:
                    break
                global_id = int(global_id_t)
                kinds = []
                if bool(newly_fell_learner[global_id]):
                    kinds.append("fall")
                terminal_kind = failure_kind_from_attribution(terminal, local_idx)
                if terminal_kind is not None and terminal_kind not in kinds:
                    kinds.append(terminal_kind)
                for kind in kinds:
                    opening_miss = (
                        kind == "missed_return"
                        and int(incoming_age[global_id]) < 0
                        and int(base.initial_hitter[global_id]) == int(learner_side[global_id])
                        and int(base.hit_count[global_id, learner_side[global_id]]) == 0
                    )
                    needs_incoming = kind in ("out", "net", "own_side") or (
                        kind == "missed_return" and not opening_miss
                    ) or (kind == "foul" and bool(base.double_hit_fault[global_id]))
                    use_incoming = int(incoming_age[global_id]) >= 0 and (needs_incoming or kind == "fall")
                    contact_offset = -1
                    require_full = True
                    if use_incoming:
                        length = int(incoming_age[global_id]) + 1
                        window_kind = "opponent_hit"
                        contact_offset = int(incoming_contact_age[global_id])
                        if kind in CONTACT_OUTCOME_KINDS and contact_offset < 0:
                            failure_window_rejections["missing_contact"] += 1
                            continue
                        if kind == "missed_return" and contact_offset >= 0:
                            failure_window_rejections["inconsistent_miss"] += 1
                            continue
                    elif needs_incoming:
                        failure_window_rejections["missing_incoming"] += 1
                        continue
                    elif kind == "foul" or opening_miss:
                        # Opening-serve faults and misses have no opponent-hit predecessor.
                        length = int(court_age[global_id])
                        window_kind = "rally_start"
                    else:
                        # A fall outside an incoming-shot response keeps a bounded stability window.
                        length = int(court_age[global_id])
                        window_kind = "pre_fall"
                        require_full = False
                    case_id = f"{failure_run_id}-i{it:06d}-s{step:04d}-c{global_id:05d}-{kind}"
                    case = failure_ring.make_case(
                        local_idx,
                        length,
                        case_id=case_id,
                        learner_side=int(learner_side[global_id]),
                        opponent_group=_opponent_group(global_id),
                        failure_kind=kind,
                        source_court=global_id,
                        source_iteration=it,
                        source_step=step,
                        window_kind=window_kind,
                        learner_contact_offset=contact_offset,
                        require_full_window=require_full,
                        prefix_steps=args_cli.failure_prefix_steps,
                    )
                    if case is None:
                        reason = "window_overrun" if require_full and length > len(failure_ring) else "invalid_window"
                        failure_window_rejections[reason] += 1
                        continue
                    if window_kind == "opponent_hit" and bool(incoming_save_valid[global_id].item()):
                        case.saveability_feats = incoming_save_feats[global_id].detach().cpu().clone()
                    case.metadata["miss_max_dist"] = float(args_cli.failure_miss_max_dist)
                    case.metadata["opponent_hit_source_step"] = (
                        step - int(incoming_age[global_id]) - 1 if window_kind == "opponent_hit" else -1
                    )
                    case.metadata["failure_offset"] = case.length - 1
                    if failure_pool.add(case):
                        failure_capture_counts[kind] += 1
                        added += 1
                        break
            return added

        def _extract_learner_inputs(r0: torch.Tensor, r1: torch.Tensor, rst: torch.Tensor):
            raw_both = torch.stack((r0, r1), dim=1)
            l_raw = raw_both[all_courts, learner_side]
            la = torch.where(rst.unsqueeze(-1), torch.zeros_like(learner_last_a), learner_last_a)
            feats, _ = preprocess_raw_115_to_140(l_raw, la)
            # Extract canonical kinematics from feats for privileged critic
            ball_pos_c = feats[:, 125:128]
            ball_vel_c = feats[:, 128:131]
            pelvis_pos_c = feats[:, 14:17]
            pelvis_yaw_c = torch.atan2(feats[:, 21], feats[:, 20])
            self_root_z = feats[:, 2]
            self_grav_b = feats[:, 8:11]
            opp_pos_c = feats[:, 112:115]
            opp_grav_b = feats[:, 122:125]
            priv = build_privileged_critic_feats(
                base,
                all_courts,
                learner_side,
                ball_pos_c,
                ball_vel_c,
                pelvis_pos_c,
                pelvis_yaw_c,
                self_root_z,
                self_grav_b,
                opp_pos_c,
                opp_grav_b,
            )
            return raw_both, l_raw, feats, priv

        def _sample_hist_slots(k: int) -> torch.Tensor:
            if len(hist_snapshots) == 1:
                return torch.zeros(k, dtype=torch.long, device=dev)
            weights = torch.tensor([max(0.05, (1.0 - w) ** 2) for w in hist_win_ema], dtype=torch.float32, device=dev)
            probs = weights / weights.sum()
            return torch.multinomial(probs, num_samples=k, replacement=True)

        def _step_opponents(raw_both: torch.Tensor, opp_side: torch.Tensor, learner_act: torch.Tensor) -> torch.Tensor:
            nonlocal v3_opp_h, v3_opp_last_a, v1_last_a, coach_tgt_xy, coach_should_hit, coach_is_serve
            nonlocal coach_champ_h, coach_champ_last_a
            act_both = torch.empty((n_courts, 2, E2E_ACTION_DIM), device=dev)
            act_both[all_courts, learner_side] = learner_act

            if c_hist_end > 0:
                opp_rst_v3 = court_reset[:c_hist_end]
                if opp_rst_v3.any():
                    v3_opp_h = torch.where(opp_rst_v3.unsqueeze(-1), torch.zeros_like(v3_opp_h), v3_opp_h)
                    v3_opp_last_a = torch.where(
                        opp_rst_v3.unsqueeze(-1), torch.zeros_like(v3_opp_last_a), v3_opp_last_a
                    )
                opp_raw_v3 = raw_both[all_courts[:c_hist_end], opp_side[:c_hist_end]]
                opp_feats_v3, _ = preprocess_raw_115_to_140(opp_raw_v3, v3_opp_last_a)

                if n_self > 0:
                    a_opp_self, h_opp_self, _ = self_opp_actor.step_features(
                        opp_feats_v3[:c_self_end], v3_opp_h[:c_self_end], opp_rst_v3[:c_self_end]
                    )
                    act_both[self_courts, opp_side[self_courts]] = a_opp_self
                else:
                    a_opp_self = torch.empty((0, E2E_ACTION_DIM), device=dev)
                    h_opp_self = torch.empty((0, hidden_dim), device=dev)

                if n_hist > 0:
                    a_opp_hist = torch.empty((n_hist, E2E_ACTION_DIM), device=dev)
                    h_opp_hist = torch.empty((n_hist, hidden_dim), device=dev)
                    for k_idx, snap in enumerate(hist_snapshots):
                        m_k = hist_assign == k_idx
                        if m_k.any():
                            ak, hk, _ = snap.step_features(
                                opp_feats_v3[c_self_end:][m_k],
                                v3_opp_h[c_self_end:][m_k],
                                opp_rst_v3[c_self_end:][m_k],
                            )
                            a_opp_hist[m_k] = ak
                            h_opp_hist[m_k] = hk
                    act_both[hist_courts, opp_side[hist_courts]] = a_opp_hist
                else:
                    a_opp_hist = torch.empty((0, E2E_ACTION_DIM), device=dev)
                    h_opp_hist = torch.empty((0, hidden_dim), device=dev)

                v3_opp_h = torch.cat((h_opp_self, h_opp_hist), dim=0).detach()
                v3_opp_last_a = torch.cat((a_opp_self, a_opp_hist), dim=0).detach()

            if n_v2_slots > 0 and v2_opp is not None:
                ov_target: torch.Tensor | None = None
                ov_arc: torch.Tensor | None = None
                ov_mask: torch.Tensor | None = None
                opp_raw_v2 = raw_both[v2_and_coach_courts, opp_side[v2_and_coach_courts]]
                if coach_buff is not None and n_coach_v2 > 0:
                    need_plan = court_reset[coach_v2_courts] | (~coach_plan_valid[:n_coach_v2])
                    if bool(need_plan.any().item()):
                        _refresh_coach_plans(need_plan)
                    ov_target = torch.zeros((n_v2_slots, 2), device=dev)
                    ov_arc = torch.zeros(n_v2_slots, device=dev)
                    ov_mask = torch.zeros(n_v2_slots, dtype=torch.bool, device=dev)
                    ov_target[coach_v2_slot_ids] = coach_plan_xy[:n_coach_v2]
                    ov_arc[coach_v2_slot_ids] = coach_plan_arc[:n_coach_v2]
                    ov_mask[coach_v2_slot_ids] = coach_plan_valid[:n_coach_v2]
                a_opp_v2, _, v2_info = v2_opp.step_raw_115(
                    opp_raw_v2,
                    target_lead_mask=target_lead_mask,
                    override_target_xy=ov_target,
                    override_arc=ov_arc,
                    override_mask=ov_mask,
                )
                act_both[v2_and_coach_courts, opp_side[v2_and_coach_courts]] = a_opp_v2
                if coach_buff is not None and n_coach_v2 > 0:
                    coach_tgt_xy = v2_info["tgt_xy"][coach_v2_slot_ids]
                    coach_should_hit = v2_info["should_hit"][coach_v2_slot_ids]
                    coach_is_serve = v2_info["is_serve"][coach_v2_slot_ids]

            if n_coach_champ > 0 and coach_champ_actor is not None:
                champ_rst = court_reset[coach_champ_courts]
                if champ_rst.any():
                    coach_champ_h = torch.where(champ_rst.unsqueeze(-1), torch.zeros_like(coach_champ_h), coach_champ_h)
                    coach_champ_last_a = torch.where(
                        champ_rst.unsqueeze(-1), torch.zeros_like(coach_champ_last_a), coach_champ_last_a
                    )
                champ_raw = raw_both[coach_champ_courts, opp_side[coach_champ_courts]]
                champ_feats, _ = preprocess_raw_115_to_140(champ_raw, coach_champ_last_a)
                a_opp_champ, h_opp_champ, _ = coach_champ_actor.step_features(champ_feats, coach_champ_h, champ_rst)
                act_both[coach_champ_courts, opp_side[coach_champ_courts]] = a_opp_champ
                coach_champ_h = h_opp_champ.detach()
                coach_champ_last_a = a_opp_champ.detach()

            if n_v1 > 0 and v1_opp is not None:
                v1_rst = court_reset[v1_courts]
                if v1_rst.any():
                    v1_last_a = torch.where(v1_rst.unsqueeze(-1), torch.zeros_like(v1_last_a), v1_last_a)
                v1_s = opp_side[v1_courts]
                r116_0 = extractor.build_raw_116_v1(0, v1_last_a, court_reset, v1_courts)
                r116_1 = extractor.build_raw_116_v1(1, v1_last_a, court_reset, v1_courts)
                r116 = torch.where((v1_s == 0).unsqueeze(-1), r116_0, r116_1)
                with torch.inference_mode():
                    a_opp_v1 = v1_opp(r116).to(device=dev, dtype=torch.float32)
                v1_last_a = a_opp_v1.clone()
                act_both[v1_courts, opp_side[v1_courts]] = a_opp_v1

            return act_both

        def _refresh_coach_plans(local_mask: torch.Tensor) -> None:
            """Select per-court state-conditioned pre-contact targets for V2-VR+ Stage 2B/2C swings."""
            if coach_buff is None or n_coach_v2 == 0:
                return
            v2_mask = local_mask[:n_coach_v2]
            if not bool(v2_mask.any().item()):
                return
            loc = v2_mask.nonzero(as_tuple=False).squeeze(-1)
            c_ids = coach_v2_courts[loc]
            l_sides = learner_side[c_ids]
            origins_c = base.scene.env_origins[c_ids]
            r0 = base._robots[0].data
            r1 = base._robots[1].data
            l_is_0 = (l_sides == 0).unsqueeze(-1)
            l_pos = torch.where(l_is_0, r0.root_pos_w[c_ids] - origins_c, r1.root_pos_w[c_ids] - origins_c)
            l_vel = torch.where(l_is_0, r0.root_lin_vel_w[c_ids], r1.root_lin_vel_w[c_ids])
            l_sgn = torch.where(l_sides == 0, 1.0, -1.0).unsqueeze(-1)
            pelvis_xy_l = l_pos[:, :2] * l_sgn
            pelvis_vel_l = l_vel[:, :2] * l_sgn
            c_sides = 1 - l_sides
            is_srv = (base.initial_hitter[c_ids] == c_sides) & (base.hit_count[c_ids, c_sides] == 0)
            tgt_c, arc_c, _ = coach_buff.select_pre_contact_targets(
                pelvis_xy_l, learner_pelvis_vel_l=pelvis_vel_l, court_slots=loc, is_serve=is_srv
            )
            coach_plan_xy[loc] = tgt_c
            coach_plan_arc[loc] = arc_c
            coach_plan_valid[loc] = True
            coach_last_target_xy[loc] = tgt_c

        def _apply_coach_kinematic_assist() -> None:
            """Layer 1b: bounded smooth horizontal velocity nudge on V2-VR+ robots only (Champion-VR+ stays pure)."""
            if coach_buff is None or coach_cfg is None or n_coach_v2 == 0:
                return
            origins_c = base.scene.env_origins[coach_v2_courts]
            coach_sides = 1 - learner_side[coach_v2_courts]
            for s in (0, 1):
                sel = (coach_sides == s).nonzero(as_tuple=False).squeeze(-1)
                if len(sel) == 0:
                    continue
                ids = coach_v2_courts[sel]
                rd = base._robots[s].data
                vel_6d, modified = compute_coach_kinematic_assist(
                    root_pos_local=rd.root_pos_w[ids] - origins_c[sel],
                    root_lin_vel_w=rd.root_lin_vel_w[ids],
                    root_ang_vel_w=rd.root_ang_vel_w[ids],
                    projected_gravity_b=rd.projected_gravity_b[ids],
                    target_xy_canon=coach_tgt_xy[sel],
                    coach_side=coach_sides[sel],
                    active_mask=~court_reset[ids],
                    coach_level=coach_buff.coach_level,
                    cfg=coach_cfg,
                )
                m_ids = ids[modified]
                if len(m_ids) == 0:
                    continue
                # Write ONLY the modified rows so untouched coach robots keep exact physics.
                base._robots[s].write_root_velocity_to_sim(vel_6d[modified], env_ids=m_ids)

        def _apply_coach_aimbot(done_mask: torch.Tensor) -> tuple[int, int]:
            """Layer 2 + 3: exact inverse-RK4 aimed launch velocity on the coach's genuine contact frame."""
            if coach_buff is None or coach_cfg is None or n_coach == 0:
                return 0, 0
            coach_sides = 1 - learner_side[coach_courts]
            foul = base.serve_height_fault[coach_courts] | base.double_hit_fault[coach_courts]
            jh = base.just_hit[coach_courts, coach_sides] & (~done_mask[coach_courts]) & (~foul)
            if not bool(jh.any().item()):
                return 0, 0
            hit_local = jh.nonzero(as_tuple=False).squeeze(-1)
            hit_courts = coach_courts[hit_local]
            hit_sides = coach_sides[hit_local]
            l_sides = learner_side[hit_courts]
            l_is_0 = (l_sides == 0).unsqueeze(-1)
            origins_h = base.scene.env_origins[hit_courts]

            c_sgn = torch.where(hit_sides == 0, 1.0, -1.0).unsqueeze(-1)
            l_sgn = torch.where(l_sides == 0, 1.0, -1.0).unsqueeze(-1)

            def _to_coach(vec: torch.Tensor) -> torch.Tensor:
                """Rotate a court-local 3-vector into the coach canonical frame (z preserved)."""
                rot = vec * c_sgn
                return torch.cat((rot[:, :2], vec[:, 2:3]), dim=-1)

            p0_c = _to_coach(base._shuttle.data.root_pos_w[hit_courts] - origins_h)
            v_raw_c = _to_coach(base._shuttle.data.root_lin_vel_w[hit_courts])

            def _side_pick(a0: torch.Tensor, a1: torch.Tensor) -> torch.Tensor:
                return torch.where(l_is_0, a0, a1)

            def _to_learner(vec: torch.Tensor) -> torch.Tensor:
                """Rotate a court-local 3-vector into the learner canonical frame (z preserved)."""
                rot = vec * l_sgn
                return torch.cat((rot[:, :2], vec[:, 2:3]), dim=-1)

            def _quat_to_learner(q: torch.Tensor) -> torch.Tensor:
                """Left-multiply a wxyz quaternion by the 180-deg yaw rotation when the learner is side 1."""
                rot180 = torch.stack((-q[:, 3], -q[:, 2], q[:, 1], q[:, 0]), dim=-1)
                return torch.where(l_is_0, q, rot180)

            r0 = base._robots[0].data
            r1 = base._robots[1].data
            pelvis_pos_l = _to_learner(
                _side_pick(r0.root_pos_w[hit_courts] - origins_h, r1.root_pos_w[hit_courts] - origins_h)
            )
            pelvis_vel_l = _to_learner(_side_pick(r0.root_lin_vel_w[hit_courts], r1.root_lin_vel_w[hit_courts]))
            pelvis_quat_l = _quat_to_learner(_side_pick(r0.root_quat_w[hit_courts], r1.root_quat_w[hit_courts]))
            racket_pos_l = _to_learner(
                _side_pick(
                    r0.body_link_pos_w[hit_courts, extractor._sweet_ids[0]] - origins_h,
                    r1.body_link_pos_w[hit_courts, extractor._sweet_ids[1]] - origins_h,
                )
            )
            is_opening = (base.initial_hitter[hit_courts] == hit_sides) & (base.hit_count[hit_courts, hit_sides] == 1)
            planned_c = torch.where(
                coach_plan_valid[hit_local].unsqueeze(-1),
                coach_plan_xy[hit_local],
                torch.full((len(hit_local), 2), float("nan"), device=dev),
            )

            v_final_c, valid, _cells = coach_buff.sample_aimed_velocities(
                p0_c,
                v_raw_c,
                pelvis_pos_l,
                pelvis_vel_l,
                pelvis_quat_l,
                racket_pos_l,
                is_opening,
                saveability_critic=saveability_critic,
                court_slots=hit_local,
                planned_target_xy_coach=planned_c,
            )
            n_hits = int(len(hit_local))
            n_val = int(valid.sum().item())
            if n_val == 0:
                return n_hits, 0
            v_xy = v_final_c[:, :2] * c_sgn
            v_world = torch.cat((v_xy, v_final_c[:, 2:3]), dim=-1)
            new_vel = torch.cat((v_world, base._shuttle.data.root_ang_vel_w[hit_courts]), dim=-1)
            base._shuttle.write_root_velocity_to_sim(new_vel[valid], env_ids=hit_courts[valid])
            if n_coach_v2 > 0:
                v2_hit_m = valid & (hit_local < n_coach_v2)
                if bool(v2_hit_m.any().item()):
                    v2_loc = hit_local[v2_hit_m]
                    aimed_l = coach_buff._cell_centers_learner[_cells[v2_hit_m]].to(dev)
                    coach_last_target_xy[v2_loc] = torch.stack((-aimed_l[:, 0], -aimed_l[:, 1]), dim=-1)
            if saveability_tracker is None:
                v_loc = hit_local[valid]
                coach_pending_xy[v_loc] = coach_buff._cell_centers_learner[_cells[valid]].to(dev)
                coach_pending_active[v_loc] = True
            return n_hits, n_val

        def _compute_eval_score(
            win_v1: float,
            win_v2: float,
            shf: float,
            dhf: float,
            fall: float,
            own_unforced: float,
            win_hist: float,
        ) -> float:
            if args_cli.fixed_init_benchmark or args_cli.rated_coach_checkpoint:
                win_term = win_hist
            elif n_v1 > 0 and n_v2 > 0:
                w_v2 = float(args_cli.eval_v2_weight)
                win_term = (1.0 - w_v2) * win_v1 + w_v2 * win_v2
            elif n_v2 > 0:
                win_term = win_v2
            elif n_v1 > 0:
                win_term = win_v1
            else:
                win_term = 0.0
            return win_term - 3.0 * (shf + dhf) - 1.5 * fall - float(args_cli.eval_own_err_weight) * own_unforced

        def _run_det_eval(n_steps: int, *, record: bool = True, audit: bool = False) -> dict:
            """Advance live courts deterministically; invalidate uncaptured rewind history."""
            nonlocal court_reset, learner_h, learner_last_a, ref_h
            if failure_ring is not None:
                failure_ring.clear()
                court_age.zero_()
                incoming_age.fill_(-1)
                incoming_pending.zero_()
                incoming_contact_age.fill_(-1)
                incoming_save_valid.zero_()
            if saveability_tracker is not None:
                saveability_tracker.reset_all()
            coach_pending_active.zero_()
            coach_plan_valid.zero_()
            student.eval()
            d_tally = {"self": [0, 0], "hist": [0, 0], "v2": [0, 0], "coach": [0, 0], "v1": [0, 0]}
            d_rallies = 0
            measure_serves = record and args_cli.serve_spawn_curriculum
            if measure_serves:
                pending_serve = torch.zeros_like(court_reset)
                clean_opening = torch.zeros_like(court_reset)
                serve_attempts = clean_serves = 0
            d_timeouts = 0
            d_falls = 0
            d_shf = 0
            d_dhf = 0
            d_out = 0
            d_own_out = 0
            d_own_out_r = 0
            d_own_net = 0
            d_own_onside = 0
            d_own_foul = 0
            d_fh_saves = 0
            d_bh_saves = 0
            d_fh_misses = 0
            d_bh_misses = 0
            d_hits = 0.0
            d_max_hits = 0
            d_rallies_ge50 = 0
            d_rallies_ge50_stable = 0
            d_group_max_hits = {name: 0 for name in d_tally}
            d_group_ge50 = {name: 0 for name in d_tally}
            d_group_ge50_stable = {name: 0 for name in d_tally}
            d_group_rallies = {name: 0 for name in d_tally}
            d_place = [0, 0.0, 0.0, 0.0, 0, 0, 0, 0.0, 0.0, 0.0]
            # n, placement, distance, required speed, near/far/lateral, outgoing speed/net/time
            d_place_groups = {name: [0, 0.0, 0.0, 0.0, 0, 0, 0, 0.0, 0.0, 0.0] for name in d_tally}
            d_move = [0, 0, 0.0]  # resolved, opponent returned, actual opponent travel
            d_move_groups = {name: [0, 0, 0.0] for name in d_tally}
            place_pending = torch.zeros(n_courts, dtype=torch.bool, device=dev)
            place_opp_start = torch.zeros((n_courts, 2), dtype=torch.float32, device=dev)
            categories = (
                "rallies",
                "wins",
                "learner_falls",
                "losses_with_learner_fall",
                "losses_without_fall_serve_or_double_hit",
                "losses_without_fall_out",
                "losses_without_fall_net",
                "other_losses_without_fall",
                "rallies_at_least_four_hits",
                "learner_falls_in_rallies_at_least_four_hits",
                "losses_without_fall_own_side_landing",
                "untouched_opening_landing_loss",
                "missed_first_return_loss",
                "missed_later_return_loss",
                "unclassified_remaining_loss",
                "fall_before_first_legal_hit",
                "fall_within_300ms_of_own_hit",
                "fall_more_than_300ms_after_own_hit",
            )
            counts = torch.zeros((5, len(categories)), dtype=torch.long, device=dev) if audit else None
            group_boundaries = torch.tensor([c_self_end, c_hist_end, c_v2_end, c_coach_end], device=dev)
            group_names = ("self", "hist", "v2", "coach", "v1")

            def _opp_xy_canon(ids: torch.Tensor) -> torch.Tensor:
                xy = torch.empty((len(ids), 2), dtype=torch.float32, device=dev)
                origins = base.scene.env_origins[ids, :2]
                for side in (0, 1):
                    selected = opp_side[ids] == side
                    if selected.any():
                        xy[selected] = base._robots[side].data.root_pos_w[ids[selected], :2] - origins[selected]
                signs = torch.where(learner_side[ids] == 0, 1.0, -1.0).unsqueeze(-1)
                return xy * signs

            with torch.no_grad():
                for _ in range(int(n_steps)):
                    raw0 = extractor.build_raw_115(0, court_reset)
                    raw1 = extractor.build_raw_115(1, court_reset)
                    raw_both, _, feats, _ = _extract_learner_inputs(raw0, raw1, court_reset)

                    if court_reset.any():
                        learner_h = torch.where(court_reset.unsqueeze(-1), torch.zeros_like(learner_h), learner_h)
                        learner_last_a = torch.where(
                            court_reset.unsqueeze(-1), torch.zeros_like(learner_last_a), learner_last_a
                        )
                        ref_h = torch.where(court_reset.unsqueeze(-1), torch.zeros_like(ref_h), ref_h)

                    mu, h_next, _ = student.step_features(feats, learner_h, court_reset)
                    _, ref_h_next, _ = ref_actor.step_features(feats, ref_h, court_reset)
                    act = mu.clamp(-6.0, 6.0)

                    opp_side = 1 - learner_side
                    act_both = _step_opponents(raw_both, opp_side, act)
                    _apply_coach_kinematic_assist()

                    eval_ball_z_before = base._shuttle.data.root_pos_w[:, 2] - base.scene.env_origins[:, 2]
                    _, _, terminated, truncated, _ = raw_env.step(torch.cat((act_both[:, 0], act_both[:, 1]), dim=-1))

                    origins = base.scene.env_origins
                    eval_learner_tilt = torch.zeros(n_courts, dtype=torch.float32, device=dev)
                    for s in (0, 1):
                        rd = base._robots[s].data
                        h_rel = rd.root_pos_w[:, 2] - origins[:, 2]
                        tilt = torch.acos((-rd.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
                        eval_learner_tilt = torch.where(learner_side == s, tilt, eval_learner_tilt)
                        fallen_now = (h_rel < 0.45) | (tilt > 1.25)
                        if audit:
                            hit_age_steps = base.episode_length_buf - base.outgoing_eval_step[:, s] + 1
                            phase = torch.where(base.hit_count[:, s] == 0, 0, torch.where(hit_age_steps <= 15, 1, 2))
                            first_fall_phase[:, s] = torch.where(
                                fallen_now & ~court_fell[:, s], phase, first_fall_phase[:, s]
                            )
                        court_fell[:, s] |= fallen_now

                    term_mask = base.rally_resolved | terminated
                    tout_mask = (~term_mask) & truncated
                    done_mask = term_mask | tout_mask
                    if measure_serves:
                        # Only serves observed from reset, with deterministic learner actions.
                        pending_serve |= court_reset & (base.initial_hitter == learner_side)
                        clean_opening[court_reset] = False
                        first_hit = (
                            pending_serve
                            & base.just_hit[all_courts, learner_side]
                            & (base.hit_count[all_courts, learner_side] == 1)
                            & (base.hit_count[all_courts, opp_side] == 0)
                        )
                        ids = first_hit.nonzero(as_tuple=False).flatten()
                        if len(ids):
                            pos = (base._shuttle.data.root_pos_w[ids] - origins[ids]).clone()
                            vel = base._shuttle.data.root_lin_vel_w[ids].clone()
                            sign = (1 - 2 * learner_side[ids]).unsqueeze(-1)
                            pos[:, :2] *= sign
                            vel[:, :2] *= sign
                            _, quality = outgoing_shot_quality_reward(pos, vel)
                            clean_opening[ids] = quality["clean_legal"] & quality["landed"]
                        settled = pending_serve & (done_mask | base.just_hit[all_courts, opp_side])
                        serve_attempts += int(settled.sum())
                        clean_serves += int(
                            (settled & clean_opening & ~base.double_hit_fault & ~base.serve_height_fault).sum()
                        )
                        pending_serve &= ~settled
                    _apply_coach_aimbot(done_mask)
                    if coach_buff is not None and n_coach > 0:
                        l_jh_c_eval = base.just_hit[coach_courts, learner_side[coach_courts]] & (
                            ~done_mask[coach_courts]
                        )
                        if bool(l_jh_c_eval.any().item()):
                            _refresh_coach_plans(l_jh_c_eval)

                    if record and args_cli.placement_bonus != 0.0:
                        opp_jh_eval = base.just_hit[all_courts, opp_side]
                        opponent_failed_rally = term_mask & (base.rally_loser == opp_side)
                        learner_hit_again = base.just_hit[all_courts, learner_side]
                        resolve = place_pending & (opp_jh_eval | opponent_failed_rally)
                        discard = place_pending & (~resolve) & (done_mask | learner_hit_again)
                        if resolve.any():
                            resolve_ids = resolve.nonzero(as_tuple=False).squeeze(-1)
                            travel = (_opp_xy_canon(resolve_ids) - place_opp_start[resolve_ids]).norm(dim=-1)
                            returned = opp_jh_eval[resolve_ids]
                            d_move[0] += len(resolve_ids)
                            d_move[1] += int(returned.sum().item())
                            d_move[2] += float(travel.sum().item())
                            resolve_groups = torch.bucketize(resolve_ids, group_boundaries, right=True)
                            for group_index, name in enumerate(group_names):
                                selected = resolve_groups == group_index
                                if selected.any():
                                    d_move_groups[name][0] += int(selected.sum().item())
                                    d_move_groups[name][1] += int(returned[selected].sum().item())
                                    d_move_groups[name][2] += float(travel[selected].sum().item())
                            place_pending[resolve_ids] = False
                        place_pending[discard] = False

                    if record:
                        l_jh_eval = base.just_hit[all_courts, learner_side]
                        if bool(l_jh_eval.any().item()):
                            jh_ids = l_jh_eval.nonzero(as_tuple=False).squeeze(-1)
                            jh_y_c = (base._shuttle.data.root_pos_w[jh_ids, 1] - origins[jh_ids, 1]) * torch.where(
                                learner_side[jh_ids] == 0, 1.0, -1.0
                            )
                            d_fh_saves += int((jh_y_c < -1.0).sum().item())
                            d_bh_saves += int((jh_y_c > 1.0).sum().item())
                            if args_cli.placement_bonus != 0.0:
                                sh_p_c = (base._shuttle.data.root_pos_w[jh_ids] - origins[jh_ids]).clone()
                                sh_v_c = base._shuttle.data.root_lin_vel_w[jh_ids].clone()
                                signs = torch.where(learner_side[jh_ids] == 0, 1.0, -1.0).unsqueeze(-1)
                                sh_p_c[:, :2] *= signs
                                sh_v_c[:, :2] *= signs
                                _, shot_info = outgoing_shot_quality_reward(sh_p_c, sh_v_c)
                                under_cap = (
                                    base.hit_count[jh_ids, learner_side[jh_ids]] <= int(args_cli.clean_shot_max_hits)
                                    if args_cli.clean_shot_max_hits > 0
                                    else torch.ones_like(shot_info["clean_legal"])
                                )
                                opening = (
                                    (base.initial_hitter[jh_ids] == learner_side[jh_ids])
                                    & (base.hit_count[jh_ids, learner_side[jh_ids]] == 1)
                                    & (base.hit_count[jh_ids, opp_side[jh_ids]] == 0)
                                )
                                foul = base.serve_height_fault[jh_ids] | base.double_hit_fault[jh_ids]
                                eligible = (
                                    under_cap & (~opening) & (~foul) & (~court_fell[jh_ids, learner_side[jh_ids]])
                                )
                                _, place_info = dynamic_placement_reward(
                                    shot_info,
                                    feats[jh_ids, 112:114],
                                    feats[jh_ids, 117:119],
                                    torch.minimum(eval_ball_z_before[jh_ids], sh_p_c[:, 2]),
                                    eval_learner_tilt[jh_ids],
                                    eligible,
                                    placement_bonus=0.0,
                                )
                                valid_place = place_info["eligible"]
                                hit_groups = torch.bucketize(jh_ids, group_boundaries, right=True)
                                stat_groups = [(torch.ones_like(valid_place), d_place)]
                                stat_groups.extend(
                                    (hit_groups == group_index, d_place_groups[name])
                                    for group_index, name in enumerate(group_names)
                                )
                                for selected, stats in stat_groups:
                                    selected &= valid_place
                                    n_selected = int(selected.sum().item())
                                    if n_selected == 0:
                                        continue
                                    stats[0] += n_selected
                                    stats[1] += float(place_info["placement_score"][selected].sum().item())
                                    stats[2] += float(place_info["d_open"][selected].sum().item())
                                    stats[3] += float(place_info["v_req"][selected].sum().item())
                                    stats[4] += int(place_info["near_mask"][selected].sum().item())
                                    stats[5] += int(place_info["far_mask"][selected].sum().item())
                                    stats[6] += int(place_info["lateral_mask"][selected].sum().item())
                                    stats[7] += float(sh_v_c[selected].norm(dim=-1).sum().item())
                                    stats[8] += float(shot_info["net_clearance"][selected].sum().item())
                                    stats[9] += float(shot_info["t_land"][selected].sum().item())
                                new_pending = valid_place & (~done_mask[jh_ids])
                                if new_pending.any():
                                    new_ids = jh_ids[new_pending]
                                    place_pending[new_ids] = True
                                    place_opp_start[new_ids] = _opp_xy_canon(new_ids)

                    learner_h = h_next.detach()
                    learner_last_a = act.detach()
                    ref_h = ref_h_next.detach()
                    court_reset = done_mask.clone()

                    if done_mask.any():
                        done_ids = done_mask.nonzero(as_tuple=False).squeeze(-1)
                        if record:
                            loser = base.rally_loser[done_ids]
                            valid = (loser >= 0) & (loser <= 1) & (~tout_mask[done_ids])
                            if valid.any():
                                v_ids = done_ids[valid]
                                v_ls = learner_side[v_ids]
                                v_won = loser[valid] != v_ls
                                learner_fell = court_fell[v_ids, v_ls]
                                hits = base.hit_count[v_ids].sum(dim=-1)
                                d_rallies += len(v_ids)
                                d_falls += int(learner_fell.sum().item())
                                d_shf += int(base.serve_height_fault[v_ids].sum().item())
                                d_dhf += int(base.double_hit_fault[v_ids].sum().item())
                                d_out += int(base.out_fault[v_ids].sum().item())
                                d_hits += float(hits.float().sum().item())
                                d_max_hits = max(d_max_hits, int(hits.max().item()))
                                d_rallies_ge50 += int((hits >= 50).sum().item())
                                _foul = base.serve_height_fault[v_ids] | base.double_hit_fault[v_ids]
                                stable_50 = (hits >= 50) & (~_foul) & (~court_fell[v_ids].any(dim=-1))
                                d_rallies_ge50_stable += int(stable_50.sum().item())
                                _out = (~_foul) & base.out_fault[v_ids]
                                _net = (~_foul) & (~_out) & base.net_fault[v_ids]
                                _onside = own_side_landing_loss(
                                    base.shuttle_landed[v_ids],
                                    loser[valid],
                                    base.last_hitter[v_ids],
                                    _foul | _out | _net,
                                )
                                _lost = ~v_won
                                _stand_miss = (
                                    _lost
                                    & (~learner_fell)
                                    & (~_foul)
                                    & (~_out)
                                    & (~_net)
                                    & (~_onside)
                                    & base.shuttle_landed[v_ids]
                                )
                                _v_y_c = (base._shuttle.data.root_pos_w[v_ids, 1] - origins[v_ids, 1]) * torch.where(
                                    v_ls == 0, 1.0, -1.0
                                )
                                d_own_foul += int((_lost & _foul).sum().item())
                                d_own_out += int((_lost & _out).sum().item())
                                d_own_out_r += int((_lost & _out & (_v_y_c < 0.0)).sum().item())
                                d_own_net += int((_lost & _net).sum().item())
                                d_own_onside += int((_lost & _onside).sum().item())
                                d_fh_misses += int((_stand_miss & (_v_y_c < -1.0)).sum().item())
                                d_bh_misses += int((_stand_miss & (_v_y_c > 1.0)).sum().item())
                                if counts is not None:
                                    standing_loss = ~v_won & ~learner_fell
                                    foul = base.serve_height_fault[v_ids] | base.double_hit_fault[v_ids]
                                    out = ~foul & base.out_fault[v_ids]
                                    net = ~foul & ~out & base.net_fault[v_ids]
                                    long_rally = hits >= 4
                                    own_side_landing = own_side_landing_loss(
                                        base.shuttle_landed[v_ids],
                                        loser[valid],
                                        base.last_hitter[v_ids],
                                        foul | out | net,
                                    )
                                    ordinary_landing_loss = (
                                        standing_loss & ~foul & ~out & ~net & base.shuttle_landed[v_ids]
                                    )
                                    last_contact = base.last_hitter[v_ids]
                                    missed = ordinary_landing_loss & (last_contact == 1 - v_ls)
                                    opened = base.initial_hitter[v_ids] == v_ls
                                    has_previously_returned = base.hit_count[v_ids, v_ls] > opened.long()
                                    untouched = ordinary_landing_loss & (last_contact < 0)
                                    remaining = (
                                        standing_loss & ~foul & ~out & ~net & ~own_side_landing & ~missed & ~untouched
                                    )
                                    fall_phase = first_fall_phase[v_ids, v_ls]
                                    indicators = torch.stack(
                                        (
                                            torch.ones_like(v_won),
                                            v_won,
                                            learner_fell,
                                            ~v_won & learner_fell,
                                            standing_loss & foul,
                                            standing_loss & out,
                                            standing_loss & net,
                                            standing_loss & ~foul & ~out & ~net,
                                            long_rally,
                                            learner_fell & long_rally,
                                            standing_loss & own_side_landing,
                                            untouched,
                                            missed & ~has_previously_returned,
                                            missed & has_previously_returned,
                                            remaining,
                                            learner_fell & (fall_phase == 0),
                                            learner_fell & (fall_phase == 1),
                                            learner_fell & (fall_phase == 2),
                                        ),
                                        dim=-1,
                                    )
                                    groups = torch.bucketize(v_ids, group_boundaries, right=True)
                                    counts.index_add_(0, groups, indicators.long())
                                for key, lo, hi in (
                                    ("self", 0, c_self_end),
                                    ("hist", c_self_end, c_hist_end),
                                    ("v2", c_hist_end, c_v2_end),
                                    ("coach", c_v2_end, c_coach_end),
                                    ("v1", c_coach_end, n_courts),
                                ):
                                    m_g = (v_ids >= lo) & (v_ids < hi)
                                    if m_g.any():
                                        d_tally[key][0] += int(v_won[m_g].sum().item())
                                        d_tally[key][1] += int(m_g.sum().item())
                                        d_group_rallies[key] += int(m_g.sum().item())
                                        d_group_max_hits[key] = max(d_group_max_hits[key], int(hits[m_g].max().item()))
                                        d_group_ge50[key] += int((hits[m_g] >= 50).sum().item())
                                        d_group_ge50_stable[key] += int(stable_50[m_g].sum().item())

                            # Length and stability are valid even when a long rally ends by
                            # timeout.  Only win/loss and own-error attribution exclude it.
                            timeout_ids = done_ids[tout_mask[done_ids]]
                            if len(timeout_ids):
                                timeout_hits = base.hit_count[timeout_ids].sum(dim=-1)
                                timeout_foul = (
                                    base.serve_height_fault[timeout_ids] | base.double_hit_fault[timeout_ids]
                                )
                                timeout_stable = (
                                    (timeout_hits >= 50) & (~timeout_foul) & (~court_fell[timeout_ids].any(dim=-1))
                                )
                                d_timeouts += len(timeout_ids)
                                d_hits += float(timeout_hits.float().sum().item())
                                d_max_hits = max(d_max_hits, int(timeout_hits.max().item()))
                                d_rallies_ge50 += int((timeout_hits >= 50).sum().item())
                                d_rallies_ge50_stable += int(timeout_stable.sum().item())
                                for key, lo, hi in (
                                    ("self", 0, c_self_end),
                                    ("hist", c_self_end, c_hist_end),
                                    ("v2", c_hist_end, c_v2_end),
                                    ("coach", c_v2_end, c_coach_end),
                                    ("v1", c_coach_end, n_courts),
                                ):
                                    m_g = (timeout_ids >= lo) & (timeout_ids < hi)
                                    if m_g.any():
                                        d_group_rallies[key] += int(m_g.sum().item())
                                        d_group_max_hits[key] = max(
                                            d_group_max_hits[key], int(timeout_hits[m_g].max().item())
                                        )
                                        d_group_ge50[key] += int((timeout_hits[m_g] >= 50).sum().item())
                                        d_group_ge50_stable[key] += int(timeout_stable[m_g].sum().item())

                        base._reset_idx(done_ids)
                        court_fell[done_ids] = False
                        first_fall_phase[done_ids] = -1
                        court_min_rk_dist[done_ids] = 9.9
                        court_age[done_ids] = 0
                        incoming_age[done_ids] = -1
                        incoming_pending[done_ids] = False
                        incoming_contact_age[done_ids] = -1
                        incoming_save_valid[done_ids] = False
                        learner_side[done_ids] = torch.randint(0, 2, (len(done_ids),), device=dev, dtype=torch.long)

                        if n_hist > 0:
                            in_hist = (done_ids >= c_self_end) & (done_ids < c_hist_end)
                            if in_hist.any():
                                h_loc_all = done_ids[in_hist] - c_self_end
                                hist_assign[h_loc_all] = _sample_hist_slots(len(h_loc_all))

                        if n_coach > 0:
                            in_coach = (done_ids >= c_v2_end) & (done_ids < c_coach_end)
                            if in_coach.any():
                                c_loc_done = done_ids[in_coach] - c_v2_end
                                coach_pending_active[c_loc_done] = False
                                coach_plan_valid[c_loc_done] = False
                                if n_coach_v2 > 0:
                                    v2_done = c_loc_done[c_loc_done < n_coach_v2]
                                    if len(v2_done) > 0:
                                        coach_last_target_xy[v2_done, 0] = 3.5
                                        coach_last_target_xy[v2_done, 1] = 0.0

                        if n_v1 > 0:
                            in_v1 = done_ids >= c_coach_end
                            if in_v1.any():
                                v1_d_all = done_ids[in_v1]
                                new_v1_side = 1 - learner_side[v1_d_all]
                                for s in (0, 1):
                                    m = new_v1_side == s
                                    if m.any():
                                        reset_v1_side_pose(base, v1_d_all[m], s)

                        base.scene.write_data_to_sim()
                        base.sim.forward()

            d_length_rallies = d_rallies + d_timeouts
            result = {
                "rallies": float(d_rallies),
                "length_rallies": float(d_length_rallies),
                "timeout_rallies": float(d_timeouts),
                "win_v1": d_tally["v1"][0] / max(1, d_tally["v1"][1]),
                "win_v2": d_tally["v2"][0] / max(1, d_tally["v2"][1]),
                "win_coach": d_tally["coach"][0] / max(1, d_tally["coach"][1]),
                "hist_rallies": d_tally["hist"][1],
                "win_hist": d_tally["hist"][0] / max(1, d_tally["hist"][1]),
                "win_self": d_tally["self"][0] / max(1, d_tally["self"][1]),
                "fall": d_falls / max(1, d_rallies),
                "shf": d_shf / max(1, d_rallies),
                "dhf": d_dhf / max(1, d_rallies),
                "out": d_out / max(1, d_rallies),
                "own_out": d_own_out / max(1, d_rallies),
                "own_out_r": d_own_out_r / max(1, d_rallies),
                "own_net": d_own_net / max(1, d_rallies),
                "own_onside": d_own_onside / max(1, d_rallies),
                "own_foul": d_own_foul / max(1, d_rallies),
                "own_err": (d_own_out + d_own_net + d_own_onside + d_own_foul + d_falls) / max(1, d_rallies),
                "fh_save_rate": d_fh_saves / max(1, d_fh_saves + d_fh_misses),
                "bh_save_rate": d_bh_saves / max(1, d_bh_saves + d_bh_misses),
                "fh_miss_rate": d_fh_misses / max(1, d_rallies),
                "bh_miss_rate": d_bh_misses / max(1, d_rallies),
                "hits": d_hits / max(1, d_length_rallies),
                "max_rally_hits": float(d_max_hits),
                "rallies_ge50": float(d_rallies_ge50),
                "rally_ge50_rate": d_rallies_ge50 / max(1, d_length_rallies),
                "rallies_ge50_stable": float(d_rallies_ge50_stable),
                "rally_ge50_stable_rate": d_rallies_ge50_stable / max(1, d_length_rallies),
                "self_max_rally_hits": float(d_group_max_hits["self"]),
                "self_rallies_ge50": float(d_group_ge50["self"]),
                "self_rally_ge50_rate": d_group_ge50["self"] / max(1, d_group_rallies["self"]),
                "self_rallies_ge50_stable": float(d_group_ge50_stable["self"]),
                "self_rally_ge50_stable_rate": d_group_ge50_stable["self"] / max(1, d_group_rallies["self"]),
                "rally_length_by_opponent": {
                    name: {
                        "rallies": float(d_group_rallies[name]),
                        "max_hits": float(d_group_max_hits[name]),
                        "rallies_ge50": float(d_group_ge50[name]),
                        "rallies_ge50_stable": float(d_group_ge50_stable[name]),
                    }
                    for name in d_tally
                },
            }
            if args_cli.placement_bonus != 0.0:

                def _placement_stats(stats: list) -> dict[str, float]:
                    n = max(1, int(stats[0]))
                    return {
                        "eligible_hits": float(stats[0]),
                        "score": stats[1] / n,
                        "d_open": stats[2] / n,
                        "v_req": stats[3] / n,
                        "near_rate": stats[4] / n,
                        "far_rate": stats[5] / n,
                        "lateral_rate": stats[6] / n,
                        "outgoing_speed": stats[7] / n,
                        "net_clearance": stats[8] / n,
                        "flight_time": stats[9] / n,
                    }

                def _movement_stats(stats: list) -> dict[str, float]:
                    n = max(1, int(stats[0]))
                    return_rate = stats[1] / n
                    return {
                        "resolved_shots": float(stats[0]),
                        "return_rate": return_rate,
                        "forced_no_return_rate": (1.0 - return_rate) if int(stats[0]) > 0 else 0.0,
                        "travel_m": stats[2] / n,
                    }

                result.update({f"placement_{key}": value for key, value in _placement_stats(d_place).items()})
                result.update({f"opponent_{key}": value for key, value in _movement_stats(d_move).items()})
                result["placement_opponents"] = {
                    name: {**_placement_stats(d_place_groups[name]), **_movement_stats(d_move_groups[name])}
                    for name in group_names
                }
            if counts is not None:
                result["opponents"] = {
                    name: dict(zip(categories, row, strict=True))
                    for name, row in zip(d_tally, counts.tolist(), strict=True)
                }
            if measure_serves:
                result.update(serve_attempts=serve_attempts, clean_serves=clean_serves)
            return result

        if args_cli.history_checkpoint and n_hist > 0:
            hist_assign.copy_(_sample_hist_slots(n_hist))

        # Desynchronize the courts into steady-state multi-hit play.
        if args_cli.pre_rollout_steps > 0:
            _run_det_eval(args_cli.pre_rollout_steps, record=False)

        # Measure exact zero-noise Phase 1 baseline on identical steady-state courts
        if args_cli.eval_resume_only or (
            args_cli.det_eval_interval > 0 and (start_iter == 0 or args_cli.eval_resume_baseline)
        ):
            det0 = _run_det_eval(args_cli.det_eval_steps, record=True, audit=args_cli.eval_resume_only)
            baseline_own_u = det0["own_out"] + det0["own_net"] + det0["own_onside"]
            baseline_score = _compute_eval_score(
                det0["win_v1"], det0["win_v2"], det0["shf"], det0["dhf"], det0["fall"], baseline_own_u, det0["win_hist"]
            )
            if start_iter == 0:
                best_det_score = baseline_score
            coach_champ_best_score = baseline_score
            baseline_label = "Phase1" if start_iter == 0 else f"resume-{start_iter - 1}"
            coach_tag0 = (
                f" winC={100 * det0['win_coach']:.1f}% lvl={coach_buff.coach_level:.2f}"
                if (n_coach > 0 and coach_buff is not None)
                else (f" winC={100 * det0['win_coach']:.1f}%" if n_coach > 0 else "")
            )
            place_tag0 = (
                f" place={det0['placement_score']:.3f} d={det0['placement_d_open']:.2f}m "
                f"shotV={det0['placement_outgoing_speed']:.2f}m/s "
                f"oppMove={det0['opponent_travel_m']:.2f}m noRet={100 * det0['opponent_forced_no_return_rate']:.1f}%"
                if args_cli.placement_bonus != 0.0
                else ""
            )
            print(
                f"[RL-V3 DET-EVAL] baseline({baseline_label}) | rallies={int(det0['rallies'])} "
                f"winV1={100 * det0['win_v1']:.1f}% winV2={100 * det0['win_v2']:.1f}% "
                f"winH={100 * det0['win_hist']:.1f}% winS={100 * det0['win_self']:.1f}%{coach_tag0} | "
                f"fall={100 * det0['fall']:.2f}% ownErr={100 * det0['own_err']:.1f}%"
                f"(net={100 * det0['own_net']:.1f},out={100 * det0['own_out']:.1f}/R={100 * det0['own_out_r']:.1f},own={100 * det0['own_onside']:.1f}) "
                f"fhSave={100 * det0['fh_save_rate']:.1f}%(bh={100 * det0['bh_save_rate']:.1f}%) "
                f"fhMiss={100 * det0['fh_miss_rate']:.1f}%(bh={100 * det0['bh_miss_rate']:.1f}%) "
                f"shf={100 * det0['shf']:.2f}% dhf={100 * det0['dhf']:.2f}% "
                f"hits={det0['hits']:.2f} max={int(det0['max_rally_hits'])} ge50={int(det0['rallies_ge50'])} "
                f"selfMax={int(det0['self_max_rally_hits'])} self50={int(det0['self_rallies_ge50'])}"
                f"{place_tag0} | score={baseline_score:.4f}",
                flush=True,
            )
            if start_iter > 0:
                (log_dir / "resume_baseline.json").write_text(
                    json.dumps(
                        {"checkpoint": args_cli.resume, "iteration": start_iter - 1, "score": baseline_score, **det0},
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            if args_cli.eval_resume_only:
                return

        ema_initialized = False
        ema_win_self = 0.5
        ema_win_hist = 0.5
        ema_win_v2 = 0.5
        ema_win_v1 = 0.5
        ema_fall = 0.0
        ema_shf = 0.0
        ema_dhf = 0.0
        ema_out = 0.15
        ema_own_u = 0.12
        ema_hits = 4.0
        last_archive_it = start_iter if args_cli.history_checkpoint else 0

        sched_start = max(start_iter + args_cli.resume_critic_warmup_iters, args_cli.critic_warmup_iters)
        kl_start, kl_end = args_cli.kl_schedule_range or (sched_start, args_cli.max_iterations)
        t_wall0 = time.time()
        for it in range(start_iter, args_cli.max_iterations):
            t_it0 = time.time()
            in_warmup = (it < args_cli.critic_warmup_iters) or (
                start_iter > 0 and it < start_iter + args_cli.resume_critic_warmup_iters
            )
            kl_leg = _cosine_sched(
                it,
                kl_start,
                kl_end,
                args_cli.kl_anchor_leg_start,
                args_cli.kl_anchor_leg_end,
            )
            kl_upper = _cosine_sched(
                it,
                kl_start,
                kl_end,
                args_cli.kl_anchor_upper_start,
                args_cli.kl_anchor_upper_end,
            )
            for pg in actor_opt.param_groups:
                pg["lr"] = lr_act_now

            student.eval()
            critic.eval()
            std_now = _get_std()
            old_std_active = std_now[active_idx_t].detach()

            tally = {"self": [0, 0], "hist": [0, 0], "v2": [0, 0], "coach": [0, 0], "v1": [0, 0]}
            ep_rallies = 0
            ep_falls = 0
            ep_shf = 0
            ep_dhf = 0
            ep_out = 0
            ep_own_u = 0
            ep_hits = 0.0
            ep_stab_pen_sum = 0.0
            ep_shot_rew_sum = 0.0
            ep_shot_clean = 0
            ep_shot_n = 0
            ep_place_rew_sum = 0.0
            ep_place_score_sum = 0.0
            ep_place_d_open_sum = 0.0
            ep_place_v_req_sum = 0.0
            ep_place_eligible = 0
            ep_place_near = 0
            ep_place_far = 0
            ep_place_lateral = 0
            ep_coach_aim_hits = 0
            ep_coach_aim_valid = 0
            failure_events_this_iter = 0
            use_shot_shaping = (
                args_cli.clean_shot_bonus != 0.0
                or args_cli.placement_bonus != 0.0
                or args_cli.shot_net_margin_coef != 0.0
                or args_cli.shot_out_margin_coef != 0.0
                or args_cli.shot_own_side_coef != 0.0
                or args_cli.wide_fh_save_bonus != 0.0
                or args_cli.wide_bh_save_bonus != 0.0
            )

            with torch.no_grad():
                for step in range(h_steps):
                    if step % c_len == 0:
                        buf_h_inits[step // c_len] = learner_h

                    raw0 = extractor.build_raw_115(0, court_reset)
                    raw1 = extractor.build_raw_115(1, court_reset)
                    raw_both, l_raw, feats, priv = _extract_learner_inputs(raw0, raw1, court_reset)

                    if court_reset.any():
                        learner_h = torch.where(court_reset.unsqueeze(-1), torch.zeros_like(learner_h), learner_h)
                        learner_last_a = torch.where(
                            court_reset.unsqueeze(-1), torch.zeros_like(learner_last_a), learner_last_a
                        )
                        ref_h = torch.where(court_reset.unsqueeze(-1), torch.zeros_like(ref_h), ref_h)

                    mu, h_next, _ = student.step_features(feats, learner_h, court_reset)
                    h_next_norm = student.gru_ln(h_next)
                    val = critic(student.obs_norm(feats), h_next_norm, priv)
                    ref_mu, ref_h_next, _ = ref_actor.step_features(feats, ref_h, court_reset)

                    # PPO scores the Gaussian latent; clipping is only the actuator interface.
                    latent, act, logp = sample_clipped_gaussian(mu, old_std_active, active_idx_t)

                    # Opponents: self (0..c_self_end), hist (..c_hist_end), V2 (..c_v2_end), coach (..c_coach_end), V1
                    opp_side = 1 - learner_side
                    act_both = _step_opponents(raw_both, opp_side, act)

                    # Smoothness penalty before updating last_a
                    smooth_rew = (
                        args_cli.smooth_coef * (act - learner_last_a).square().sum(dim=-1) * (~court_reset).float()
                    )
                    ball_z_before = base._shuttle.data.root_pos_w[:, 2] - base.scene.env_origins[:, 2]
                    if failure_ring is not None:
                        incoming_age[court_reset] = -1
                        incoming_contact_age[court_reset] = -1
                        incoming_pending[court_reset] = False
                        start_incoming = incoming_pending & ~court_reset
                        continue_incoming = (incoming_age >= 0) & ~court_reset & ~start_incoming
                        incoming_age[continue_incoming] += 1
                        incoming_age[start_incoming] = 0
                        incoming_contact_age[start_incoming] = -1
                        incoming_pending.zero_()
                        failure_ring.append(
                            RewindRecord(
                                state=capture_court_state(base, failure_capture_ids),
                                action_both=act_both[failure_capture_ids],
                                learner_h=learner_h[failure_capture_ids],
                                learner_last_a=learner_last_a[failure_capture_ids],
                                ref_h=ref_h[failure_capture_ids],
                                court_reset=court_reset[failure_capture_ids],
                                court_fell=court_fell[failure_capture_ids],
                                min_racket_distance=court_min_rk_dist[failure_capture_ids],
                                learner_raw_obs=(
                                    l_raw[failure_capture_ids] if args_cli.failure_prefix_steps > 0 else None
                                ),
                            )
                        )

                    # Layer 1b: velocity-only assist on coach robots, applied after the rewind ring has
                    # recorded this step's pre-physics state so snapshots stay bit-exact.
                    _apply_coach_kinematic_assist()

                    _, _, terminated, truncated, _ = raw_env.step(torch.cat((act_both[:, 0], act_both[:, 1]), dim=-1))
                    court_age += 1

                    # Per-step rewards
                    rew = smooth_rew.clone()
                    origins = base.scene.env_origins
                    newly_fell_learner = torch.zeros(n_courts, dtype=torch.bool, device=dev)
                    learner_tilt = torch.zeros(n_courts, dtype=torch.float32, device=dev)
                    for s in (0, 1):
                        rd = base._robots[s].data
                        h_rel = rd.root_pos_w[:, 2] - origins[:, 2]
                        tilt = torch.acos((-rd.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
                        already_fell = court_fell[:, s]
                        is_learner_s = learner_side == s
                        learner_tilt = torch.where(is_learner_s, tilt, learner_tilt)
                        if (
                            args_cli.tilt_margin_coef != 0.0
                            or args_cli.height_margin_coef != 0.0
                            or args_cli.brake_angvel_coef != 0.0
                        ):
                            ang_vel_xy_norm = rd.root_ang_vel_b[:, :2].norm(dim=-1)
                            stab_pen = stability_margin_penalty(
                                h_rel,
                                tilt,
                                ang_vel_xy_norm,
                                already_fell,
                                dt=float(base.step_dt),
                                tilt_margin_rad=args_cli.tilt_margin_rad,
                                tilt_coef=args_cli.tilt_margin_coef,
                                height_margin_m=args_cli.height_margin_m,
                                height_coef=args_cli.height_margin_coef,
                                brake_angvel_coef=args_cli.brake_angvel_coef,
                            )
                            stab_l = stab_pen * is_learner_s.float()
                            rew += stab_l
                            ep_stab_pen_sum += float(stab_l.sum().item())
                        newly_fell = (~already_fell) & ((h_rel < 0.45) | (tilt > 1.25))
                        newly_fell_learner |= newly_fell & is_learner_s
                        court_fell[:, s] |= newly_fell
                        rew += args_cli.fall_penalty * (newly_fell & is_learner_s).float()

                    learner_just_hit = base.just_hit[all_courts, learner_side]
                    if failure_ring is not None:
                        contact_now = learner_just_hit & (incoming_age >= 0)
                        incoming_contact_age[contact_now] = incoming_age[contact_now]
                    if (
                        args_cli.miss_prox_coef != 0.0
                        or args_cli.serve_approach_coef != 0.0
                        or failure_ring is not None
                    ):
                        opp_just_hit = base.just_hit[all_courts, 1 - learner_side]
                        if bool(opp_just_hit.any().item()):
                            court_min_rk_dist = torch.where(
                                opp_just_hit, torch.full_like(court_min_rk_dist, 9.9), court_min_rk_dist
                            )
                        sh_loc_all = base._shuttle.data.root_pos_w - origins
                        sgn_all = torch.where(learner_side == 0, 1.0, -1.0)
                        in_own_half = (sh_loc_all[:, 0] * sgn_all) < 0.0
                        rk_pos_l = torch.empty((n_courts, 3), device=dev)
                        for s in (0, 1):
                            ms = learner_side == s
                            if bool(ms.any().item()):
                                rk_pos_l[ms] = (
                                    base._robots[s].data.body_link_pos_w[ms, extractor._sweet_ids[s]] - origins[ms]
                                )
                        rk_d = (rk_pos_l - sh_loc_all).norm(dim=-1)
                        court_min_rk_dist = torch.where(
                            in_own_half, torch.minimum(court_min_rk_dist, rk_d), court_min_rk_dist
                        )

                    if args_cli.serve_approach_coef != 0.0:
                        serve_pending = (
                            (base.initial_hitter == learner_side)
                            & (base.hit_count[all_courts, learner_side] == 0)
                            & (base.hit_count[all_courts, 1 - learner_side] == 0)
                            & (~court_fell[all_courts, learner_side])
                            & (~(base.rally_resolved | terminated | truncated))
                        )
                        # The official opening drop has no opponent-hit approach event.
                        # Supply only this missing dense signal; contact quality and all
                        # fault/fall penalties retain their existing meanings.
                        rew += (
                            float(args_cli.serve_approach_coef)
                            * float(base.step_dt)
                            * serve_pending.float()
                            * rk_d.clamp(0.0, 3.0)
                        )

                    if args_cli.serve_margin_coef != 0.0:
                        ball_z_after = base._shuttle.data.root_pos_w[:, 2] - origins[:, 2]
                        est_contact_z = torch.minimum(ball_z_before, ball_z_after)
                        valid_opening_serve = (
                            learner_just_hit
                            & (base.initial_hitter == learner_side)
                            & (base.hit_count[all_courts, learner_side] == 1)
                            & (base.hit_count[all_courts, 1 - learner_side] == 0)
                        )
                        rew += serve_height_margin_penalty(
                            valid_opening_serve,
                            est_contact_z,
                            safe_height=args_cli.serve_margin_height,
                            coef=args_cli.serve_margin_coef,
                        )

                    if use_shot_shaping and bool(learner_just_hit.any().item()):
                        hit_ids = learner_just_hit.nonzero(as_tuple=False).squeeze(-1)
                        sh_pos_c = (base._shuttle.data.root_pos_w[hit_ids] - origins[hit_ids]).clone()
                        sh_vel_c = base._shuttle.data.root_lin_vel_w[hit_ids].clone()
                        sgn = torch.where(learner_side[hit_ids] == 0, 1.0, -1.0).unsqueeze(-1)
                        sh_pos_c[:, :2] *= sgn
                        sh_vel_c[:, :2] *= sgn
                        shot_rew, shot_info = outgoing_shot_quality_reward(
                            sh_pos_c,
                            sh_vel_c,
                            clean_shot_bonus=args_cli.clean_shot_bonus,
                            net_margin_m=args_cli.shot_net_margin_m,
                            net_margin_coef=args_cli.shot_net_margin_coef,
                            side_margin_m=args_cli.shot_side_margin_m,
                            base_margin_m=args_cli.shot_base_margin_m,
                            out_margin_coef=args_cli.shot_out_margin_coef,
                            own_side_coef=args_cli.shot_own_side_coef,
                        )
                        under_cap = (
                            base.hit_count[hit_ids, learner_side[hit_ids]] <= int(args_cli.clean_shot_max_hits)
                            if args_cli.clean_shot_max_hits > 0
                            else torch.ones_like(shot_info["clean_legal"])
                        )
                        if args_cli.clean_shot_bonus > 0.0 and args_cli.clean_shot_max_hits > 0:
                            shot_rew = (
                                shot_rew
                                - float(args_cli.clean_shot_bonus) * (shot_info["clean_legal"] & (~under_cap)).float()
                            )
                        if args_cli.wide_fh_save_bonus > 0.0 or args_cli.wide_bh_save_bonus > 0.0:
                            shot_rew = shot_rew + wide_save_bonus(
                                sh_pos_c[:, 1],
                                shot_info["clean_legal"] & under_cap,
                                forehand_bonus=args_cli.wide_fh_save_bonus,
                                backhand_bonus=args_cli.wide_bh_save_bonus,
                            )
                        opening_serve_hits = (
                            (base.initial_hitter[hit_ids] == learner_side[hit_ids])
                            & (base.hit_count[hit_ids, learner_side[hit_ids]] == 1)
                            & (base.hit_count[hit_ids, 1 - learner_side[hit_ids]] == 0)
                        )
                        immediate_foul = base.serve_height_fault[hit_ids] | base.double_hit_fault[hit_ids]
                        place_eligible = (
                            under_cap
                            & (~opening_serve_hits)
                            & (~immediate_foul)
                            & (~court_fell[hit_ids, learner_side[hit_ids]])
                        )
                        place_rew, place_info = dynamic_placement_reward(
                            shot_info,
                            feats[hit_ids, 112:114],
                            feats[hit_ids, 117:119],
                            torch.minimum(ball_z_before[hit_ids], sh_pos_c[:, 2]),
                            learner_tilt[hit_ids],
                            place_eligible,
                            placement_bonus=args_cli.placement_bonus,
                        )
                        shot_rew = shot_rew + place_rew
                        place_valid = place_info["eligible"]
                        ep_place_rew_sum += float(place_rew.sum().item())
                        ep_place_eligible += int(place_valid.sum().item())
                        ep_place_score_sum += float(place_info["placement_score"][place_valid].sum().item())
                        ep_place_d_open_sum += float(place_info["d_open"][place_valid].sum().item())
                        ep_place_v_req_sum += float(place_info["v_req"][place_valid].sum().item())
                        ep_place_near += int(place_info["near_mask"].sum().item())
                        ep_place_far += int(place_info["far_mask"].sum().item())
                        ep_place_lateral += int(place_info["lateral_mask"].sum().item())
                        rew[hit_ids] += shot_rew
                        ep_shot_rew_sum += float(shot_rew.sum().item())
                        ep_shot_clean += int(shot_info["clean_legal"].sum().item())
                        ep_shot_n += int(len(hit_ids))

                    term_mask = base.rally_resolved | terminated
                    tout_mask = (~term_mask) & truncated
                    done_mask = term_mask | tout_mask
                    # Layer 2 + 3 aimbot: rewrite ONLY the post-contact shuttle launch velocity on
                    # genuine coach hits, BEFORE saveability_tracker.step observes the trajectory.
                    _ca_h, _ca_v = _apply_coach_aimbot(done_mask)
                    ep_coach_aim_hits += _ca_h
                    ep_coach_aim_valid += _ca_v
                    if coach_buff is not None and n_coach > 0:
                        l_jh_c = learner_just_hit[coach_courts] & (~done_mask[coach_courts])
                        if bool(l_jh_c.any().item()):
                            _refresh_coach_plans(l_jh_c)

                    if term_mask.any():
                        loser = base.rally_loser
                        valid = term_mask & (loser >= 0) & (loser <= 1)
                        won = valid & (loser != learner_side)
                        lost = valid & (loser == learner_side)
                        foul = base.serve_height_fault | base.double_hit_fault
                        learner_fell_now = court_fell[all_courts, learner_side]
                        rew += rally_win_loss_reward(
                            won,
                            lost,
                            learner_fell_now,
                            win_reward=args_cli.win_reward,
                            void_win_on_fall=args_cli.void_win_on_fall,
                        )
                        rew += args_cli.fault_penalty * (lost & foul).float()
                        rew += args_cli.out_penalty * (lost & base.out_fault).float()
                        rew += args_cli.net_penalty * (lost & base.net_fault).float()
                        own_side_landing = own_side_landing_loss(
                            base.shuttle_landed,
                            loser,
                            base.last_hitter,
                            foul | base.out_fault | base.net_fault,
                        )
                        if args_cli.own_side_landing_penalty:
                            rew += args_cli.own_side_landing_penalty * (lost & own_side_landing).float()
                        if args_cli.miss_prox_coef != 0.0:
                            missed_inc = (
                                lost
                                & (~learner_fell_now)
                                & (~foul)
                                & (~base.out_fault)
                                & (~base.net_fault)
                                & (~own_side_landing)
                                & base.shuttle_landed
                                & (court_min_rk_dist < 8.0)
                            )
                            sh_y_canon = (base._shuttle.data.root_pos_w[:, 1] - origins[:, 1]) * torch.where(
                                learner_side == 0, 1.0, -1.0
                            )
                            rew += miss_proximity_penalty(
                                missed_inc,
                                court_min_rk_dist,
                                sh_y_canon,
                                coef=args_cli.miss_prox_coef,
                                forehand_mult=args_cli.miss_prox_fh_mult,
                                backhand_mult=args_cli.miss_prox_bh_mult,
                            )

                    # Store transition (before updating learner_last_a/learner_h)
                    buf_feats[step] = feats
                    buf_priv[step] = priv
                    buf_resets[step] = court_reset
                    buf_actions[step] = latent
                    buf_old_mu[step] = mu
                    buf_logp[step] = logp
                    buf_values[step] = val
                    buf_dones[step] = done_mask
                    buf_ref_mu[step] = ref_mu

                    learner_h = h_next.detach()
                    learner_last_a = act.detach()
                    ref_h = ref_h_next.detach()

                    # Exact timeout bootstrapping before env reset (using updated learner_last_a = act)
                    if tout_mask.any():
                        z_rst = torch.zeros_like(court_reset)
                        raw0_t = extractor.build_raw_115(0, z_rst)
                        raw1_t = extractor.build_raw_115(1, z_rst)
                        _, _, feats_t, priv_t = _extract_learner_inputs(raw0_t, raw1_t, z_rst)
                        _, h_t_next, _ = student.step_features(feats_t, learner_h, z_rst)
                        v_t_next = critic(student.obs_norm(feats_t), student.gru_ln(h_t_next), priv_t)
                        rew = torch.where(tout_mask, rew + args_cli.gamma * v_t_next, rew)

                    buf_rewards[step] = rew
                    if (
                        failure_ring is not None
                        and failure_events_this_iter < args_cli.failure_events_per_iter
                        and bool((newly_fell_learner | done_mask).any().item())
                    ):
                        failure_events_this_iter += _capture_failure_cases(
                            it,
                            step,
                            newly_fell_learner,
                            done_mask,
                            tout_mask,
                            args_cli.failure_events_per_iter - failure_events_this_iter,
                        )

                    if failure_ring is not None:
                        incoming_pending.copy_(opp_just_hit & ~done_mask)

                    if saveability_tracker is not None and saveability_critic is not None:
                        side_pol_ids_buf.fill_(POL_OTHER)
                        side_pol_ids_buf[all_courts, learner_side] = POL_LEARNER
                        if n_v2 > 0:
                            side_pol_ids_buf[v2_courts, 1 - learner_side[v2_courts]] = POL_V2
                        # Coach courts keep POL_OTHER: v2_head must stay a pure-physics V2 baseline.
                        emission = saveability_tracker.step(
                            just_hit=base.just_hit,
                            court_fell=court_fell,
                            done_mask=done_mask,
                            tout_mask=tout_mask,
                            rally_loser=base.rally_loser,
                            foul_mask=base.serve_height_fault | base.double_hit_fault,
                            sh_pos_local=base._shuttle.data.root_pos_w - origins,
                            sh_vel=base._shuttle.data.root_lin_vel_w,
                            rb_pos_local=(
                                base._robots[0].data.root_pos_w - origins,
                                base._robots[1].data.root_pos_w - origins,
                            ),
                            rb_vel=(
                                base._robots[0].data.root_lin_vel_w,
                                base._robots[1].data.root_lin_vel_w,
                            ),
                            rb_quat=(
                                base._robots[0].data.root_quat_w,
                                base._robots[1].data.root_quat_w,
                            ),
                            rk_pos_local=(
                                base._robots[0].data.body_link_pos_w[:, extractor._sweet_ids[0]] - origins,
                                base._robots[1].data.body_link_pos_w[:, extractor._sweet_ids[1]] - origins,
                            ),
                            side_pol_ids=side_pol_ids_buf,
                        )
                        if emission is not None:
                            saveability_critic.add_online_samples(
                                emission.feats, emission.pol_ids, emission.clean_save, emission.contact
                            )
                            # Unbiased hierarchical conditional heatmap update: records BOTH clean upright
                            # saves (fail=False) and misses/shanks/falls (fail=True) keyed by (court, state, cell).
                            if coach_buff is not None:
                                m_l = emission.pol_ids == POL_LEARNER
                                if bool(m_l.any().item()):
                                    land_xy_l = torch.stack(
                                        (
                                            emission.feats[m_l, 3] * float(BS.COURT_HALF_LEN),
                                            emission.feats[m_l, 4] * float(BS.SINGLES_HALF_W),
                                        ),
                                        dim=-1,
                                    )
                                    learner_pos_l = torch.stack(
                                        (
                                            emission.feats[m_l, 12] * float(BS.COURT_HALF_LEN),
                                            emission.feats[m_l, 13] * float(BS.SINGLES_HALF_W),
                                        ),
                                        dim=-1,
                                    )
                                    c_slots: torch.Tensor | None = None
                                    if emission.court_ids is not None and n_coach > 0:
                                        em_cids = emission.court_ids[m_l]
                                        is_c = (em_cids >= c_v2_end) & (em_cids < c_coach_end)
                                        c_slots = torch.where(is_c, em_cids - c_v2_end, torch.full_like(em_cids, -1))
                                    coach_buff.record_conditional_outcomes(
                                        land_xy_l,
                                        learner_pos_l,
                                        emission.clean_save[m_l] < 0.5,
                                        court_slots=c_slots,
                                    )
                        if failure_ring is not None:
                            opp_live = opp_just_hit & (~done_mask)
                            if bool(opp_live.any().item()):
                                o_ids = opp_live.nonzero(as_tuple=False).squeeze(-1)
                                o_ls = learner_side[o_ids]
                                incoming_save_valid[o_ids] = saveability_tracker.active[o_ids, o_ls]
                                incoming_save_feats[o_ids] = saveability_tracker.feats[o_ids, o_ls]

                    # Fallback unbiased save tracking when saveability_tracker is disabled
                    if coach_buff is not None and saveability_tracker is None and n_coach > 0:
                        l_jh_coach = learner_just_hit[coach_courts] & coach_pending_active
                        if bool(l_jh_coach.any().item()):
                            s_loc = l_jh_coach.nonzero(as_tuple=False).squeeze(-1)
                            s_courts = coach_courts[s_loc]
                            s_fell = court_fell[s_courts, learner_side[s_courts]]
                            s_foul = base.serve_height_fault[s_courts] | base.double_hit_fault[s_courts]
                            coach_buff.record_learner_outcomes(coach_pending_xy[s_loc], s_fell | s_foul)
                            coach_pending_active[s_loc] = False

                    # Record outcomes and reset finished courts
                    court_reset = done_mask.clone()
                    if done_mask.any():
                        done_ids = done_mask.nonzero(as_tuple=False).squeeze(-1)
                        loser = base.rally_loser[done_ids]
                        valid = (loser >= 0) & (loser <= 1) & (~tout_mask[done_ids])
                        if valid.any():
                            v_ids = done_ids[valid]
                            v_ls = learner_side[v_ids]
                            v_won = loser[valid] != v_ls
                            ep_rallies += len(v_ids)
                            ep_falls += int(court_fell[v_ids, v_ls].sum().item())
                            ep_shf += int(base.serve_height_fault[v_ids].sum().item())
                            ep_dhf += int(base.double_hit_fault[v_ids].sum().item())
                            ep_out += int(base.out_fault[v_ids].sum().item())
                            _ef = base.serve_height_fault[v_ids] | base.double_hit_fault[v_ids]
                            _eo = (~_ef) & base.out_fault[v_ids]
                            _en = (~_ef) & (~_eo) & base.net_fault[v_ids]
                            _es = own_side_landing_loss(
                                base.shuttle_landed[v_ids],
                                loser[valid],
                                base.last_hitter[v_ids],
                                _ef | _eo | _en,
                            )
                            ep_own_u += int(((~v_won) & (_eo | _en | _es)).sum().item())
                            ep_hits += float(base.hit_count[v_ids].sum(dim=-1).float().sum().item())

                            for key, lo, hi in (
                                ("self", 0, c_self_end),
                                ("hist", c_self_end, c_hist_end),
                                ("v2", c_hist_end, c_v2_end),
                                ("coach", c_v2_end, c_coach_end),
                                ("v1", c_coach_end, n_courts),
                            ):
                                m_g = (v_ids >= lo) & (v_ids < hi)
                                if m_g.any():
                                    tally[key][0] += int(v_won[m_g].sum().item())
                                    tally[key][1] += int(m_g.sum().item())

                            # Per-snapshot win EMA for PFSP prioritization
                            m_h = (v_ids >= c_self_end) & (v_ids < c_hist_end)
                            if m_h.any():
                                h_loc = v_ids[m_h] - c_self_end
                                h_w = v_won[m_h]
                                for k_idx in range(len(hist_snapshots)):
                                    mk = hist_assign[h_loc] == k_idx
                                    if mk.any():
                                        wr = float(h_w[mk].float().mean().item())
                                        hist_win_ema[k_idx] = 0.90 * hist_win_ema[k_idx] + 0.10 * wr

                            # Fallback failure recording when saveability_tracker is disabled (when enabled,
                            # saveability_tracker emits unbiased saves + failures for every incoming shot).
                            if coach_buff is not None and saveability_tracker is None:
                                m_c = (v_ids >= c_v2_end) & (v_ids < c_coach_end)
                                if bool(m_c.any().item()):
                                    c_ids = v_ids[m_c]
                                    c_ls = v_ls[m_c]
                                    opp_last = base.last_hitter[c_ids] == (1 - c_ls)
                                    landed_in = base.shuttle_landed[c_ids] & (~base.out_fault[c_ids])
                                    targeted = opp_last & landed_in
                                    if bool(targeted.any().item()):
                                        t_ids = c_ids[targeted]
                                        t_ls = c_ls[targeted]
                                        land_local = base._shuttle.data.root_pos_w[t_ids] - origins[t_ids]
                                        land_xy = land_local[:, :2] * torch.where(t_ls == 0, 1.0, -1.0).unsqueeze(-1)
                                        coach_buff.record_learner_outcomes(land_xy, ~v_won[m_c][targeted])
                                    coach_pending_active[c_ids - c_v2_end] = False

                        base._reset_idx(done_ids)
                        court_fell[done_ids] = False
                        first_fall_phase[done_ids] = -1
                        court_min_rk_dist[done_ids] = 9.9
                        court_age[done_ids] = 0
                        incoming_age[done_ids] = -1
                        incoming_pending[done_ids] = False
                        incoming_contact_age[done_ids] = -1
                        incoming_save_valid[done_ids] = False
                        learner_side[done_ids] = torch.randint(0, 2, (len(done_ids),), device=dev, dtype=torch.long)

                        if n_hist > 0:
                            in_hist = (done_ids >= c_self_end) & (done_ids < c_hist_end)
                            if in_hist.any():
                                h_loc_all = done_ids[in_hist] - c_self_end
                                hist_assign[h_loc_all] = _sample_hist_slots(len(h_loc_all))

                        if n_coach > 0:
                            in_coach = (done_ids >= c_v2_end) & (done_ids < c_coach_end)
                            if in_coach.any():
                                c_loc_done = done_ids[in_coach] - c_v2_end
                                coach_pending_active[c_loc_done] = False
                                coach_plan_valid[c_loc_done] = False
                                if n_coach_v2 > 0:
                                    v2_done = c_loc_done[c_loc_done < n_coach_v2]
                                    if len(v2_done) > 0:
                                        coach_last_target_xy[v2_done, 0] = 3.5
                                        coach_last_target_xy[v2_done, 1] = 0.0

                        if n_v1 > 0:
                            in_v1 = done_ids >= c_coach_end
                            if in_v1.any():
                                v1_d_all = done_ids[in_v1]
                                new_v1_side = 1 - learner_side[v1_d_all]
                                for s in (0, 1):
                                    m = new_v1_side == s
                                    if m.any():
                                        reset_v1_side_pose(base, v1_d_all[m], s)

                        base.scene.write_data_to_sim()
                        base.sim.forward()
                        if failure_ring is not None:
                            failure_ring.mark_last_scene_write()

                # Bootstrap final value for GAE
                raw0_end = extractor.build_raw_115(0, court_reset)
                raw1_end = extractor.build_raw_115(1, court_reset)
                _, _, feats_end, priv_end = _extract_learner_inputs(raw0_end, raw1_end, court_reset)
                h_end_in = torch.where(court_reset.unsqueeze(-1), torch.zeros_like(learner_h), learner_h)
                _, h_end_next, _ = student.step_features(feats_end, h_end_in, court_reset)
                next_val = critic(student.obs_norm(feats_end), student.gru_ln(h_end_next), priv_end)

                # Compute GAE
                advantages = torch.zeros_like(buf_rewards)
                gae = torch.zeros(n_courts, device=dev)
                for t in reversed(range(h_steps)):
                    non_term = (~buf_dones[t]).float()
                    v_next = next_val if t == h_steps - 1 else buf_values[t + 1]
                    delta = buf_rewards[t] + args_cli.gamma * v_next * non_term - buf_values[t]
                    gae = delta + args_cli.gamma * args_cli.lam * non_term * gae
                    advantages[t] = gae
                returns = advantages + buf_values
                adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # Reshape (H, C, ...) -> (c_len, n_chunks_per_court * C, ...)
            n_seqs = n_chunks_per_court * n_courts

            def _chunkify(x: torch.Tensor) -> torch.Tensor:
                rest = x.shape[2:]
                return (
                    x.view(n_chunks_per_court, c_len, n_courts, *rest)
                    .permute(1, 0, 2, *range(3, 3 + len(rest)))
                    .reshape(c_len, n_seqs, *rest)
                )

            c_feats = _chunkify(buf_feats)
            c_priv = _chunkify(buf_priv)
            c_resets = _chunkify(buf_resets)
            c_actions = _chunkify(buf_actions)
            c_old_mu = _chunkify(buf_old_mu)
            c_old_logp = _chunkify(buf_logp)
            c_adv = _chunkify(adv_norm)
            c_ret = _chunkify(returns)
            c_old_val = _chunkify(buf_values)
            c_ref_mu = _chunkify(buf_ref_mu)
            c_h0 = buf_h_inits.reshape(n_seqs, hidden_dim)

            student.train()
            critic.train()
            pi_loss_sum = 0.0
            vf_loss_sum = 0.0
            aux_loss_sum = 0.0
            aux_hit_acc_sum = 0.0
            kl_anc_sum = 0.0
            leg_kl_ref_sum = 0.0
            up_kl_ref_sum = 0.0
            approx_kl_sum = 0.0
            clip_frac_sum = 0.0
            ent_sum = 0.0
            n_upd = 0
            n_actor_upd = 0
            n_kl_samples = 0
            early_stop = False
            need_aux = args_cli.aux_ballistic_coef > 0.0

            mb = min(args_cli.minibatch_seqs, n_seqs)
            for _ep in range(args_cli.epochs):
                if early_stop:
                    break
                ep_kl_sum = 0.0
                ep_kl_cnt = 0
                perm = torch.randperm(n_seqs, device=dev)
                for start in range(0, n_seqs, mb):
                    idx = perm[start : start + mb]
                    f_mb = c_feats[:, idx]
                    p_mb = c_priv[:, idx]
                    r_mb = c_resets[:, idx]
                    a_mb = c_actions[:, idx]
                    old_mu_mb = c_old_mu[:, idx]
                    old_lp_mb = c_old_logp[:, idx]
                    adv_mb = c_adv[:, idx]
                    ret_mb = c_ret[:, idx]
                    old_v_mb = c_old_val[:, idx]
                    ref_mb = c_ref_mu[:, idx]
                    h0_mb = c_h0[idx]

                    mu_mb, h_norms_mb, _, aux_mb = student.forward_sequence(f_mb, h0_mb, r_mb, return_aux=need_aux)
                    x_norm_mb = student.obs_norm(f_mb).detach()
                    v_pred = critic(x_norm_mb, h_norms_mb.detach(), p_mb)

                    v_clip = old_v_mb + (v_pred - old_v_mb).clamp(-0.2, 0.2)
                    vf_loss = 0.5 * torch.maximum((v_pred - ret_mb).square(), (v_clip - ret_mb).square()).mean()

                    critic_opt.zero_grad(set_to_none=True)
                    vf_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    critic_opt.step()

                    if not in_warmup:
                        std_mb = _get_std()
                        std_act = std_mb[active_idx_t]
                        mu_act = mu_mb[..., active_idx_t]
                        old_mu_act = old_mu_mb[..., active_idx_t]
                        a_act = a_mb[..., active_idx_t]

                        new_lp = _gaussian_log_prob(a_act, mu_act, std_act)
                        log_ratio = (new_lp - old_lp_mb).clamp(-10.0, 10.0)
                        ratio = torch.exp(log_ratio)

                        # Exact analytical Gaussian KL over 21 active body joints (zero MC variance)
                        with torch.no_grad():
                            kl_exact = (
                                (
                                    torch.log(std_act / old_std_active.clamp_min(1e-6))
                                    + (old_std_active.square() + (old_mu_act - mu_act).square())
                                    / (2.0 * std_act.square().clamp_min(1e-8))
                                    - 0.5
                                )
                                .sum(dim=-1)
                                .mean()
                            )
                            kl_val = float(kl_exact.item())
                            clip_frac = float(((ratio - 1.0).abs() > args_cli.clip_param).float().mean().item())

                        # Emergency per-minibatch LR pullback on large KL spike; hard stop only on severe 5x blowup
                        if n_actor_upd > 0 and kl_val > args_cli.target_kl * 2.5:
                            lr_act_now = max(args_cli.lr_actor_min, lr_act_now / 1.5)
                            for pg in actor_opt.param_groups:
                                pg["lr"] = lr_act_now
                        if kl_val > args_cli.target_kl * 5.0:
                            early_stop = True
                            break

                        surr1 = adv_mb * ratio
                        surr2 = adv_mb * ratio.clamp(1.0 - args_cli.clip_param, 1.0 + args_cli.clip_param)
                        pi_loss = -torch.minimum(surr1, surr2).mean()
                        ent = (0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(std_act)).sum()

                        # Dimensionally consistent KL-to-ref anchor (leg steadier, upper freed, head locked by MSE)
                        diff_sq = (mu_mb - ref_mb).square()
                        leg_kl_ref = (
                            (0.5 * diff_sq[..., leg_idx_t] / std_mb[leg_idx_t].detach().square().clamp_min(1e-6))
                            .sum(dim=-1)
                            .mean()
                        )
                        up_kl_ref = (
                            (0.5 * diff_sq[..., upper_idx_t] / std_mb[upper_idx_t].detach().square().clamp_min(1e-6))
                            .sum(dim=-1)
                            .mean()
                        )
                        head_mse_ref = diff_sq[..., head_idx_t].sum(dim=-1).mean()
                        kl_anc_weighted = (
                            kl_leg * leg_kl_ref + kl_upper * up_kl_ref + args_cli.head_anchor_coef * head_mse_ref
                        )
                        kl_anc = diff_sq[..., active_idx_t].mean()

                        total_pi = pi_loss + kl_anc_weighted - args_cli.entropy_coef * ent
                        if need_aux and aux_mb is not None:
                            loss_aux, aux_hit_acc = compute_ballistic_aux_loss(aux_mb, p_mb)
                            total_pi = total_pi + args_cli.aux_ballistic_coef * loss_aux
                            aux_loss_sum += float(loss_aux.item())
                            aux_hit_acc_sum += float(aux_hit_acc.item())

                        actor_opt.zero_grad(set_to_none=True)
                        if aux_opt is not None:
                            aux_opt.zero_grad(set_to_none=True)
                        total_pi.backward()
                        torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
                        actor_opt.step()
                        if aux_opt is not None:
                            torch.nn.utils.clip_grad_norm_(student.aux_head.parameters(), 1.0)
                            aux_opt.step()

                        pi_loss_sum += float(pi_loss.item())
                        kl_anc_sum += float(kl_anc.item())
                        leg_kl_ref_sum += float(leg_kl_ref.item())
                        up_kl_ref_sum += float(up_kl_ref.item())
                        clip_frac_sum += clip_frac
                        ent_sum += float(ent.item())
                        if n_actor_upd > 0:
                            approx_kl_sum += kl_val
                            ep_kl_sum += kl_val
                            ep_kl_cnt += 1
                            n_kl_samples += 1
                        n_actor_upd += 1
                    vf_loss_sum += float(vf_loss.item())
                    n_upd += 1

                # Per-epoch RSL-RL Adaptive KL learning rate controller
                if (not in_warmup) and (not early_stop) and ep_kl_cnt > 0:
                    ep_kl_mean = ep_kl_sum / ep_kl_cnt
                    if ep_kl_mean > args_cli.target_kl * 1.5:
                        lr_act_now = max(args_cli.lr_actor_min, lr_act_now / 1.4)
                    elif ep_kl_mean < args_cli.target_kl * 0.5:
                        lr_act_now = min(args_cli.lr_actor_max, lr_act_now * 1.25)
                    for pg in actor_opt.param_groups:
                        pg["lr"] = lr_act_now

            # Sync latest self-play opponent every iteration
            self_opp_actor = _clone_frozen_actor(student, dev)

            # Update EMAs (initialize from actual steady-state iter 0 instead of artificial 0.5/0.0)
            alpha_ema = 1.0 if not ema_initialized else 0.15
            if tally["self"][1] > 0:
                ema_win_self = (1.0 - alpha_ema) * ema_win_self + alpha_ema * (tally["self"][0] / tally["self"][1])
            if tally["hist"][1] > 0:
                ema_win_hist = (1.0 - alpha_ema) * ema_win_hist + alpha_ema * (tally["hist"][0] / tally["hist"][1])
            if tally["v2"][1] > 0:
                ema_win_v2 = (1.0 - alpha_ema) * ema_win_v2 + alpha_ema * (tally["v2"][0] / tally["v2"][1])
            if tally["v1"][1] > 0:
                ema_win_v1 = (1.0 - alpha_ema) * ema_win_v1 + alpha_ema * (tally["v1"][0] / tally["v1"][1])
            if ep_rallies > 0:
                ema_fall = (1.0 - alpha_ema) * ema_fall + alpha_ema * (ep_falls / ep_rallies)
                ema_shf = (1.0 - alpha_ema) * ema_shf + alpha_ema * (ep_shf / ep_rallies)
                ema_dhf = (1.0 - alpha_ema) * ema_dhf + alpha_ema * (ep_dhf / ep_rallies)
                ema_out = (1.0 - alpha_ema) * ema_out + alpha_ema * (ep_out / ep_rallies)
                ema_own_u = (1.0 - alpha_ema) * ema_own_u + alpha_ema * (ep_own_u / ep_rallies)
                ema_hits = (1.0 - alpha_ema) * ema_hits + alpha_ema * (ep_hits / ep_rallies)
                ema_initialized = True

            if (
                args_cli.ref_refresh_interval > 0
                and (not in_warmup)
                and ((it + 1) % args_cli.ref_refresh_interval == 0)
                and (ema_fall < 0.025)
                and (ema_shf < 0.008)
            ):
                ref_actor = _clone_frozen_actor(student, dev)
                print(
                    f"[RL-V3] Refreshed KL reference anchor at iter {it} "
                    f"(fall={100 * ema_fall:.2f}%, winV2={100 * ema_win_v2:.1f}%, winV1={100 * ema_win_v1:.1f}%)",
                    flush=True,
                )

            # Archive PFSP historical snapshot ONLY when healthy (prevents polluting pool with broken weights)
            healthy_for_pool = (ema_fall < 0.04) and (ema_shf < 0.015) and (ema_win_v2 >= 0.36 or n_v2 == 0)
            if (
                (not in_warmup)
                and (n_hist > 0)
                and not args_cli.fixed_init_benchmark
                and not args_cli.rated_coach_checkpoint
                and args_cli.max_snapshots > 1
                and healthy_for_pool
                and (
                    (it - last_archive_it >= args_cli.archive_interval)
                    or (it - last_archive_it >= 6 and ema_win_hist >= 0.60)
                )
            ):
                snap = _clone_frozen_actor(student, dev)
                if len(hist_snapshots) >= args_cli.max_snapshots:
                    # Keep index 0 (Phase-1 anchor) and replace oldest/easiest non-zero slot
                    drop_idx = 1 + max(range(len(hist_win_ema) - 1), key=lambda i: hist_win_ema[i + 1])
                    hist_snapshots[drop_idx] = snap
                    hist_win_ema[drop_idx] = 0.5
                else:
                    hist_snapshots.append(snap)
                    hist_win_ema.append(0.5)
                last_archive_it = it
                print(
                    f"[RL-V3] Archived PFSP snapshot at iter {it} (pool={len(hist_snapshots)}, "
                    f"win_hist={100 * ema_win_hist:.1f}%, win_v2={100 * ema_win_v2:.1f}%, win_v1={100 * ema_win_v1:.1f}%)",
                    flush=True,
                )

            # Explained variance of critic
            with torch.no_grad():
                ret_var = returns.var().clamp_min(1e-6)
                ev = float((1.0 - (returns - buf_values).var() / ret_var).item())

            dt_it = time.time() - t_it0
            std_cur = _get_std()
            metrics = {
                "RL/win_vs_v1": ema_win_v1,
                "RL/win_vs_v2": ema_win_v2,
                "RL/win_vs_hist": ema_win_hist,
                "RL/win_vs_self": ema_win_self,
                "RL/fall_rate": ema_fall,
                "RL/serve_height_fault_rate": ema_shf,
                "RL/double_hit_rate": ema_dhf,
                "RL/out_fault_rate": ema_out,
                "RL/own_unforced_rate": ema_own_u,
                "RL/mean_rally_hits": ema_hits,
                "RL/stab_pen": ep_stab_pen_sum / float(max(1, h_steps * n_courts)),
                "RL/shot_clean_rate": float(ep_shot_clean) / float(max(1, ep_shot_n)),
                "RL/shot_rew_mean": ep_shot_rew_sum / float(max(1, ep_shot_n)),
                "Placement/reward_mean": ep_place_rew_sum / float(max(1, ep_place_eligible)),
                "Placement/score_mean": ep_place_score_sum / float(max(1, ep_place_eligible)),
                "Placement/d_open_mean": ep_place_d_open_sum / float(max(1, ep_place_eligible)),
                "Placement/v_req_mean": ep_place_v_req_sum / float(max(1, ep_place_eligible)),
                "Placement/eligible_hits": float(ep_place_eligible),
                "Placement/near_rate": ep_place_near / float(max(1, ep_place_eligible)),
                "Placement/far_rate": ep_place_far / float(max(1, ep_place_eligible)),
                "Placement/lateral_rate": ep_place_lateral / float(max(1, ep_place_eligible)),
                "RL/mean_std": float(std_cur[active_idx_t].mean().item()),
                "RL/std_leg": float(std_cur[leg_idx_t].mean().item()),
                "RL/std_upper": float(std_cur[upper_idx_t].mean().item()),
                "RL/pi_loss": pi_loss_sum / max(1, n_actor_upd),
                "RL/vf_loss": vf_loss_sum / max(1, n_upd),
                "RL/aux_loss": aux_loss_sum / max(1, n_actor_upd),
                "RL/aux_hit_acc": aux_hit_acc_sum / max(1, n_actor_upd),
                "RL/explained_var": ev,
                "RL/kl_anchor": kl_anc_sum / max(1, n_actor_upd),
                "RL/leg_kl_ref": leg_kl_ref_sum / max(1, n_actor_upd),
                "RL/up_kl_ref": up_kl_ref_sum / max(1, n_actor_upd),
                "RL/kl_leg": kl_leg,
                "RL/kl_upper": kl_upper,
                "RL/approx_kl": approx_kl_sum / max(1, n_kl_samples),
                "RL/clip_frac": clip_frac_sum / max(1, n_actor_upd),
                "RL/n_actor_updates": float(n_actor_upd),
                "RL/lr_actor": lr_act_now,
                "RL/pool_size": float(len(hist_snapshots)),
                "Perf/iter_sec": dt_it,
            }
            if saveability_critic is not None:
                save_metrics = saveability_critic.train_online(steps=args_cli.saveability_train_steps)
                metrics.update(save_metrics)
            if coach_buff is not None:
                win_rate_coach = tally["coach"][0] / max(1, tally["coach"][1])
                metrics.update(coach_buff.update_difficulty(win_rate_coach, tally["coach"][1]))
                metrics["RL/win_vs_coach"] = float(win_rate_coach)
                metrics["Coach/aim_valid_rate"] = float(ep_coach_aim_valid / max(1, ep_coach_aim_hits))
                metrics["Coach/aim_hits"] = float(ep_coach_aim_hits)

            # Periodic zero-noise deterministic evaluation schedule (checked before GRPO so colliding iters desync fully)
            run_det_now = (
                args_cli.det_eval_interval > 0
                and (not in_warmup)
                and (((it + 1) % args_cli.det_eval_interval == 0) or (it == args_cli.max_iterations - 1))
            )
            run_grpo_now = (
                args_cli.grpo_cf_interval > 0
                and (not in_warmup)
                and failure_pool is not None
                and ((it + 1) % args_cli.grpo_cf_interval == 0)
            )
            if run_grpo_now:
                grpo_cfg = GrpoCounterfactualConfig(
                    branches=args_cli.grpo_cf_branches,
                    post_contact_steps=args_cli.grpo_cf_post_contact_steps,
                    ar1_rho=args_cli.grpo_cf_ar1_rho,
                    leg_scale=args_cli.grpo_cf_leg_scale,
                    upper_scale=args_cli.grpo_cf_upper_scale,
                    max_unrecoverable_strikes=args_cli.grpo_cf_max_unrecoverable_strikes,
                    frontier_frac=args_cli.grpo_cf_frontier_frac,
                    max_miss_frac=args_cli.grpo_cf_max_miss_frac,
                    dead_thresh=args_cli.grpo_cf_dead_thresh,
                    progress_weight=args_cli.grpo_cf_progress_weight,
                    epochs=args_cli.grpo_cf_epochs,
                    minibatch_seqs=args_cli.grpo_cf_minibatch_seqs,
                    lr=args_cli.grpo_cf_lr,
                    clip_param=args_cli.clip_param,
                    kl_leg=args_cli.grpo_cf_kl_leg,
                    kl_upper=args_cli.grpo_cf_kl_upper,
                    head_anchor_coef=args_cli.head_anchor_coef,
                    target_kl=args_cli.grpo_cf_target_kl,
                    fault_penalty=args_cli.fault_penalty,
                    out_penalty=args_cli.out_penalty,
                    net_penalty=args_cli.net_penalty,
                    own_side_landing_penalty=args_cli.own_side_landing_penalty,
                    fall_penalty=args_cli.fall_penalty,
                    clean_shot_bonus=args_cli.clean_shot_bonus,
                    placement_bonus=args_cli.placement_bonus,
                    shot_net_margin_m=args_cli.shot_net_margin_m,
                    shot_net_margin_coef=args_cli.shot_net_margin_coef,
                    shot_side_margin_m=args_cli.shot_side_margin_m,
                    shot_base_margin_m=args_cli.shot_base_margin_m,
                    shot_out_margin_coef=args_cli.shot_out_margin_coef,
                    shot_own_side_coef=args_cli.shot_own_side_coef,
                    wide_fh_save_bonus=args_cli.wide_fh_save_bonus,
                    wide_bh_save_bonus=args_cli.wide_bh_save_bonus,
                    tilt_margin_rad=args_cli.tilt_margin_rad,
                    tilt_margin_coef=args_cli.tilt_margin_coef,
                    height_margin_m=args_cli.height_margin_m,
                    height_margin_coef=args_cli.height_margin_coef,
                    brake_angvel_coef=args_cli.brake_angvel_coef,
                    serve_margin_height=args_cli.serve_margin_height,
                    serve_margin_coef=args_cli.serve_margin_coef,
                    smooth_coef=args_cli.smooth_coef,
                )
                grpo_m = run_vectorized_grpo_step(
                    raw_env=raw_env,
                    base=base,
                    extractor=extractor,
                    student=student,
                    ref_actor=ref_actor,
                    base_std=_get_std().detach(),
                    leg_idx=leg_idx_t,
                    upper_idx=upper_idx_t,
                    head_idx=head_idx_t,
                    active_idx=active_idx_t,
                    failure_pool=failure_pool,
                    saveability_critic=saveability_critic,
                    cfg=grpo_cfg,
                    iteration=it,
                    seed=int(args_cli.seed) * 100003 + int(it),
                )
                metrics.update(grpo_m)
                if grpo_m.get("GRPO/skipped", 0.0) < 0.5:
                    self_opp_actor = _clone_frozen_actor(student, dev)
                    # Restore all courts back to clean steady-state PFSP play after GRPO rewind
                    base._reset_idx(all_courts)
                    court_fell.zero_()
                    first_fall_phase.fill_(-1)
                    court_min_rk_dist.fill_(9.9)
                    court_age.zero_()
                    incoming_age.fill_(-1)
                    incoming_pending.zero_()
                    incoming_contact_age.fill_(-1)
                    incoming_save_valid.zero_()
                    if failure_ring is not None:
                        failure_ring.clear()
                    if saveability_tracker is not None:
                        saveability_tracker.reset_all()
                    learner_side.copy_(torch.randint(0, 2, (n_courts,), device=dev, dtype=torch.long))
                    if n_hist > 0:
                        hist_assign.copy_(_sample_hist_slots(n_hist))
                    if n_v1 > 0:
                        v1_opp_side = 1 - learner_side[v1_courts]
                        for s in (0, 1):
                            m_s = v1_opp_side == s
                            if m_s.any():
                                reset_v1_side_pose(base, v1_courts[m_s], s)
                    base.scene.write_data_to_sim()
                    base.sim.forward()
                    learner_h.zero_()
                    learner_last_a.zero_()
                    ref_h.zero_()
                    v3_opp_h.zero_()
                    v3_opp_last_a.zero_()
                    coach_champ_h.zero_()
                    coach_champ_last_a.zero_()
                    coach_plan_valid.zero_()
                    coach_pending_active.zero_()
                    if n_coach_v2 > 0:
                        coach_last_target_xy[:, 0] = 3.5
                        coach_last_target_xy[:, 1] = 0.0
                    v1_last_a.zero_()
                    court_reset.fill_(True)
                    desync_steps = (
                        max(args_cli.grpo_cf_desync_steps, args_cli.pre_rollout_steps)
                        if run_det_now
                        else args_cli.grpo_cf_desync_steps
                    )
                    if desync_steps > 0:
                        _run_det_eval(desync_steps, record=False)
                    print(
                        f"[RL-V3 GRPO-CF] iter {it:03d}/{args_cli.max_iterations} | "
                        f"cases={int(grpo_m['GRPO/cases'])} "
                        f"act={int(grpo_m['GRPO/active_recovery_cases'])}r/{int(grpo_m['GRPO/active_progress_cases'])}p "
                        f"skip={int(grpo_m['GRPO/skipped_zero_recovery'])}z/{int(grpo_m['GRPO/skipped_low_contrast'])}lc | "
                        f"detRec={100 * grpo_m['GRPO/det_recovery_rate']:.1f}% "
                        f"stochRec={100 * grpo_m['GRPO/stoch_recovery_rate']:.1f}% "
                        f"anyRec={100 * grpo_m['GRPO/any_stoch_recovery_rate']:.1f}% "
                        f"fall={100 * grpo_m['GRPO/fall_rate']:.1f}% | "
                        f"frontBT={int(grpo_m['GRPO/frontier_breakthroughs'])}/{int(grpo_m['GRPO/frontier_cases'])} "
                        f"bt={int(grpo_m['GRPO/breakthroughs'])} | "
                        f"upd={int(grpo_m['GRPO/updates'])} kl={grpo_m['GRPO/approx_kl']:.4f} "
                        f"clip={100 * grpo_m['GRPO/clip_frac']:.1f}% | {grpo_m['GRPO/elapsed_sec']:.1f}s",
                        flush=True,
                    )

            if failure_pool is not None:
                metrics["FailurePool/captured_iter"] = float(failure_events_this_iter)
                for key, value in failure_pool.stats().items():
                    metrics[f"FailurePool/{key}"] = float(value)
                for key, value in failure_capture_counts.items():
                    metrics[f"FailurePool/captured/{key}"] = float(value)
                for key, value in failure_window_rejections.items():
                    metrics[f"FailurePool/rejected_window/{key}"] = float(value)
                failure_pool.save(args_cli.failure_pool_path)

            run_teacher_now = (
                teacher_pool is not None
                and teacher_opt is not None
                and (not in_warmup)
                and ((it - start_iter + 1) % args_cli.teacher_update_interval == 0)
            )
            if curriculum is not None:
                metrics.update(curriculum.metrics())
            if run_teacher_now:
                teacher_m = run_teacher_supervision_step(
                    pool=teacher_pool,
                    student=student,
                    ref_actor=ref_actor,
                    optimizer=teacher_opt,
                    device=dev,
                    batch_size=args_cli.teacher_batch_size,
                    seed=int(args_cli.seed) * 100003 + int(it),
                    retention_weight=args_cli.teacher_retention_weight,
                    anchor_coef=args_cli.teacher_anchor_coef,
                    grad_clip=args_cli.teacher_grad_clip,
                )
                metrics.update({f"Teacher/{key}": float(value) for key, value in teacher_m.items()})
                print(
                    f"[RL-V3 TEACHER] iter {it:03d} updates={int(teacher_m['updates'])} "
                    f"repair={int(teacher_m.get('repair_records', 0))} "
                    f"retention={int(teacher_m.get('retention_records', 0))} "
                    f"bc={teacher_m.get('repair_bc', 0.0):.4f}/{teacher_m.get('retention_bc', 0.0):.4f} "
                    f"retention_anchor_mse={teacher_m.get('retention_anchor_mse', 0.0):.6f}",
                    flush=True,
                )

            # Periodic zero-noise deterministic evaluation on all steady-state courts
            if run_det_now:
                det_m = _run_det_eval(args_cli.det_eval_steps, record=True)
                if curriculum is not None:
                    attempts, successes = det_m["serve_attempts"], det_m["clean_serves"]
                    metrics.update(
                        {
                            "Curriculum/evaluated_stage": curriculum.stage,
                            "Curriculum/attempts": attempts,
                            "Curriculum/clean": successes,
                        }
                    )
                    curriculum.observe(attempts, successes)
                    bounds = curriculum_serve_bounds(curriculum.stage)
                    spawn_cfg.serve_spawn_x, spawn_cfg.serve_spawn_y, spawn_cfg.serve_spawn_yaw = bounds
                    metrics.update(curriculum.metrics())
                det_own_u = det_m["own_out"] + det_m["own_net"] + det_m["own_onside"]
                det_score = _compute_eval_score(
                    det_m["win_v1"], det_m["win_v2"], det_m["shf"], det_m["dhf"], det_m["fall"], det_own_u, det_m["win_hist"]
                )
                metrics.update(
                    {
                        "DetEval/win_vs_v1": det_m["win_v1"],
                        "DetEval/win_vs_v2": det_m["win_v2"],
                        "DetEval/hist_rallies": det_m["hist_rallies"],
                        "DetEval/win_vs_hist": det_m["win_hist"],
                        "DetEval/win_vs_self": det_m["win_self"],
                        "DetEval/fall_rate": det_m["fall"],
                        "DetEval/serve_height_fault_rate": det_m["shf"],
                        "DetEval/double_hit_rate": det_m["dhf"],
                        "DetEval/out_fault_rate": det_m["out"],
                        "DetEval/own_out_rate": det_m["own_out"],
                        "DetEval/own_out_right_rate": det_m["own_out_r"],
                        "DetEval/own_net_rate": det_m["own_net"],
                        "DetEval/own_onside_rate": det_m["own_onside"],
                        "DetEval/own_err_rate": det_m["own_err"],
                        "DetEval/fh_save_rate": det_m["fh_save_rate"],
                        "DetEval/bh_save_rate": det_m["bh_save_rate"],
                        "DetEval/fh_miss_rate": det_m["fh_miss_rate"],
                        "DetEval/bh_miss_rate": det_m["bh_miss_rate"],
                        "DetEval/mean_rally_hits": det_m["hits"],
                        "DetEval/length_rallies": det_m["length_rallies"],
                        "DetEval/timeout_rallies": det_m["timeout_rallies"],
                        "DetEval/max_rally_hits": det_m["max_rally_hits"],
                        "DetEval/rallies_ge50": det_m["rallies_ge50"],
                        "DetEval/rally_ge50_rate": det_m["rally_ge50_rate"],
                        "DetEval/rallies_ge50_stable": det_m["rallies_ge50_stable"],
                        "DetEval/rally_ge50_stable_rate": det_m["rally_ge50_stable_rate"],
                        "DetEval/self_max_rally_hits": det_m["self_max_rally_hits"],
                        "DetEval/self_rallies_ge50": det_m["self_rallies_ge50"],
                        "DetEval/self_rally_ge50_rate": det_m["self_rally_ge50_rate"],
                        "DetEval/self_rallies_ge50_stable": det_m["self_rallies_ge50_stable"],
                        "DetEval/self_rally_ge50_stable_rate": det_m["self_rally_ge50_stable_rate"],
                        "DetEval/score": det_score,
                    }
                )
                if args_cli.placement_bonus != 0.0:
                    for key, value in det_m.items():
                        if key.startswith("placement_") and key != "placement_opponents":
                            metrics[f"DetEval/{key}"] = float(value)
                        elif key.startswith("opponent_"):
                            metrics[f"DetEval/{key}"] = float(value)
                    for name, group_metrics in det_m["placement_opponents"].items():
                        for key, value in group_metrics.items():
                            metrics[f"DetEval/{name}/{key}"] = float(value)
                improved_tag = ""
                if det_score > best_det_score and (not args_cli.fixed_init_benchmark or det_m["hist_rallies"] > 0):
                    best_det_score = det_score
                    _save_rl_ckpt(
                        log_dir / "model_best.pt",
                        student,
                        critic,
                        actor_opt,
                        critic_opt,
                        it,
                        metrics,
                        saveability_critic=saveability_critic,
                        coach_buff=coach_buff,
                        teacher_opt=teacher_opt,
                        teacher_source_sha256=teacher_source_sha256,
                        teacher_pool_path=teacher_pool_path,
                        ref_actor=ref_actor,
                    )
                    if (
                        coach_champ_actor is not None
                        and not args_cli.fixed_init_benchmark
                        and not args_cli.rated_coach_checkpoint
                        and det_score > coach_champ_best_score
                    ):
                        coach_champ_best_score = det_score
                        coach_champ_actor.load_state_dict(student.state_dict(), strict=True)
                    improved_tag = " [NEW BEST]"
                coach_tag_d = (
                    f" winC={100 * det_m['win_coach']:.1f}% lvl={coach_buff.coach_level:.2f}"
                    if (n_coach > 0 and coach_buff is not None)
                    else (f" winC={100 * det_m['win_coach']:.1f}%" if n_coach > 0 else "")
                )
                place_tag_d = (
                    f" place={det_m['placement_score']:.3f} d={det_m['placement_d_open']:.2f}m "
                    f"shotV={det_m['placement_outgoing_speed']:.2f}m/s "
                    f"oppMove={det_m['opponent_travel_m']:.2f}m noRet={100 * det_m['opponent_forced_no_return_rate']:.1f}%"
                    if args_cli.placement_bonus != 0.0
                    else ""
                )
                print(
                    f"[RL-V3 DET-EVAL] iter {it:03d}/{args_cli.max_iterations} | rallies={int(det_m['rallies'])} "
                    f"winV1={100 * det_m['win_v1']:.1f}% winV2={100 * det_m['win_v2']:.1f}% "
                    f"winH={100 * det_m['win_hist']:.1f}% winS={100 * det_m['win_self']:.1f}%{coach_tag_d} | "
                    f"fall={100 * det_m['fall']:.2f}% ownErr={100 * det_m['own_err']:.1f}%"
                    f"(net={100 * det_m['own_net']:.1f},out={100 * det_m['own_out']:.1f}/R={100 * det_m['own_out_r']:.1f},own={100 * det_m['own_onside']:.1f}) "
                    f"fhSave={100 * det_m['fh_save_rate']:.1f}%(bh={100 * det_m['bh_save_rate']:.1f}%) "
                    f"fhMiss={100 * det_m['fh_miss_rate']:.1f}%(bh={100 * det_m['bh_miss_rate']:.1f}%) "
                    f"shf={100 * det_m['shf']:.2f}% dhf={100 * det_m['dhf']:.2f}% "
                    f"hits={det_m['hits']:.2f} max={int(det_m['max_rally_hits'])} ge50={int(det_m['rallies_ge50'])} "
                    f"selfMax={int(det_m['self_max_rally_hits'])} self50={int(det_m['self_rallies_ge50'])}"
                    f"{place_tag_d} | score={det_score:.4f}{improved_tag}",
                    flush=True,
                )

            if args_cli.metrics_jsonl:
                metrics_path = Path(args_cli.metrics_jsonl).expanduser().resolve()
                metrics_path.parent.mkdir(parents=True, exist_ok=True)
                with metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"iteration": int(it), **metrics}, sort_keys=True) + "\n")

            if sw_run is not None:
                try:
                    sw_run.log(metrics, step=it)
                except Exception:
                    pass

            if it % 5 == 0 or it == args_cli.max_iterations - 1:
                el_m = (time.time() - t_wall0) / 60.0
                tag = "WARMUP" if in_warmup else "PPO   "
                aux_tag = (
                    f" aux={metrics['RL/aux_loss']:.3f}({100 * metrics['RL/aux_hit_acc']:.1f}%)" if need_aux else ""
                )
                shot_tag = f" clean={100 * metrics['RL/shot_clean_rate']:.1f}%" if use_shot_shaping else ""
                place_tag = (
                    f" place={metrics['Placement/score_mean']:.3f}"
                    f"(d={metrics['Placement/d_open_mean']:.2f}m,v={metrics['Placement/v_req_mean']:.2f}m/s)"
                    if args_cli.placement_bonus != 0.0
                    else ""
                )
                sc_tag = ""
                if saveability_critic is not None and "SaveCrit/auc_pi" in metrics:
                    v2_auc_s = f"/{metrics['SaveCrit/auc_v2']:.2f}" if "SaveCrit/auc_v2" in metrics else ""
                    sc_tag = (
                        f" scAUC={metrics['SaveCrit/auc_pi']:.2f}{v2_auc_s}"
                        f"({int(metrics.get('SaveCrit/pi_buf', 0))}/{int(metrics.get('SaveCrit/v2_buf', 0))})"
                    )
                coach_tag_p = (
                    f" winC={100 * (tally['coach'][0] / max(1, tally['coach'][1])):.1f}% "
                    f"lvl={coach_buff.coach_level:.2f} aim={100 * metrics.get('Coach/aim_valid_rate', 0.0):.0f}%"
                    if (n_coach > 0 and coach_buff is not None)
                    else ""
                )
                print(
                    f"[RL-V3 {tag}] iter {it:03d}/{args_cli.max_iterations} | "
                    f"winV1={100 * ema_win_v1:.1f}% winV2={100 * ema_win_v2:.1f}% winH={100 * ema_win_hist:.1f}%"
                    f"{coach_tag_p} | "
                    f"fall={100 * ema_fall:.2f}% ownU={100 * ema_own_u:.1f}% shf={100 * ema_shf:.2f}% dhf={100 * ema_dhf:.2f}% | "
                    f"hits={ema_hits:.2f} ev={ev:.2f} upd={n_actor_upd:02d} kl={metrics['RL/approx_kl']:.4f} "
                    f"clip={100 * metrics['RL/clip_frac']:.1f}% lr={lr_act_now:.1e} "
                    f"std={metrics['RL/std_leg']:.3f}/{metrics['RL/std_upper']:.3f}{shot_tag}{place_tag}{aux_tag}{sc_tag} | {dt_it:.1f}s ({el_m:.1f}m)",
                    flush=True,
                )

            if (it + 1) % args_cli.save_interval == 0 or it == args_cli.max_iterations - 1:
                _save_rl_ckpt(
                    log_dir / f"model_{it}.pt",
                    student,
                    critic,
                    actor_opt,
                    critic_opt,
                    it,
                    metrics,
                    saveability_critic=saveability_critic,
                    coach_buff=coach_buff,
                    teacher_opt=teacher_opt,
                    teacher_source_sha256=teacher_source_sha256,
                    teacher_pool_path=teacher_pool_path,
                    ref_actor=ref_actor,
                )
            if not in_warmup and it >= sched_start + 5:
                score = _compute_eval_score(ema_win_v1, ema_win_v2, ema_shf, ema_dhf, ema_fall, ema_own_u, ema_win_hist)
                if score > best_score:
                    best_score = score
                    _save_rl_ckpt(
                        log_dir / "model_best_rl.pt",
                        student,
                        critic,
                        actor_opt,
                        critic_opt,
                        it,
                        metrics,
                        saveability_critic=saveability_critic,
                        coach_buff=coach_buff,
                        teacher_opt=teacher_opt,
                        teacher_source_sha256=teacher_source_sha256,
                        teacher_pool_path=teacher_pool_path,
                        ref_actor=ref_actor,
                    )

        final_ckpt = log_dir / "model_final.pt"
        _save_rl_ckpt(
            final_ckpt,
            student,
            critic,
            actor_opt,
            critic_opt,
            args_cli.max_iterations - 1,
            metrics,
            saveability_critic=saveability_critic,
            coach_buff=coach_buff,
            teacher_opt=teacher_opt,
            teacher_source_sha256=teacher_source_sha256,
            teacher_pool_path=teacher_pool_path,
            ref_actor=ref_actor,
        )
        best_ckpt = log_dir / "model_best.pt"
        best_rl_ckpt = log_dir / "model_best_rl.pt"
        chosen = best_ckpt if best_ckpt.is_file() else (best_rl_ckpt if best_rl_ckpt.is_file() else final_ckpt)
        meta = None
        if not args_cli.skip_export:
            meta = export_checkpoint_to_dir(chosen, export_dir, stage_label="v3_phase2_final_e2e", write_zip=True)
        (log_dir / "phase2_summary.json").write_text(
            json.dumps(
                {
                    "chosen_checkpoint": str(chosen),
                    "reward_weights": reward_weights,
                    "failure_pool": None
                    if failure_pool is None
                    else {
                        "path": str(failure_pool_path),
                        "capture_courts": len(failure_capture_ids),
                        "max_event_steps": failure_pool.max_event_steps,
                        "stats": failure_pool.stats(),
                    },
                    "teacher_supervision": None
                    if teacher_pool is None
                    else {
                        "path": teacher_pool_path,
                        "source_checkpoint_sha256": teacher_source_sha256,
                        "interval": args_cli.teacher_update_interval,
                        "batch_size": args_cli.teacher_batch_size,
                        "lr": args_cli.teacher_lr,
                        "retention_weight": args_cli.teacher_retention_weight,
                        "anchor_coef": args_cli.teacher_anchor_coef,
                        "pool_summary": teacher_pool.summary(),
                    },
                    "final_metrics": metrics,
                    "export": meta,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if meta is None:
            print(f"[RL-V3] ALL DONE! RL checkpoint saved -> {final_ckpt} (export skipped)", flush=True)
        else:
            print(f"[RL-V3] ALL DONE! Pure E2E GRU exported -> {export_dir / 'policy.pt'}", flush=True)
    finally:
        if sw_run is not None:
            try:
                sw_run.finish()
            except Exception:
                pass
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
