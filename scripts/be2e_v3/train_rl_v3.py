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
parser.add_argument(
    "--rewind_branches",
    type=int,
    default=0,
    help="Fresh current-policy counterfactual branches per failure event (0 disables).",
)
parser.add_argument(
    "--rewind_steps", type=int, default=32, help="Pre-failure rewind horizon; must divide into chunk_len chunks."
)
parser.add_argument("--rewind_max_cases", type=int, default=4, help="Maximum failed courts trained per rewind event.")
parser.add_argument(
    "--rewind_events_per_iter", type=int, default=1, help="Bound branch simulation cost per PPO iteration."
)
parser.add_argument(
    "--rewind_recovery_bonus",
    type=float,
    default=0.5,
    help="Reward for reaching the original failure time without an own error in a branch.",
)
parser.add_argument(
    "--rewind_advantage_weight",
    type=float,
    default=1.0,
    help="Relative normalized advantage weight for rewind sequences.",
)
parser.add_argument(
    "--rewind_determinism_tol",
    type=float,
    default=1e-4,
    help="Reject a rewind event if two restored exact-action probes exceed this root-state error.",
)
parser.add_argument("--pre_rollout_steps", type=int, default=150, help="Steady-state desync steps before iter 0.")
parser.add_argument(
    "--det_eval_interval", type=int, default=15, help="Periodic zero-noise eval interval (0 to disable)."
)
parser.add_argument("--det_eval_steps", type=int, default=200, help="Steps per zero-noise deterministic evaluation.")
parser.add_argument("--max_snapshots", type=int, default=12)
parser.add_argument("--archive_interval", type=int, default=15)
parser.add_argument("--save_interval", type=int, default=20)
parser.add_argument("--log_dir", default="/personal_fast_storage/BadmintonLab-Game/logs/be2e_v3/v3_pfsp_rl_gru")
parser.add_argument("--export_dir", default="/personal_fast_storage/BadmintonLab-Game/outputs/export_v3/v3_final_e2e")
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
parser.add_argument("--swanlab", action="store_true")
parser.add_argument("--swanlab_project", default="badmintonlab-be2e-v3")
parser.add_argument("--swanlab_name", default="v3_phase2_pfsp_rl_gru256")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if len(args_cli.history_checkpoint) >= args_cli.max_snapshots:
    parser.error("--max_snapshots must leave room for the Phase 1 historical opponent")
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
if args_cli.rewind_branches < 0 or args_cli.rewind_branches == 1:
    parser.error("--rewind_branches must be 0 (disabled) or >= 2 fresh alternative branches")
if args_cli.rewind_branches > 0:
    if args_cli.rewind_steps < 1 or args_cli.rewind_steps % args_cli.chunk_len != 0:
        parser.error("--rewind_steps must be positive and divisible by --chunk_len")
    if args_cli.rewind_steps > args_cli.horizon:
        parser.error("--rewind_steps cannot exceed --horizon")
    if args_cli.rewind_max_cases < 1 or args_cli.rewind_events_per_iter < 1:
        parser.error("--rewind_max_cases and --rewind_events_per_iter must be positive")
    if not math.isfinite(args_cli.rewind_recovery_bonus) or args_cli.rewind_recovery_bonus < 0.0:
        parser.error("--rewind_recovery_bonus must be finite and non-negative")
    if not math.isfinite(args_cli.rewind_advantage_weight) or args_cli.rewind_advantage_weight < 0.0:
        parser.error("--rewind_advantage_weight must be finite and non-negative")
    if not math.isfinite(args_cli.rewind_determinism_tol) or args_cli.rewind_determinism_tol <= 0.0:
        parser.error("--rewind_determinism_tol must be finite and positive")
if any(f < 0.0 for f in (args_cli.frac_self, args_cli.frac_hist, args_cli.frac_v2, args_cli.frac_v1)) or (
    args_cli.frac_self + args_cli.frac_hist + args_cli.frac_v2 + args_cli.frac_v1 <= 0.0
):
    parser.error("--frac_{self,hist,v2,v1} must be non-negative with positive sum")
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
    FailureRewindRing,
    RewindRecord,
    attribute_own_failures,
    capture_court_state,
    capture_torch_rng,
    compute_gae,
    masked_mean,
    masked_whiten,
    restore_court_state,
    restore_torch_rng,
    select_rewind_cases,
)
from badmintonlab_game.be2e_v3.rewards import (  # noqa: E402
    compute_ballistic_aux_loss,
    miss_proximity_penalty,
    outgoing_shot_quality_reward,
    own_side_landing_loss,
    partition_opponent_courts,
    rally_win_loss_reward,
    serve_height_margin_penalty,
    stability_margin_penalty,
    wide_save_bonus,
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


def _gaussian_log_prob(actions: torch.Tensor, mu: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    var = std.square().clamp_min(1e-8)
    log_scale = torch.log(std.clamp_min(1e-6))
    return (-0.5 * ((actions - mu).square() / var + 2.0 * log_scale + math.log(2.0 * math.pi))).sum(dim=-1)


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
) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "format": "be2e_v3_rl_ckpt",
            "iteration": int(iteration),
            "hidden_dim": int(student.hidden_dim),
            "student_state_dict": student.state_dict(),
            "critic_state_dict": critic.state_dict(),
            "actor_opt_state_dict": actor_opt.state_dict(),
            "critic_opt_state_dict": critic_opt.state_dict(),
            "metrics": metrics,
        },
        tmp,
    )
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
        "clean_shot_bonus": args_cli.clean_shot_bonus,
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
        "eval_own_err_weight": args_cli.eval_own_err_weight,
        "aux_ballistic_coef": args_cli.aux_ballistic_coef,
        "smooth_coef": args_cli.smooth_coef,
    }

    # 4-way opponent pool partition across n_courts (defaults: 35% self, 25% hist, 20% V2-50Hz, 20% V1-champ)
    n_self, n_hist, n_v2, n_v1 = partition_opponent_courts(
        n_courts, args_cli.frac_self, args_cli.frac_hist, args_cli.frac_v2, args_cli.frac_v1
    )
    c_self_end = n_self
    c_hist_end = c_self_end + n_hist
    c_v2_end = c_hist_end + n_v2

    print(
        f"[RL-V3] courts={n_courts} (self={n_self}, hist={n_hist}, v2={n_v2}, v1={n_v1}) | "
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

        start_iter = 0
        best_score = -1e9
        best_det_score = -1e9
        lr_act_now = float(args_cli.lr_actor)
        if args_cli.resume:
            ck = torch.load(args_cli.resume, map_location=dev, weights_only=False)
            student.load_state_dict(ck["student_state_dict"], strict=True)
            critic.load_state_dict(ck["critic_state_dict"], strict=True)
            actor_opt.load_state_dict(ck["actor_opt_state_dict"])
            critic_opt.load_state_dict(ck["critic_opt_state_dict"])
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
        v2_opp = (
            V2TeacherGPU.from_default_v2(n_v2, dev, base._robots[0], repo_root=str(repo_root)) if n_v2 > 0 else None
        )
        v1_opp = torch.jit.load(args_cli.v1_checkpoint, map_location=dev).eval() if n_v1 > 0 else None

        all_courts = torch.arange(n_courts, dtype=torch.long, device=dev)
        self_courts = all_courts[:c_self_end]
        hist_courts = all_courts[c_self_end:c_hist_end]
        v2_courts = all_courts[c_hist_end:c_v2_end]
        v1_courts = all_courts[c_v2_end:]

        learner_side = torch.randint(0, 2, (n_courts,), device=dev, dtype=torch.long)
        hist_assign = torch.zeros(n_hist, dtype=torch.long, device=dev)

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
        v1_last_a = torch.zeros((n_v1, E2E_ACTION_DIM), device=dev)
        court_fell = torch.zeros((n_courts, 2), dtype=torch.bool, device=dev)
        first_fall_phase = torch.full((n_courts, 2), -1, dtype=torch.long, device=dev)
        court_min_rk_dist = torch.full((n_courts,), 9.9, device=dev)
        court_age = torch.zeros((n_courts,), dtype=torch.long, device=dev)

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
        rewind_ring = FailureRewindRing(args_cli.rewind_steps) if args_cli.rewind_branches > 0 else None
        rewind_events_used = 0

        def _learner_features_priv(
            court_ids: torch.Tensor, l_raw: torch.Tensor, last_a: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            feats, _ = preprocess_raw_115_to_140(l_raw, last_a)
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
                court_ids,
                learner_side[court_ids],
                ball_pos_c,
                ball_vel_c,
                pelvis_pos_c,
                pelvis_yaw_c,
                self_root_z,
                self_grav_b,
                opp_pos_c,
                opp_grav_b,
            )
            return feats, priv

        def _extract_learner_inputs(r0: torch.Tensor, r1: torch.Tensor, rst: torch.Tensor):
            raw_both = torch.stack((r0, r1), dim=1)
            l_raw = raw_both[all_courts, learner_side]
            la = torch.where(rst.unsqueeze(-1), torch.zeros_like(learner_last_a), learner_last_a)
            feats, priv = _learner_features_priv(all_courts, l_raw, la)
            return raw_both, l_raw, feats, priv

        def _sample_hist_slots(k: int) -> torch.Tensor:
            if len(hist_snapshots) == 1:
                return torch.zeros(k, dtype=torch.long, device=dev)
            weights = torch.tensor([max(0.05, (1.0 - w) ** 2) for w in hist_win_ema], dtype=torch.float32, device=dev)
            probs = weights / weights.sum()
            return torch.multinomial(probs, num_samples=k, replacement=True)

        def _step_opponents(raw_both: torch.Tensor, opp_side: torch.Tensor, learner_act: torch.Tensor) -> torch.Tensor:
            nonlocal v3_opp_h, v3_opp_last_a, v1_last_a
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

            if n_v2 > 0 and v2_opp is not None:
                opp_raw_v2 = raw_both[v2_courts, opp_side[v2_courts]]
                a_opp_v2, _, _ = v2_opp.step_raw_115(opp_raw_v2)
                act_both[v2_courts, opp_side[v2_courts]] = a_opp_v2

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

        @torch.no_grad()
        def _run_failure_rewind(failure) -> tuple[dict | None, dict]:
            """Replay one global pre-failure window and branch only selected learners.

            Opponent actions and non-selected courts replay their original actions. Two cheap
            physics-only probes verify that restoring the reconstructed state is repeatable.
            Every training branch then draws fresh current-policy actions and log probabilities;
            forced original learner actions are diagnostic only and never enter PPO.
            """
            stats = {
                "events": 0.0,
                "branches": 0.0,
                "cases": 0.0,
                "samples": 0.0,
                "recoveries": 0.0,
                "own_errors": 0.0,
                "rejected": 0.0,
                "determinism_error": 0.0,
                "source_replay_error": 0.0,
                "first_bad_step": -1.0,
            }
            if rewind_ring is None or len(rewind_ring) != args_cli.rewind_steps:
                return None, stats
            start, records = rewind_ring.window()
            start_fell = start.court_fell[all_courts, learner_side]
            case_ids = select_rewind_cases(
                failure.any,
                court_age,
                min_age=args_cli.rewind_steps,
                max_cases=args_cli.rewind_max_cases,
                start_fell=start_fell,
            )
            if len(case_ids) == 0:
                return None, stats

            terminal_state = capture_court_state(base)
            main_rng = capture_torch_rng(dev)
            k_steps = len(records)
            n_cases = len(case_ids)
            case_side = learner_side[case_ids]
            case_arange = torch.arange(n_cases, device=dev)
            rw_chunks = k_steps // c_len
            branches: list[dict] = []

            def _root_error(reference) -> torch.Tensor:
                error = torch.zeros((), device=dev)
                for s in (0, 1):
                    error = torch.maximum(
                        error,
                        (
                            base._robots[s].data.root_state_w[case_ids]
                            - reference.tensors[f"robot_{s}.root_state_w"][case_ids]
                        )
                        .abs()
                        .amax(),
                    )
                return torch.maximum(
                    error,
                    (base._shuttle.data.root_state_w[case_ids] - reference.tensors["shuttle.root_state_w"][case_ids])
                    .abs()
                    .amax(),
                )

            def _restore_rewind_start() -> None:
                # Make the pre-restore contact/cache state identical for every probe and branch.
                restore_court_state(base, terminal_state, reset_sim=True)
                restore_court_state(base, start.state)

            try:
                # PhysX does not expose contact-solver warm-start state. Compare the reconstructed
                # rollout to the source for diagnostics, then require two reconstructed rollouts
                # to match each other before any counterfactual data is accepted.
                _restore_rewind_start()
                probe_trace = []
                for record in records:
                    raw_env.step(torch.cat((record.action_both[:, 0], record.action_both[:, 1]), dim=-1))
                    probe_trace.append(
                        tuple(asset.data.root_state_w[case_ids].clone() for asset in (*base._robots, base._shuttle))
                    )
                stats["source_replay_error"] = float(_root_error(terminal_state).item())

                _restore_rewind_start()
                repeated_trace = []
                for record in records:
                    raw_env.step(torch.cat((record.action_both[:, 0], record.action_both[:, 1]), dim=-1))
                    repeated_trace.append(
                        tuple(asset.data.root_state_w[case_ids].clone() for asset in (*base._robots, base._shuttle))
                    )
                probe_roots = torch.stack([torch.stack(step) for step in probe_trace])
                repeated_roots = torch.stack([torch.stack(step) for step in repeated_trace])
                step_errors = (probe_roots - repeated_roots).abs().amax(dim=(1, 2, 3))
                stats["determinism_error"] = float(step_errors.max().item())
                bad_steps = (step_errors > args_cli.rewind_determinism_tol).nonzero(as_tuple=False)
                if len(bad_steps) > 0:
                    stats["first_bad_step"] = float(bad_steps[0, 0].item())
                if stats["determinism_error"] > args_cli.rewind_determinism_tol:
                    stats["rejected"] = 1.0
                    return None, stats

                for _ in range(args_cli.rewind_branches):
                    _restore_rewind_start()
                    h = start.learner_h[case_ids].clone()
                    last_a = start.learner_last_a[case_ids].clone()
                    ref_h_local = start.ref_h[case_ids].clone()
                    resets = start.court_reset[case_ids].clone()
                    fell = start.court_fell[case_ids].clone()
                    active = torch.ones(n_cases, dtype=torch.bool, device=dev)
                    had_failure = torch.zeros(n_cases, dtype=torch.bool, device=dev)
                    had_win = torch.zeros(n_cases, dtype=torch.bool, device=dev)
                    recovered = torch.zeros(n_cases, dtype=torch.bool, device=dev)

                    rb = {
                        "feats": torch.empty((k_steps, n_cases, E2E_FEAT_DIM), device=dev),
                        "priv": torch.empty((k_steps, n_cases, PRIV_CRITIC_EXTRA_DIM), device=dev),
                        "resets": torch.empty((k_steps, n_cases), dtype=torch.bool, device=dev),
                        "actions": torch.empty((k_steps, n_cases, E2E_ACTION_DIM), device=dev),
                        "old_mu": torch.empty((k_steps, n_cases, E2E_ACTION_DIM), device=dev),
                        "logp": torch.empty((k_steps, n_cases), device=dev),
                        "values": torch.empty((k_steps, n_cases), device=dev),
                        "rewards": torch.empty((k_steps, n_cases), device=dev),
                        "dones": torch.empty((k_steps, n_cases), dtype=torch.bool, device=dev),
                        "ref_mu": torch.empty((k_steps, n_cases, E2E_ACTION_DIM), device=dev),
                        "mask": torch.empty((k_steps, n_cases), dtype=torch.bool, device=dev),
                        "h_inits": torch.empty((rw_chunks, n_cases, hidden_dim), device=dev),
                    }
                    for t, record in enumerate(records):
                        if t % c_len == 0:
                            rb["h_inits"][t // c_len] = h
                        # The extractor always returns all courts; pass full reset flags and select cases afterwards.
                        full_reset = torch.zeros(n_courts, dtype=torch.bool, device=dev)
                        full_reset[case_ids] = resets
                        raw_both = torch.stack(
                            (extractor.build_raw_115(0, full_reset), extractor.build_raw_115(1, full_reset)), dim=1
                        )
                        l_raw = raw_both[case_ids, case_side]
                        la = torch.where(resets.unsqueeze(-1), torch.zeros_like(last_a), last_a)
                        feats, priv = _learner_features_priv(case_ids, l_raw, la)
                        mu, h_next, _ = student.step_features(feats, h, resets)
                        val = critic(student.obs_norm(feats), student.gru_ln(h_next), priv)
                        ref_mu, ref_h_next, _ = ref_actor.step_features(feats, ref_h_local, resets)

                        original_a = record.action_both[case_ids, case_side]
                        noise = torch.zeros_like(mu)
                        noise[:, active_idx_t] = old_std_active * torch.randn((n_cases, len(active_idx_t)), device=dev)
                        sampled = (mu + noise).clamp(-6.0, 6.0)
                        act = torch.where(active.unsqueeze(-1), sampled, original_a)
                        logp = _gaussian_log_prob(act[:, active_idx_t], mu[:, active_idx_t], old_std_active)
                        action_both = record.action_both.clone()
                        action_both[case_ids, case_side] = act

                        rew = (
                            args_cli.smooth_coef
                            * (act - last_a).square().sum(dim=-1)
                            * (~resets).float()
                            * active.float()
                        )
                        _, _, terminated, truncated, _ = raw_env.step(
                            torch.cat((action_both[:, 0], action_both[:, 1]), dim=-1)
                        )
                        origins = base.scene.env_origins[case_ids]
                        newly_fell_learner = torch.zeros(n_cases, dtype=torch.bool, device=dev)
                        for s in (0, 1):
                            rd = base._robots[s].data
                            h_rel = rd.root_pos_w[case_ids, 2] - origins[:, 2]
                            tilt = torch.acos((-rd.projected_gravity_b[case_ids, 2]).clamp(-1.0, 1.0))
                            already_fell = fell[:, s]
                            is_learner_s = case_side == s
                            if (
                                args_cli.tilt_margin_coef != 0.0
                                or args_cli.height_margin_coef != 0.0
                                or args_cli.brake_angvel_coef != 0.0
                            ):
                                stab = stability_margin_penalty(
                                    h_rel,
                                    tilt,
                                    rd.root_ang_vel_b[case_ids, :2].norm(dim=-1),
                                    already_fell,
                                    dt=float(base.step_dt),
                                    tilt_margin_rad=args_cli.tilt_margin_rad,
                                    tilt_coef=args_cli.tilt_margin_coef,
                                    height_margin_m=args_cli.height_margin_m,
                                    height_coef=args_cli.height_margin_coef,
                                    brake_angvel_coef=args_cli.brake_angvel_coef,
                                )
                                rew += stab * is_learner_s.float() * active.float()
                            newly = (~already_fell) & ((h_rel < 0.45) | (tilt > 1.25))
                            fell[:, s] |= newly
                            newly_fell_learner |= newly & is_learner_s
                            rew += args_cli.fall_penalty * (newly & is_learner_s & active).float()

                        term_case = base.rally_resolved[case_ids] | terminated[case_ids]
                        tout_case = (~term_case) & truncated[case_ids]
                        done_case = term_case | tout_case
                        learner_fell_now = fell[case_arange, case_side]
                        outcome = attribute_own_failures(
                            done_mask=done_case,
                            tout_mask=tout_case,
                            rally_loser=base.rally_loser[case_ids],
                            learner_side=case_side,
                            learner_fell=learner_fell_now,
                            serve_height_fault=base.serve_height_fault[case_ids],
                            double_hit_fault=base.double_hit_fault[case_ids],
                            out_fault=base.out_fault[case_ids],
                            net_fault=base.net_fault[case_ids],
                            shuttle_landed=base.shuttle_landed[case_ids],
                            last_hitter=base.last_hitter[case_ids],
                        )
                        rew += rally_win_loss_reward(
                            outcome.won,
                            outcome.lost,
                            learner_fell_now,
                            win_reward=args_cli.win_reward,
                            void_win_on_fall=args_cli.void_win_on_fall,
                        )
                        foul = base.serve_height_fault[case_ids] | base.double_hit_fault[case_ids]
                        rew += args_cli.fault_penalty * (outcome.lost & foul).float()
                        rew += args_cli.out_penalty * (outcome.lost & base.out_fault[case_ids]).float()
                        rew += args_cli.net_penalty * (outcome.lost & base.net_fault[case_ids]).float()
                        own_side = own_side_landing_loss(
                            base.shuttle_landed[case_ids],
                            base.rally_loser[case_ids],
                            base.last_hitter[case_ids],
                            foul | base.out_fault[case_ids] | base.net_fault[case_ids],
                        )
                        if args_cli.own_side_landing_penalty:
                            rew += args_cli.own_side_landing_penalty * (outcome.lost & own_side).float()

                        rb["feats"][t] = feats
                        rb["priv"][t] = priv
                        rb["resets"][t] = resets
                        rb["actions"][t] = act
                        rb["old_mu"][t] = mu
                        rb["logp"][t] = logp
                        rb["values"][t] = val
                        rb["dones"][t] = done_case
                        rb["ref_mu"][t] = ref_mu
                        rb["mask"][t] = active

                        h = h_next.detach()
                        last_a = act.detach()
                        ref_h_local = ref_h_next.detach()
                        had_failure |= outcome.any | (newly_fell_learner & active)
                        had_win |= outcome.won

                        if bool(tout_case.any().item()):
                            z_rst = torch.zeros_like(resets)
                            raw_both_t = torch.stack(
                                (
                                    extractor.build_raw_115(0, z_rst.new_zeros(n_courts)),
                                    extractor.build_raw_115(1, z_rst.new_zeros(n_courts)),
                                ),
                                dim=1,
                            )
                            raw_t = raw_both_t[case_ids, case_side]
                            feats_t, priv_t = _learner_features_priv(case_ids, raw_t, last_a)
                            _, h_t, _ = student.step_features(feats_t, h, z_rst)
                            v_t = critic(student.obs_norm(feats_t), student.gru_ln(h_t), priv_t)
                            rew = torch.where(tout_case, rew + args_cli.gamma * v_t, rew)

                        if t == k_steps - 1:
                            recovered = active & ~done_case & ~had_failure
                            rew += args_cli.rewind_recovery_bonus * recovered.float()
                        rb["rewards"][t] = torch.where(active, rew, torch.zeros_like(rew))
                        active = active & ~done_case
                        resets = done_case

                    z_rst = torch.zeros(n_cases, dtype=torch.bool, device=dev)
                    raw_both_end = torch.stack(
                        (
                            extractor.build_raw_115(0, torch.zeros(n_courts, dtype=torch.bool, device=dev)),
                            extractor.build_raw_115(1, torch.zeros(n_courts, dtype=torch.bool, device=dev)),
                        ),
                        dim=1,
                    )
                    feats_end, priv_end = _learner_features_priv(case_ids, raw_both_end[case_ids, case_side], last_a)
                    _, h_end, _ = student.step_features(feats_end, h, z_rst)
                    rb["next_value"] = critic(student.obs_norm(feats_end), student.gru_ln(h_end), priv_end)
                    branches.append(rb)
                    stats["branches"] += 1.0
                    stats["samples"] += float(n_cases)
                    success = recovered | (had_win & ~had_failure)
                    stats["recoveries"] += float(success.sum().item())
                    stats["own_errors"] += float(had_failure.sum().item())
            finally:
                restore_court_state(base, terminal_state, reset_sim=True)
                restore_torch_rng(main_rng, dev)

            result = {}
            for key in (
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
            ):
                result[key] = torch.cat([b[key] for b in branches], dim=1)
            result["h_inits"] = torch.cat([b["h_inits"] for b in branches], dim=1)
            result["next_value"] = torch.cat([b["next_value"] for b in branches], dim=0)
            stats["events"] = 1.0
            stats["cases"] = float(n_cases)
            return result, stats

        def _compute_eval_score(
            win_v1: float,
            win_v2: float,
            shf: float,
            dhf: float,
            fall: float,
            own_unforced: float = 0.0,
        ) -> float:
            if n_v1 > 0 and n_v2 > 0:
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
            """Advance the live courts with deterministic actions and optionally tally outcomes."""
            nonlocal court_reset, learner_h, learner_last_a, ref_h
            student.eval()
            d_tally = {"self": [0, 0], "hist": [0, 0], "v2": [0, 0], "v1": [0, 0]}
            d_rallies = 0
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
            counts = torch.zeros((4, len(categories)), dtype=torch.long, device=dev) if audit else None
            group_boundaries = torch.tensor([c_self_end, c_hist_end, c_v2_end], device=dev) if audit else None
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

                    _, _, terminated, truncated, _ = raw_env.step(torch.cat((act_both[:, 0], act_both[:, 1]), dim=-1))

                    origins = base.scene.env_origins
                    for s in (0, 1):
                        rd = base._robots[s].data
                        h_rel = rd.root_pos_w[:, 2] - origins[:, 2]
                        tilt = torch.acos((-rd.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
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

                    if record:
                        l_jh_eval = base.just_hit[all_courts, learner_side]
                        if bool(l_jh_eval.any().item()):
                            jh_ids = l_jh_eval.nonzero(as_tuple=False).squeeze(-1)
                            jh_y_c = (base._shuttle.data.root_pos_w[jh_ids, 1] - origins[jh_ids, 1]) * torch.where(
                                learner_side[jh_ids] == 0, 1.0, -1.0
                            )
                            d_fh_saves += int((jh_y_c < -1.0).sum().item())
                            d_bh_saves += int((jh_y_c > 1.0).sum().item())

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
                                _foul = base.serve_height_fault[v_ids] | base.double_hit_fault[v_ids]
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
                                    ("v1", c_v2_end, n_courts),
                                ):
                                    m_g = (v_ids >= lo) & (v_ids < hi)
                                    if m_g.any():
                                        d_tally[key][0] += int(v_won[m_g].sum().item())
                                        d_tally[key][1] += int(m_g.sum().item())

                        base._reset_idx(done_ids)
                        court_fell[done_ids] = False
                        first_fall_phase[done_ids] = -1
                        court_min_rk_dist[done_ids] = 9.9
                        court_age[done_ids] = 0
                        learner_side[done_ids] = torch.randint(0, 2, (len(done_ids),), device=dev, dtype=torch.long)

                        if n_hist > 0:
                            in_hist = (done_ids >= c_self_end) & (done_ids < c_hist_end)
                            if in_hist.any():
                                h_loc_all = done_ids[in_hist] - c_self_end
                                hist_assign[h_loc_all] = _sample_hist_slots(len(h_loc_all))

                        if n_v1 > 0:
                            in_v1 = done_ids >= c_v2_end
                            if in_v1.any():
                                v1_d_all = done_ids[in_v1]
                                new_v1_side = 1 - learner_side[v1_d_all]
                                for s in (0, 1):
                                    m = new_v1_side == s
                                    if m.any():
                                        reset_v1_side_pose(base, v1_d_all[m], s)

                        base.scene.write_data_to_sim()
                        base.sim.forward()

            result = {
                "rallies": float(d_rallies),
                "win_v1": d_tally["v1"][0] / max(1, d_tally["v1"][1]),
                "win_v2": d_tally["v2"][0] / max(1, d_tally["v2"][1]),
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
                "hits": d_hits / max(1, d_rallies),
            }
            if counts is not None:
                result["opponents"] = {
                    name: dict(zip(categories, row, strict=True))
                    for name, row in zip(d_tally, counts.tolist(), strict=True)
                }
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
                det0["win_v1"], det0["win_v2"], det0["shf"], det0["dhf"], det0["fall"], baseline_own_u
            )
            if start_iter == 0:
                best_det_score = baseline_score
            baseline_label = "Phase1" if start_iter == 0 else f"resume-{start_iter - 1}"
            print(
                f"[RL-V3 DET-EVAL] baseline({baseline_label}) | rallies={int(det0['rallies'])} "
                f"winV1={100 * det0['win_v1']:.1f}% winV2={100 * det0['win_v2']:.1f}% "
                f"winH={100 * det0['win_hist']:.1f}% winS={100 * det0['win_self']:.1f}% | "
                f"fall={100 * det0['fall']:.2f}% ownErr={100 * det0['own_err']:.1f}%"
                f"(net={100 * det0['own_net']:.1f},out={100 * det0['own_out']:.1f}/R={100 * det0['own_out_r']:.1f},own={100 * det0['own_onside']:.1f}) "
                f"fhSave={100 * det0['fh_save_rate']:.1f}%(bh={100 * det0['bh_save_rate']:.1f}%) "
                f"fhMiss={100 * det0['fh_miss_rate']:.1f}%(bh={100 * det0['bh_miss_rate']:.1f}%) "
                f"shf={100 * det0['shf']:.2f}% dhf={100 * det0['dhf']:.2f}% "
                f"hits={det0['hits']:.2f} | score={baseline_score:.4f}",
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
        t_wall0 = time.time()
        for it in range(start_iter, args_cli.max_iterations):
            t_it0 = time.time()
            in_warmup = (it < args_cli.critic_warmup_iters) or (
                start_iter > 0 and it < start_iter + args_cli.resume_critic_warmup_iters
            )
            kl_leg = _cosine_sched(
                it,
                sched_start,
                args_cli.max_iterations,
                args_cli.kl_anchor_leg_start,
                args_cli.kl_anchor_leg_end,
            )
            kl_upper = _cosine_sched(
                it,
                sched_start,
                args_cli.max_iterations,
                args_cli.kl_anchor_upper_start,
                args_cli.kl_anchor_upper_end,
            )
            for pg in actor_opt.param_groups:
                pg["lr"] = lr_act_now

            student.eval()
            critic.eval()
            std_now = _get_std()
            old_std_active = std_now[active_idx_t].detach()

            tally = {"self": [0, 0], "hist": [0, 0], "v2": [0, 0], "v1": [0, 0]}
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
            rewind_events_used = 0
            rewind_batches: list[dict] = []
            rewind_stats = {
                "events": 0.0,
                "branches": 0.0,
                "cases": 0.0,
                "samples": 0.0,
                "recoveries": 0.0,
                "own_errors": 0.0,
                "rejected": 0.0,
                "determinism_error": 0.0,
                "source_replay_error": 0.0,
                "first_bad_step": -1.0,
            }
            if rewind_ring is not None:
                rewind_ring.clear()
            use_shot_shaping = (
                args_cli.clean_shot_bonus != 0.0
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
                    raw_both, _, feats, priv = _extract_learner_inputs(raw0, raw1, court_reset)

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

                    # Sample ONLY on 21 active body joints (head joints are deterministic & excluded from PPO)
                    noise = torch.zeros_like(mu)
                    noise[:, active_idx_t] = old_std_active * torch.randn((n_courts, len(active_idx_t)), device=dev)
                    act = (mu + noise).clamp(-6.0, 6.0)
                    logp = _gaussian_log_prob(act[:, active_idx_t], mu[:, active_idx_t], old_std_active)

                    # Opponents: self (0..c_self_end), hist (c_self_end..c_hist_end), V2, V1
                    opp_side = 1 - learner_side
                    act_both = _step_opponents(raw_both, opp_side, act)

                    # Smoothness penalty before updating last_a
                    smooth_rew = (
                        args_cli.smooth_coef * (act - learner_last_a).square().sum(dim=-1) * (~court_reset).float()
                    )
                    ball_z_before = base._shuttle.data.root_pos_w[:, 2] - base.scene.env_origins[:, 2]

                    if rewind_ring is not None and rewind_events_used < args_cli.rewind_events_per_iter:
                        rewind_ring.append(
                            RewindRecord(
                                state=capture_court_state(base),
                                action_both=act_both,
                                learner_h=learner_h,
                                learner_last_a=learner_last_a,
                                ref_h=ref_h,
                                court_reset=court_reset,
                                court_fell=court_fell,
                                court_min_rk_dist=court_min_rk_dist,
                            )
                        )
                    _, _, terminated, truncated, _ = raw_env.step(torch.cat((act_both[:, 0], act_both[:, 1]), dim=-1))
                    court_age += 1

                    # Per-step rewards
                    rew = smooth_rew.clone()
                    origins = base.scene.env_origins
                    for s in (0, 1):
                        rd = base._robots[s].data
                        h_rel = rd.root_pos_w[:, 2] - origins[:, 2]
                        tilt = torch.acos((-rd.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
                        already_fell = court_fell[:, s]
                        is_learner_s = learner_side == s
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
                        court_fell[:, s] |= newly_fell
                        rew += args_cli.fall_penalty * (newly_fell & is_learner_s).float()

                    learner_just_hit = base.just_hit[all_courts, learner_side]
                    if args_cli.miss_prox_coef != 0.0:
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
                        if args_cli.clean_shot_bonus > 0.0 and args_cli.clean_shot_max_hits > 0:
                            over_cap = base.hit_count[hit_ids, learner_side[hit_ids]] > int(
                                args_cli.clean_shot_max_hits
                            )
                            shot_rew = (
                                shot_rew
                                - float(args_cli.clean_shot_bonus) * (shot_info["clean_legal"] & over_cap).float()
                            )
                        if args_cli.wide_fh_save_bonus > 0.0 or args_cli.wide_bh_save_bonus > 0.0:
                            under_cap = (
                                base.hit_count[hit_ids, learner_side[hit_ids]] <= int(args_cli.clean_shot_max_hits)
                                if args_cli.clean_shot_max_hits > 0
                                else torch.ones_like(shot_info["clean_legal"])
                            )
                            shot_rew = shot_rew + wide_save_bonus(
                                sh_pos_c[:, 1],
                                shot_info["clean_legal"] & under_cap,
                                forehand_bonus=args_cli.wide_fh_save_bonus,
                                backhand_bonus=args_cli.wide_bh_save_bonus,
                            )
                        rew[hit_ids] += shot_rew
                        ep_shot_rew_sum += float(shot_rew.sum().item())
                        ep_shot_clean += int(shot_info["clean_legal"].sum().item())
                        ep_shot_n += int(len(hit_ids))

                    term_mask = base.rally_resolved | terminated
                    tout_mask = (~term_mask) & truncated
                    done_mask = term_mask | tout_mask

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
                            )

                    # Store transition (before updating learner_last_a/learner_h)
                    buf_feats[step] = feats
                    buf_priv[step] = priv
                    buf_resets[step] = court_reset
                    buf_actions[step] = act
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
                        rewind_ring is not None
                        and rewind_events_used < args_cli.rewind_events_per_iter
                        and bool(done_mask.any().item())
                    ):
                        failure = attribute_own_failures(
                            done_mask=done_mask,
                            tout_mask=tout_mask,
                            rally_loser=base.rally_loser,
                            learner_side=learner_side,
                            learner_fell=court_fell[all_courts, learner_side],
                            serve_height_fault=base.serve_height_fault,
                            double_hit_fault=base.double_hit_fault,
                            out_fault=base.out_fault,
                            net_fault=base.net_fault,
                            shuttle_landed=base.shuttle_landed,
                            last_hitter=base.last_hitter,
                        )
                        if bool(failure.any.any().item()):
                            rewind_batch, event_stats = _run_failure_rewind(failure)
                            for key in rewind_stats:
                                if key in ("determinism_error", "source_replay_error"):
                                    rewind_stats[key] = max(rewind_stats[key], event_stats[key])
                                elif key == "first_bad_step":
                                    if rewind_stats[key] < 0.0 and event_stats[key] >= 0.0:
                                        rewind_stats[key] = event_stats[key]
                                else:
                                    rewind_stats[key] += event_stats[key]
                            if rewind_batch is not None:
                                rewind_batches.append(rewind_batch)
                            if event_stats["events"] > 0.0 or event_stats["rejected"] > 0.0:
                                rewind_events_used += 1
                                rewind_ring.clear()
                                if event_stats["rejected"] > 0.0:
                                    print(
                                        f"[RL-V3 REWIND] rejected non-deterministic replay at iter {it}, step {step}: "
                                        f"restore_error={event_stats['determinism_error']:.3e}, "
                                        f"source_error={event_stats['source_replay_error']:.3e}, "
                                        f"first_step={int(event_stats['first_bad_step'])}",
                                        flush=True,
                                    )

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
                                ("v1", c_v2_end, n_courts),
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

                        base._reset_idx(done_ids)
                        court_fell[done_ids] = False
                        first_fall_phase[done_ids] = -1
                        court_min_rk_dist[done_ids] = 9.9
                        court_age[done_ids] = 0
                        learner_side[done_ids] = torch.randint(0, 2, (len(done_ids),), device=dev, dtype=torch.long)

                        if n_hist > 0:
                            in_hist = (done_ids >= c_self_end) & (done_ids < c_hist_end)
                            if in_hist.any():
                                h_loc_all = done_ids[in_hist] - c_self_end
                                hist_assign[h_loc_all] = _sample_hist_slots(len(h_loc_all))

                        if n_v1 > 0:
                            in_v1 = done_ids >= c_v2_end
                            if in_v1.any():
                                v1_d_all = done_ids[in_v1]
                                new_v1_side = 1 - learner_side[v1_d_all]
                                for s in (0, 1):
                                    m = new_v1_side == s
                                    if m.any():
                                        reset_v1_side_pose(base, v1_d_all[m], s)

                        base.scene.write_data_to_sim()
                        base.sim.forward()

                # Bootstrap final value for GAE
                raw0_end = extractor.build_raw_115(0, court_reset)
                raw1_end = extractor.build_raw_115(1, court_reset)
                _, _, feats_end, priv_end = _extract_learner_inputs(raw0_end, raw1_end, court_reset)
                h_end_in = torch.where(court_reset.unsqueeze(-1), torch.zeros_like(learner_h), learner_h)
                _, h_end_next, _ = student.step_features(feats_end, h_end_in, court_reset)
                next_val = critic(student.obs_norm(feats_end), student.gru_ln(h_end_next), priv_end)

                # Compute GAE independently for the main rollout and every counterfactual event.
                advantages, returns = compute_gae(
                    buf_rewards, buf_values, buf_dones, next_val, gamma=args_cli.gamma, lam=args_cli.lam
                )
                adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                for rb in rewind_batches:
                    rw_adv, rw_ret = compute_gae(
                        rb["rewards"],
                        rb["values"],
                        rb["dones"],
                        rb["next_value"],
                        gamma=args_cli.gamma,
                        lam=args_cli.lam,
                    )
                    rb["adv"] = masked_whiten(rw_adv, rb["mask"]) * args_cli.rewind_advantage_weight
                    rb["returns"] = rw_ret

            # Reshape (T, B, ...) -> (c_len, chunks * B, ...), then append rewind sequences.
            def _chunkify(x: torch.Tensor) -> torch.Tensor:
                chunks = x.shape[0] // c_len
                batch = x.shape[1]
                rest = x.shape[2:]
                return (
                    x.view(chunks, c_len, batch, *rest)
                    .permute(1, 0, 2, *range(3, 3 + len(rest)))
                    .reshape(c_len, chunks * batch, *rest)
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
            c_mask = torch.ones_like(c_adv, dtype=torch.bool)
            c_h0 = buf_h_inits.reshape(-1, hidden_dim)
            for rb in rewind_batches:
                c_feats = torch.cat((c_feats, _chunkify(rb["feats"])), dim=1)
                c_priv = torch.cat((c_priv, _chunkify(rb["priv"])), dim=1)
                c_resets = torch.cat((c_resets, _chunkify(rb["resets"])), dim=1)
                c_actions = torch.cat((c_actions, _chunkify(rb["actions"])), dim=1)
                c_old_mu = torch.cat((c_old_mu, _chunkify(rb["old_mu"])), dim=1)
                c_old_logp = torch.cat((c_old_logp, _chunkify(rb["logp"])), dim=1)
                c_adv = torch.cat((c_adv, _chunkify(rb["adv"])), dim=1)
                c_ret = torch.cat((c_ret, _chunkify(rb["returns"])), dim=1)
                c_old_val = torch.cat((c_old_val, _chunkify(rb["values"])), dim=1)
                c_ref_mu = torch.cat((c_ref_mu, _chunkify(rb["ref_mu"])), dim=1)
                c_mask = torch.cat((c_mask, _chunkify(rb["mask"])), dim=1)
                c_h0 = torch.cat((c_h0, rb["h_inits"].reshape(-1, hidden_dim)), dim=0)
            n_seqs = c_feats.shape[1]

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
                    mask_mb = c_mask[:, idx]
                    mask_f_mb = mask_mb.to(dtype=f_mb.dtype)
                    h0_mb = c_h0[idx]

                    mu_mb, h_norms_mb, _, aux_mb = student.forward_sequence(f_mb, h0_mb, r_mb, return_aux=need_aux)
                    x_norm_mb = student.obs_norm(f_mb).detach()
                    v_pred = critic(x_norm_mb, h_norms_mb.detach(), p_mb)

                    v_clip = old_v_mb + (v_pred - old_v_mb).clamp(-0.2, 0.2)
                    vf_element = 0.5 * torch.maximum((v_pred - ret_mb).square(), (v_clip - ret_mb).square())
                    vf_loss = masked_mean(vf_element, mask_f_mb)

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
                                torch.log(std_act / old_std_active.clamp_min(1e-6))
                                + (old_std_active.square() + (old_mu_act - mu_act).square())
                                / (2.0 * std_act.square().clamp_min(1e-8))
                                - 0.5
                            ).sum(dim=-1)
                            kl_val = float(masked_mean(kl_exact, mask_f_mb).item())
                            clip_frac = float(
                                masked_mean(
                                    ((ratio - 1.0).abs() > args_cli.clip_param).to(dtype=ratio.dtype), mask_f_mb
                                ).item()
                            )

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
                        pi_loss = -masked_mean(torch.minimum(surr1, surr2), mask_f_mb)
                        ent = (0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(std_act)).sum()

                        # Dimensionally consistent KL-to-ref anchor (leg steadier, upper freed, head locked by MSE)
                        diff_sq = (mu_mb - ref_mb).square()
                        leg_kl_ref = masked_mean(
                            (0.5 * diff_sq[..., leg_idx_t] / std_mb[leg_idx_t].detach().square().clamp_min(1e-6)).sum(
                                dim=-1
                            ),
                            mask_f_mb,
                        )
                        up_kl_ref = masked_mean(
                            (
                                0.5 * diff_sq[..., upper_idx_t] / std_mb[upper_idx_t].detach().square().clamp_min(1e-6)
                            ).sum(dim=-1),
                            mask_f_mb,
                        )
                        head_mse_ref = masked_mean(diff_sq[..., head_idx_t].sum(dim=-1), mask_f_mb)
                        kl_anc_weighted = (
                            kl_leg * leg_kl_ref + kl_upper * up_kl_ref + args_cli.head_anchor_coef * head_mse_ref
                        )
                        kl_anc = masked_mean(diff_sq[..., active_idx_t].mean(dim=-1), mask_f_mb)

                        total_pi = pi_loss + kl_anc_weighted - args_cli.entropy_coef * ent
                        if need_aux and aux_mb is not None:
                            loss_aux, aux_hit_acc = compute_ballistic_aux_loss(aux_mb, p_mb, sample_mask=mask_f_mb)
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
                "Rewind/events": rewind_stats["events"],
                "Rewind/branches": rewind_stats["branches"],
                "Rewind/cases": rewind_stats["cases"],
                "Rewind/recovery_rate": rewind_stats["recoveries"] / max(1.0, rewind_stats["samples"]),
                "Rewind/own_error_rate": rewind_stats["own_errors"] / max(1.0, rewind_stats["samples"]),
                "Rewind/rejected": rewind_stats["rejected"],
                "Rewind/determinism_error": rewind_stats["determinism_error"],
                "Rewind/source_replay_error": rewind_stats["source_replay_error"],
                "Rewind/first_bad_step": rewind_stats["first_bad_step"],
                "Perf/iter_sec": dt_it,
            }

            # Periodic zero-noise deterministic evaluation on all steady-state courts
            run_det_now = (
                args_cli.det_eval_interval > 0
                and (not in_warmup)
                and (((it + 1) % args_cli.det_eval_interval == 0) or (it == args_cli.max_iterations - 1))
            )
            if run_det_now:
                det_m = _run_det_eval(args_cli.det_eval_steps, record=True)
                det_own_u = det_m["own_out"] + det_m["own_net"] + det_m["own_onside"]
                det_score = _compute_eval_score(
                    det_m["win_v1"], det_m["win_v2"], det_m["shf"], det_m["dhf"], det_m["fall"], det_own_u
                )
                metrics.update(
                    {
                        "DetEval/win_vs_v1": det_m["win_v1"],
                        "DetEval/win_vs_v2": det_m["win_v2"],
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
                        "DetEval/score": det_score,
                    }
                )
                improved_tag = ""
                if det_score > best_det_score:
                    best_det_score = det_score
                    _save_rl_ckpt(log_dir / "model_best.pt", student, critic, actor_opt, critic_opt, it, metrics)
                    improved_tag = " [NEW BEST]"
                print(
                    f"[RL-V3 DET-EVAL] iter {it:03d}/{args_cli.max_iterations} | rallies={int(det_m['rallies'])} "
                    f"winV1={100 * det_m['win_v1']:.1f}% winV2={100 * det_m['win_v2']:.1f}% "
                    f"winH={100 * det_m['win_hist']:.1f}% winS={100 * det_m['win_self']:.1f}% | "
                    f"fall={100 * det_m['fall']:.2f}% ownErr={100 * det_m['own_err']:.1f}%"
                    f"(net={100 * det_m['own_net']:.1f},out={100 * det_m['own_out']:.1f}/R={100 * det_m['own_out_r']:.1f},own={100 * det_m['own_onside']:.1f}) "
                    f"fhSave={100 * det_m['fh_save_rate']:.1f}%(bh={100 * det_m['bh_save_rate']:.1f}%) "
                    f"fhMiss={100 * det_m['fh_miss_rate']:.1f}%(bh={100 * det_m['bh_miss_rate']:.1f}%) "
                    f"shf={100 * det_m['shf']:.2f}% dhf={100 * det_m['dhf']:.2f}% "
                    f"hits={det_m['hits']:.2f} | score={det_score:.4f}{improved_tag}",
                    flush=True,
                )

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
                rewind_tag = (
                    f" rewind={int(rewind_stats['recoveries'])}/{int(rewind_stats['samples'])}"
                    f"(restore={rewind_stats['determinism_error']:.1e},source={rewind_stats['source_replay_error']:.1e})"
                    if rewind_stats["branches"] > 0
                    else ""
                )
                print(
                    f"[RL-V3 {tag}] iter {it:03d}/{args_cli.max_iterations} | "
                    f"winV1={100 * ema_win_v1:.1f}% winV2={100 * ema_win_v2:.1f}% winH={100 * ema_win_hist:.1f}% | "
                    f"fall={100 * ema_fall:.2f}% ownU={100 * ema_own_u:.1f}% shf={100 * ema_shf:.2f}% dhf={100 * ema_dhf:.2f}% | "
                    f"hits={ema_hits:.2f} ev={ev:.2f} upd={n_actor_upd:02d} kl={metrics['RL/approx_kl']:.4f} "
                    f"clip={100 * metrics['RL/clip_frac']:.1f}% lr={lr_act_now:.1e} "
                    f"std={metrics['RL/std_leg']:.3f}/{metrics['RL/std_upper']:.3f}{shot_tag}{rewind_tag}{aux_tag} | {dt_it:.1f}s ({el_m:.1f}m)",
                    flush=True,
                )

            if (it + 1) % args_cli.save_interval == 0 or it == args_cli.max_iterations - 1:
                _save_rl_ckpt(log_dir / f"model_{it}.pt", student, critic, actor_opt, critic_opt, it, metrics)
            if not in_warmup and it >= sched_start + 5:
                score = _compute_eval_score(ema_win_v1, ema_win_v2, ema_shf, ema_dhf, ema_fall, ema_own_u)
                if score > best_score:
                    best_score = score
                    _save_rl_ckpt(log_dir / "model_best_rl.pt", student, critic, actor_opt, critic_opt, it, metrics)

        final_ckpt = log_dir / "model_final.pt"
        _save_rl_ckpt(final_ckpt, student, critic, actor_opt, critic_opt, args_cli.max_iterations - 1, metrics)
        best_ckpt = log_dir / "model_best.pt"
        best_rl_ckpt = log_dir / "model_best_rl.pt"
        chosen = best_ckpt if best_ckpt.is_file() else (best_rl_ckpt if best_rl_ckpt.is_file() else final_ckpt)
        meta = export_checkpoint_to_dir(chosen, export_dir, stage_label="v3_phase2_final_e2e", write_zip=True)
        (log_dir / "phase2_summary.json").write_text(
            json.dumps(
                {
                    "chosen_checkpoint": str(chosen),
                    "reward_weights": reward_weights,
                    "final_metrics": metrics,
                    "export": meta,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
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
