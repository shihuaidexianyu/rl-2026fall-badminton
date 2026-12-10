"""Phase 2 (V9 Reborn): 8,192-Court Dual-Track Recurrent PPO (Multi-Ball + PFSP/VR+ Match).

Starts from a Benchmark-v2.0-verified Phase 1 Multi-Ball DAgger seed and jointly optimizes
a pure single-GRU policy (869,911 params, zero RK4/aux/rule gates at export) across TWO
simultaneous arena tracks inside every PPO rollout:

  Track A (default 35% courts): Multi-Ball Fundamentals & 2-3 Shot Active Recovery Arena
    - Pre-solved RK4-verified GPU feed bank (15 zones, deep high clears, wide FH/BH,
      tight net drops, body jam/drive/smash, OOB/into-net let-go drills).
    - Randomized robot starts, velocity perturbations, 25% cold starts, extreme opp poses.
    - Chained 2-3 shot opposite-corner sequences with telescoping potential-based post-hit
      center recovery reward -> permanently prevents fundamentals forgetting AND unlocks
      proactive center recovery + 2-shot transitions beyond V2 Teacher!

  Track B (default 65% courts): Competitive Full-Rally Match Arena (+ 25% wide-box serves)
    - 30% Latest Self-Play
    - 20% PFSP Historical Snapshots (V9_DAgger + optional V6/V7/V8 + live snapshots)
    - 15% Frozen V2-50Hz Teacher
    - 15% Frozen V8 Champion
    - 20% Bounded Natural V2-VR+ Coach (auto-leveled challenge band)
    - Balanced win/loss + zero-delay shot quality + gated dynamic placement + anti-error +
      telescoping post-hit center recovery + pre-fall upright stability margins.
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

import torch

from isaaclab.app import AppLauncher

REPO = Path(__file__).resolve().parents[2]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="T1-Be2eV2-SelfPlay-v0")
parser.add_argument("--init_checkpoint", required=True, help="Phase 1 Multi-Ball DAgger checkpoint (.pt).")
parser.add_argument("--resume", default=None, help="Optional Phase 2 dual-track checkpoint to resume from.")
parser.add_argument("--num_envs", type=int, default=8192)
parser.add_argument("--num_threads", type=int, default=6)
parser.add_argument("--frac_multiball", type=float, default=0.35, help="Fraction of courts running Multi-Ball + 2-Shot PPO.")
parser.add_argument("--seed", type=int, default=20261210)
parser.add_argument("--max_iterations", type=int, default=240)
parser.add_argument("--critic_warmup_iters", type=int, default=6)
parser.add_argument("--horizon", type=int, default=128, help="Rollout steps per iter (multiple of chunk_len).")
parser.add_argument("--chunk_len", type=int, default=32)
parser.add_argument("--epochs", type=int, default=4)
parser.add_argument("--minibatch_seqs", type=int, default=4096)
parser.add_argument("--bf16", action="store_true", default=True)
parser.add_argument("--no_bf16", action="store_false", dest="bf16")
parser.add_argument("--gamma", type=float, default=0.995)
parser.add_argument("--lam", type=float, default=0.96)
parser.add_argument("--clip_param", type=float, default=0.12)
parser.add_argument("--lr_actor", type=float, default=6e-6)
parser.add_argument("--lr_actor_min", type=float, default=1e-6)
parser.add_argument("--lr_actor_max", type=float, default=1.8e-5)
parser.add_argument("--lr_critic", type=float, default=5e-4)
parser.add_argument("--init_std_leg", type=float, default=0.032)
parser.add_argument("--init_std_upper", type=float, default=0.055)
parser.add_argument("--entropy_coef", type=float, default=0.0004)
parser.add_argument("--target_kl", type=float, default=0.012)
parser.add_argument("--kl_anchor_leg_start", type=float, default=0.012)
parser.add_argument("--kl_anchor_leg_end", type=float, default=0.003)
parser.add_argument("--kl_anchor_upper_start", type=float, default=0.004)
parser.add_argument("--kl_anchor_upper_end", type=float, default=0.0005)
parser.add_argument("--head_anchor_coef", type=float, default=2.0)
parser.add_argument("--aux_ballistic_coef", type=float, default=0.05)

# Track A: Multi-Ball + 2-Shot Active Recovery rewards
parser.add_argument("--mb_clean_reward", type=float, default=0.55)
parser.add_argument("--mb_chain_bonus", type=float, default=0.30, help="Extra bonus for clean Shot 2/3 return.")
parser.add_argument("--mb_err_penalty", type=float, default=-0.35)
parser.add_argument("--mb_miss_penalty", type=float, default=-0.50)
parser.add_argument("--mb_oob_letgo_reward", type=float, default=0.35)
parser.add_argument("--mb_oob_chase_penalty", type=float, default=-0.55)
parser.add_argument("--mb_center_rec_coef", type=float, default=0.08, help="Telescoping reward/m toward (-3.35, 0) in recovery.")
parser.add_argument("--mb_placement_bonus", type=float, default=0.18)

# Track B: Match opponent mix & rewards
parser.add_argument("--match_frac_self", type=float, default=0.30)
parser.add_argument("--match_frac_hist", type=float, default=0.20)
parser.add_argument("--match_frac_v2", type=float, default=0.15)
parser.add_argument("--match_frac_v8", type=float, default=0.15)
parser.add_argument("--match_frac_coach", type=float, default=0.20)
parser.add_argument("--wide_serve_prob", type=float, default=0.25)
parser.add_argument("--win_reward", type=float, default=1.0)
parser.add_argument("--fault_penalty", type=float, default=-0.50)
parser.add_argument("--out_penalty", type=float, default=-0.14)
parser.add_argument("--net_penalty", type=float, default=-0.10)
parser.add_argument("--own_side_penalty", type=float, default=-0.15)
parser.add_argument("--fall_penalty", type=float, default=-0.40)
parser.add_argument("--clean_shot_bonus", type=float, default=0.10)
parser.add_argument("--clean_shot_max_hits", type=int, default=8)
parser.add_argument("--placement_bonus", type=float, default=0.12)
parser.add_argument("--wide_fh_save_bonus", type=float, default=0.14)
parser.add_argument("--wide_bh_save_bonus", type=float, default=0.14)
parser.add_argument("--shot_net_margin_m", type=float, default=0.16)
parser.add_argument("--shot_net_margin_coef", type=float, default=-0.08)
parser.add_argument("--shot_side_margin_m", type=float, default=0.28)
parser.add_argument("--shot_base_margin_m", type=float, default=0.28)
parser.add_argument("--shot_out_margin_coef", type=float, default=-0.08)
parser.add_argument("--shot_own_side_coef", type=float, default=-0.12)
parser.add_argument("--match_center_rec_coef", type=float, default=0.04)
parser.add_argument("--miss_prox_coef", type=float, default=-0.10)
parser.add_argument("--tilt_margin_coef", type=float, default=-0.12)
parser.add_argument("--height_margin_coef", type=float, default=-0.12)
parser.add_argument("--brake_angvel_coef", type=float, default=-0.015)
parser.add_argument("--smooth_coef", type=float, default=-0.0015)

# VR+ Coach (natural bounded aiming)
parser.add_argument("--coach_init_level", type=float, default=0.45)
parser.add_argument("--coach_max_aim_angle_deg", type=float, default=14.0)
parser.add_argument("--coach_max_aim_speed_rel", type=float, default=0.22)
parser.add_argument("--coach_anti_pos_prob", type=float, default=0.35)

parser.add_argument(
    "--v8_checkpoint",
    default=str(REPO / "outputs/submissions/ready_to_submit/v8_be2e_v3_iter1559/policy.pt"),
)
parser.add_argument("--history_checkpoint", action="append", default=[], help="Extra GRU ckpts to seed PFSP pool.")
parser.add_argument("--snapshot_interval", type=int, default=20)
parser.add_argument("--max_hist_pool", type=int, default=10)
parser.add_argument("--save_interval", type=int, default=25)
parser.add_argument("--export_interval", type=int, default=25)
parser.add_argument("--log_dir", default=str(REPO / "logs/be2e_v3/v9_phase2_dualtrack"))
parser.add_argument("--export_dir", default=str(REPO / "outputs/export_v3/v9_phase2_dualtrack"))
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
torch.set_num_threads(int(args_cli.num_threads))
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import omni.kit.app  # noqa: E402

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)

import badmintonlab_game.tasks  # noqa: E402, F401
import carb.settings  # noqa: E402
import gymnasium as gym  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import (  # noqa: E402
    Q_READY_DICT,
    READY_PITCH_RAD,
    READY_ROOT_Z,
    ordered_joint_tensor,
)
from badmintonlab_game.be2e_v3 import (  # noqa: E402
    ACTION_CLIP_ABS,
    E2E_ACTION_DIM,
    E2E_FEAT_DIM,
    PRIV_CRITIC_EXTRA_DIM,
    V3EndToEndGRUCore,
    V3PrivilegedCritic,
    preprocess_raw_115_to_140,
)
from badmintonlab_game.be2e_v3.multiball_arena import MultiBallFeedBank  # noqa: E402
from badmintonlab_game.be2e_v3.rewards import (  # noqa: E402
    dynamic_placement_reward,
    miss_proximity_penalty,
    outgoing_shot_quality_reward,
    own_side_landing_loss,
    rally_win_loss_reward,
    stability_margin_penalty,
    wide_save_bonus,
)
from badmintonlab_game.be2e_v3.v2_coach_buff import (  # noqa: E402
    CoachBuffConfig,
    WeaknessTargetingCoach,
    compute_coach_kinematic_assist,
)
from badmintonlab_game.be2e_v3.v2_teacher_gpu import (  # noqa: E402
    CourtRawObsExtractor,
    V2TeacherGPU,
    build_privileged_critic_feats,
)
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from export_v3 import export_checkpoint_to_dir  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

HEAD_JOINT_INDICES = (0, 1)
UPPER_JOINT_INDICES = (2, 3, 4, 5, 6, 7, 8, 9, 10)
LEG_JOINT_INDICES = (11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22)


def _clone_frozen_actor(src: V3EndToEndGRUCore, device: torch.device) -> V3EndToEndGRUCore:
    dst = copy.deepcopy(src).to(device).eval()
    for p in dst.parameters():
        p.requires_grad_(False)
    return dst


def _gaussian_log_prob(actions: torch.Tensor, mu: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    var = std.square().clamp_min(1e-8)
    return -0.5 * (((actions - mu).square() / var) + 2.0 * torch.log(std.clamp_min(1e-4)) + math.log(2.0 * math.pi)).sum(
        dim=-1
    )


def _sample_clipped_gaussian(
    mu: torch.Tensor, std_active: torch.Tensor, active_idx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    latent = mu.clone()
    noise = torch.randn_like(mu[:, active_idx]) * std_active
    latent[:, active_idx] = mu[:, active_idx] + noise
    act = latent.clamp(-ACTION_CLIP_ABS, ACTION_CLIP_ABS)
    logp = _gaussian_log_prob(latent[:, active_idx], mu[:, active_idx], std_active)
    return latent, act, logp


def _ballistic_aux_loss(aux_pred: torch.Tensor, priv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    land_t = priv[..., 0:2]
    t_land_t = priv[..., 2:3]
    sh_t = priv[..., 3]
    inc_mask = (priv[..., 4] > 0.5) | (priv[..., 5] > 0.5)
    loss_hit = F.binary_cross_entropy_with_logits(aux_pred[..., 3], sh_t)
    inc_f = inc_mask.float().unsqueeze(-1)
    inc_denom = inc_f.sum().clamp_min(1.0)
    loss_phys = (
        F.smooth_l1_loss(aux_pred[..., 0:3], torch.cat((land_t, t_land_t), dim=-1), beta=0.1, reduction="none") * inc_f
    ).sum() / (3.0 * inc_denom)
    hit_acc = ((aux_pred[..., 3] > 0.0) == (sh_t > 0.5)).float().mean()
    return 0.5 * loss_hit + 0.5 * loss_phys, hit_acc


def _save_ckpt(
    path: Path,
    student: V3EndToEndGRUCore,
    critic: V3PrivilegedCritic,
    ref_actor: V3EndToEndGRUCore,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    iteration: int,
    metrics: dict,
    coach_buff: WeaknessTargetingCoach | None = None,
) -> None:
    tmp = path.with_suffix(".pt.tmp")
    payload = {
        "format": "be2e_v3_rl_ckpt",
        "version": "v9_dualtrack_ppo",
        "iteration": int(iteration),
        "hidden_dim": int(student.hidden_dim),
        "student_state_dict": student.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "ref_actor_state_dict": ref_actor.state_dict(),
        "actor_opt_state_dict": actor_opt.state_dict(),
        "critic_opt_state_dict": critic_opt.state_dict(),
        "metrics": metrics,
    }
    if coach_buff is not None:
        payload["coach_buff"] = coach_buff.state_dict()
    torch.save(payload, tmp)
    os.replace(tmp, path)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg):
    torch.manual_seed(args_cli.seed)
    n_courts = int(args_cli.num_envs)
    h_steps = int(args_cli.horizon)
    c_len = int(args_cli.chunk_len)
    if h_steps % c_len != 0:
        raise ValueError(f"--horizon ({h_steps}) must be a multiple of --chunk_len ({c_len})")
    n_chunks_per_court = h_steps // c_len

    env_cfg.scene.num_envs = n_courts
    if n_courts >= 2048:
        scale_4k = max(1, (n_courts + 4095) // 4096)
        env_cfg.sim.physx.gpu_max_rigid_patch_count = max(env_cfg.sim.physx.gpu_max_rigid_patch_count, (2**22) * scale_4k)
        env_cfg.sim.physx.gpu_max_rigid_contact_count = max(env_cfg.sim.physx.gpu_max_rigid_contact_count, (2**23) * scale_4k)
        env_cfg.sim.physx.gpu_found_lost_pairs_capacity = max(env_cfg.sim.physx.gpu_found_lost_pairs_capacity, (2**21) * scale_4k)
        env_cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity = max(
            env_cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity, (2**23) * scale_4k
        )
        env_cfg.sim.physx.gpu_total_aggregate_pairs_capacity = max(
            env_cfg.sim.physx.gpu_total_aggregate_pairs_capacity, (2**21) * scale_4k
        )
        env_cfg.sim.physx.gpu_heap_capacity = max(env_cfg.sim.physx.gpu_heap_capacity, 67108864 * scale_4k)
        env_cfg.sim.physx.gpu_collision_stack_size = max(env_cfg.sim.physx.gpu_collision_stack_size, 67108864 * scale_4k)
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed

    log_dir = Path(args_cli.log_dir).expanduser().resolve()
    export_dir = Path(args_cli.export_dir).expanduser().resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    # Partition courts:
    #   [0, n_mb)                     : Track A — Multi-Ball Fundamentals & 2-3 Shot Recovery
    #   [c_mb_end, c_self_end)        : Track B1 — Latest Self-Play
    #   [c_self_end, c_hist_end)      : Track B2 — PFSP Historical Pool
    #   [c_hist_end, c_v2_end)        : Track B3 — Frozen V2-50Hz
    #   [c_v2_end, c_coach_end)       : Track B4 — Bounded Natural V2-VR+ Coach
    #   [c_coach_end, n_courts)       : Track B5 — Frozen V8 Champion
    n_mb = int(round(n_courts * float(args_cli.frac_multiball)))
    n_match = n_courts - n_mb
    f_tot = (
        args_cli.match_frac_self
        + args_cli.match_frac_hist
        + args_cli.match_frac_v2
        + args_cli.match_frac_coach
        + args_cli.match_frac_v8
    )
    n_self = int(round(n_match * args_cli.match_frac_self / f_tot))
    n_hist = int(round(n_match * args_cli.match_frac_hist / f_tot))
    n_v2 = int(round(n_match * args_cli.match_frac_v2 / f_tot))
    n_coach = int(round(n_match * args_cli.match_frac_coach / f_tot))
    n_v8 = n_match - n_self - n_hist - n_v2 - n_coach

    c_mb_end = n_mb
    c_self_end = c_mb_end + n_self
    c_hist_end = c_self_end + n_hist
    c_v2_end = c_hist_end + n_v2
    c_coach_end = c_v2_end + n_coach

    print(
        f"[RL-V9-DualTrack] courts={n_courts} | TrackA_MB={n_mb} | "
        f"TrackB_Match={n_match} (self={n_self}, hist={n_hist}, v2={n_v2}, coach={n_coach}, v8={n_v8}) | "
        f"H={h_steps}, chunk={c_len}, bf16={args_cli.bf16}",
        flush=True,
    )

    kit_log = Path(carb.settings.get_settings().get("/log/file"))
    log_reader = kit_log.open(encoding="utf-8", errors="replace")

    def check_physics(stage: str) -> None:
        for line in log_reader:
            low = line.lower()
            if ("[error]" in low and ("[omni.physx" in low or "cuda" in low)) or any(
                k in low
                for k in (
                    "buffer overflow",
                    "out of memory",
                    "illegal memory",
                    "simulation is corrupted",
                    "failed to allocate",
                )
            ):
                raise RuntimeError(f"PhysX/CUDA error during {stage} ({kit_log}): {line.strip()}")

    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        base = raw_env.unwrapped
        base.defer_reset = True
        base.skip_manager_obs_rew = True
        dev = torch.device(base.device)
        origins = base.scene.env_origins
        q_ready = ordered_joint_tensor(Q_READY_DICT, list(base._robots[0].joint_names)).to(dev)
        z23_mb = torch.zeros((n_mb, E2E_ACTION_DIM), device=dev)
        center_xy = torch.tensor((-3.35, 0.0), device=dev).unsqueeze(0)

        init_ck = torch.load(args_cli.init_checkpoint, map_location=dev, weights_only=False)
        hidden_dim = int(init_ck.get("hidden_dim", 256))
        student = V3EndToEndGRUCore(feat_dim=E2E_FEAT_DIM, hidden_dim=hidden_dim, action_dim=E2E_ACTION_DIM).to(dev)
        student.load_state_dict(init_ck["student_state_dict"], strict=True)

        leg_idx_t = torch.tensor(LEG_JOINT_INDICES, dtype=torch.long, device=dev)
        upper_idx_t = torch.tensor(UPPER_JOINT_INDICES, dtype=torch.long, device=dev)
        head_idx_t = torch.tensor(HEAD_JOINT_INDICES, dtype=torch.long, device=dev)
        active_idx_t = torch.tensor(sorted(list(LEG_JOINT_INDICES) + list(UPPER_JOINT_INDICES)), dtype=torch.long, device=dev)

        init_std_vec = torch.full((E2E_ACTION_DIM,), args_cli.init_std_leg, device=dev)
        init_std_vec[upper_idx_t] = args_cli.init_std_upper
        init_std_vec[head_idx_t] = 0.005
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

        ref_actor = _clone_frozen_actor(student, dev)
        self_opp_actor = _clone_frozen_actor(student, dev)
        hist_snapshots: list[V3EndToEndGRUCore] = [_clone_frozen_actor(student, dev)]
        hist_win_ema: list[float] = [0.5]

        critic = V3PrivilegedCritic(feat_dim=E2E_FEAT_DIM, hidden_dim=hidden_dim, priv_dim=PRIV_CRITIC_EXTRA_DIM).to(dev)
        actor_net_params = [p for n, p in student.named_parameters() if (not n.startswith("aux_head.")) and (n != "log_std")]
        actor_params = actor_net_params + [student.log_std]
        actor_opt = torch.optim.AdamW(
            [{"params": actor_net_params, "weight_decay": 1e-5}, {"params": [student.log_std], "weight_decay": 0.0}],
            lr=args_cli.lr_actor,
        )
        critic_opt = torch.optim.AdamW(critic.parameters(), lr=args_cli.lr_critic, weight_decay=1e-4)
        aux_opt = (
            torch.optim.AdamW(student.aux_head.parameters(), lr=1e-4, weight_decay=1e-4)
            if args_cli.aux_ballistic_coef > 0.0
            else None
        )

        start_iter = 0
        lr_act_now = float(args_cli.lr_actor)
        if args_cli.resume and os.path.isfile(args_cli.resume):
            ck = torch.load(args_cli.resume, map_location=dev, weights_only=False)
            student.load_state_dict(ck["student_state_dict"], strict=True)
            critic.load_state_dict(ck["critic_state_dict"], strict=True)
            actor_opt.load_state_dict(ck["actor_opt_state_dict"])
            critic_opt.load_state_dict(ck["critic_opt_state_dict"])
            if "ref_actor_state_dict" in ck:
                ref_actor.load_state_dict(ck["ref_actor_state_dict"], strict=True)
            self_opp_actor = _clone_frozen_actor(student, dev)
            lr_act_now = min(max(float(actor_opt.param_groups[0]["lr"]), args_cli.lr_actor_min), args_cli.lr_actor_max)
            start_iter = int(ck.get("iteration", 0)) + 1
            print(f"[RL-V9-DualTrack] Resumed from {args_cli.resume} at iter {start_iter}", flush=True)

        for hp in args_cli.history_checkpoint:
            if os.path.isfile(hp):
                saved = torch.load(hp, map_location="cpu", weights_only=False)
                snap = _clone_frozen_actor(student, dev)
                snap.load_state_dict(saved["student_state_dict"], strict=True)
                hist_snapshots.append(snap)
                hist_win_ema.append(0.5)
        if len(hist_snapshots) > 1:
            print(f"[RL-V9-DualTrack] Seeded PFSP history pool with {len(hist_snapshots)} snapshots.", flush=True)

        extractor = CourtRawObsExtractor(base)
        feed_bank = MultiBallFeedBank(dev, seed=args_cli.seed)

        # Opponents
        n_v2_slots = n_v2 + n_coach
        v2_opp = V2TeacherGPU.from_default_v2(n_v2_slots, dev, base._robots[0], repo_root=str(REPO)) if n_v2_slots > 0 else None
        v8_opp = torch.jit.load(args_cli.v8_checkpoint, map_location=dev).eval() if n_v8 > 0 else None

        coach_cfg = CoachBuffConfig(
            init_level=args_cli.coach_init_level,
            v_cap_min=1.95,
            v_cap_max=2.45,
            aim_alpha=1.0,
            anti_pos_prob=args_cli.coach_anti_pos_prob,
            target_win_lo=0.35,
            target_win_hi=0.58,
            num_candidates=6,
            max_aim_angle_deg=args_cli.coach_max_aim_angle_deg,
            max_aim_speed_rel=args_cli.coach_max_aim_speed_rel,
        )
        coach_buff = WeaknessTargetingCoach(coach_cfg, device=dev, num_courts=n_coach) if n_coach > 0 else None
        target_lead_mask = (
            torch.cat((torch.zeros(n_v2, dtype=torch.bool, device=dev), torch.ones(n_coach, dtype=torch.bool, device=dev)))
            if n_coach > 0
            else None
        )

        # Court index tensors
        all_courts = torch.arange(n_courts, dtype=torch.long, device=dev)
        mb_courts = torch.arange(0, c_mb_end, dtype=torch.long, device=dev)
        self_courts = torch.arange(c_mb_end, c_self_end, dtype=torch.long, device=dev)
        hist_courts = torch.arange(c_self_end, c_hist_end, dtype=torch.long, device=dev)
        v2_courts = torch.arange(c_hist_end, c_v2_end, dtype=torch.long, device=dev)
        coach_courts = torch.arange(c_v2_end, c_coach_end, dtype=torch.long, device=dev)
        v2_and_coach_courts = torch.arange(c_hist_end, c_coach_end, dtype=torch.long, device=dev)
        v8_courts = torch.arange(c_coach_end, n_courts, dtype=torch.long, device=dev)

        learner_side = torch.randint(0, 2, (n_courts,), device=dev, dtype=torch.long)
        learner_side[:n_mb] = 0  # Multi-ball learner always plays canonical Side 0
        hist_assign = torch.zeros(n_hist, dtype=torch.long, device=dev)

        # Multi-ball state tensors
        mb_phase = torch.zeros(n_mb, dtype=torch.long, device=dev)
        mb_timer = torch.zeros(n_mb, dtype=torch.long, device=dev)
        mb_flight_steps = torch.zeros(n_mb, dtype=torch.long, device=dev)
        mb_shot_idx = torch.zeros(n_mb, dtype=torch.long, device=dev)
        mb_max_shots = torch.full((n_mb,), 2, dtype=torch.long, device=dev)
        mb_is_oob = torch.zeros(n_mb, dtype=torch.bool, device=dev)
        mb_feed_pos = torch.zeros((n_mb, 3), device=dev)
        mb_feed_vel = torch.zeros((n_mb, 3), device=dev)
        mb_land_xy = torch.zeros((n_mb, 2), device=dev)
        mb_opp_x = torch.full((n_mb,), 3.6, device=dev)
        mb_opp_y = torch.zeros(n_mb, device=dev)
        mb_opp_yaw = torch.full((n_mb,), math.pi, device=dev)
        mb_prev_cdist = torch.zeros(n_mb, device=dev)

        # Match post-hit telescoping center recovery state
        match_rec_timer = torch.zeros(n_courts, dtype=torch.long, device=dev)
        match_prev_cdist = torch.zeros(n_courts, device=dev)
        waist_id0 = int(base._robots[0].find_bodies("Waist")[0][0])
        waist_id1 = int(base._robots[1].find_bodies("Waist")[0][0])

        def _pelvis_center_dist(c_ids: torch.Tensor, sides: torch.Tensor) -> torch.Tensor:
            p0 = base._robots[0].data.body_link_pos_w[c_ids, waist_id0, :2] - origins[c_ids, :2]
            p1 = base._robots[1].data.body_link_pos_w[c_ids, waist_id1, :2] - origins[c_ids, :2]
            p_c = torch.where((sides == 0).unsqueeze(-1), p0, p1) * torch.where(sides == 0, 1.0, -1.0).unsqueeze(-1)
            return (p_c - center_xy).norm(dim=-1).clamp(max=4.0)

        def _set_robot(
            side: int,
            ids: torch.Tensor,
            x: torch.Tensor,
            y: torch.Tensor,
            yaw: torch.Tensor,
            vx: torch.Tensor | None = None,
            vy: torch.Tensor | None = None,
        ) -> None:
            if len(ids) == 0:
                return
            r = base._robots[side]
            k = len(ids)
            rs = r.data.default_root_state[ids].clone()
            rs[:, 0] = origins[ids, 0] + x
            rs[:, 1] = origins[ids, 1] + y
            rs[:, 2] = origins[ids, 2] + READY_ROOT_Z
            rs[:, 3:7] = quat_from_euler_xyz(
                torch.zeros(k, device=dev), torch.full((k,), READY_PITCH_RAD, device=dev), yaw
            )
            rs[:, 7:] = 0.0
            if vx is not None:
                rs[:, 7] = vx
            if vy is not None:
                rs[:, 8] = vy
            r.write_root_state_to_sim(rs, env_ids=ids)
            r.write_joint_state_to_sim(
                q_ready.unsqueeze(0).expand(k, -1).clone(), torch.zeros((k, 23), device=dev), None, env_ids=ids
            )

        def _set_shuttle(ids: torch.Tensor, pos: torch.Tensor, vel: torch.Tensor) -> None:
            if len(ids) == 0:
                return
            k = len(ids)
            ss = base._shuttle.data.default_root_state[ids].clone()
            ss[:, 0:3] = origins[ids] + pos
            ss[:, 3:7] = torch.tensor((1.0, 0.0, 0.0, 0.0), device=dev).unsqueeze(0).expand(k, -1)
            ss[:, 7:10] = vel
            ss[:, 10:13] = 0.0
            base._shuttle.write_root_state_to_sim(ss, env_ids=ids)

        def _clear_mb_referee(ids: torch.Tensor) -> None:
            base.rally_resolved[ids] = False
            base.rally_just_resolved[ids] = False
            base.rally_loser[ids] = -1
            base.shuttle_landed[ids] = False
            base.net_fault[ids] = False
            base.out_fault[ids] = False
            base.serve_height_fault[ids] = False
            base.double_hit_fault[ids] = False
            base.serve_contact[ids] = False
            base.serve_legal[ids] = False
            base.just_hit[ids] = False
            base._in_contact[ids] = False
            base.initial_hitter[ids] = 1
            base.last_hitter[ids] = 1
            base.next_hitter[ids] = 0
            base.hit_count[ids, 0] = 0
            base.hit_count[ids, 1] = 1

        def _reset_multiball(local_ids: torch.Tensor) -> None:
            k = len(local_ids)
            if k == 0:
                return
            base._reset_idx(local_ids)
            sp, sv, sl, is_oob = feed_bank.sample_shot1(k)
            mb_feed_pos[local_ids] = sp
            mb_feed_vel[local_ids] = sv
            mb_land_xy[local_ids] = sl
            mb_is_oob[local_ids] = is_oob
            mb_shot_idx[local_ids] = 1
            mb_max_shots[local_ids] = torch.where(
                is_oob,
                torch.ones(k, dtype=torch.long, device=dev),
                torch.randint(2, 4, (k,), device=dev, dtype=torch.long),
            )
            mb_flight_steps[local_ids] = 0

            centered = torch.rand(k, device=dev) < 0.30
            r0x = torch.where(centered, torch.full((k,), -3.35, device=dev), -4.50 + 2.35 * torch.rand(k, device=dev))
            r0y = torch.where(centered, torch.zeros(k, device=dev), -1.30 + 2.60 * torch.rand(k, device=dev))
            r0yaw = torch.where(centered, torch.zeros(k, device=dev), -0.35 + 0.70 * torch.rand(k, device=dev))
            pert = torch.rand(k, device=dev) < 0.30
            r0vx = torch.where(pert, -0.45 + 0.90 * torch.rand(k, device=dev), torch.zeros(k, device=dev))
            r0vy = torch.where(pert, -0.45 + 0.90 * torch.rand(k, device=dev), torch.zeros(k, device=dev))
            _set_robot(0, local_ids, r0x, r0y, r0yaw, r0vx, r0vy)

            ox = 1.15 + 4.95 * torch.rand(k, device=dev)
            oy = -2.30 + 4.60 * torch.rand(k, device=dev)
            oyaw = math.pi + (-0.35 + 0.70 * torch.rand(k, device=dev))
            mb_opp_x[local_ids] = ox
            mb_opp_y[local_ids] = oy
            mb_opp_yaw[local_ids] = oyaw
            _set_robot(1, local_ids, ox, oy, oyaw)

            cold = torch.rand(k, device=dev) < 0.25
            w_steps = torch.where(
                cold,
                torch.zeros(k, dtype=torch.long, device=dev),
                torch.randint(5, 39, (k,), device=dev, dtype=torch.long),
            )
            mb_timer[local_ids] = w_steps
            mb_phase[local_ids] = torch.where(w_steps > 0, torch.zeros_like(w_steps), torch.ones_like(w_steps))
            sh_vel_init = torch.where((w_steps > 0).unsqueeze(-1), torch.zeros_like(sv), sv)
            _set_shuttle(local_ids, sp, sh_vel_init)
            _clear_mb_referee(local_ids)

        def _maybe_wide_serve_spawn(match_done_ids: torch.Tensor) -> None:
            if len(match_done_ids) == 0 or args_cli.wide_serve_prob <= 0.0:
                return
            sel = match_done_ids[torch.rand(len(match_done_ids), device=dev) < float(args_cli.wide_serve_prob)]
            if len(sel) == 0:
                return
            srv_side = base.initial_hitter[sel]
            k = len(sel)
            sx = -3.20 + 1.20 * torch.rand(k, device=dev)
            sy = -0.75 + 1.60 * torch.rand(k, device=dev)
            syaw = -0.25 + 0.50 * torch.rand(k, device=dev)
            m0 = srv_side == 0
            if bool(m0.any()):
                _set_robot(0, sel[m0], sx[m0], sy[m0], syaw[m0])
            m1 = srv_side == 1
            if bool(m1.any()):
                _set_robot(1, sel[m1], -sx[m1], -sy[m1], syaw[m1] + math.pi)

        def _sample_hist_slots(k: int) -> torch.Tensor:
            if len(hist_snapshots) == 1:
                return torch.zeros(k, dtype=torch.long, device=dev)
            weights = torch.tensor([max(0.05, (1.0 - w) ** 2) for w in hist_win_ema], dtype=torch.float32, device=dev)
            return torch.multinomial(weights / weights.sum(), num_samples=k, replacement=True)

        # Coach state buffers
        coach_plan_xy = torch.zeros((n_coach, 2), device=dev)
        coach_plan_arc = torch.zeros(n_coach, device=dev)
        coach_plan_valid = torch.zeros(n_coach, dtype=torch.bool, device=dev)
        coach_tgt_xy = torch.zeros((n_coach, 2), device=dev)
        coach_last_target_xy = torch.zeros((n_coach, 2), device=dev)
        coach_last_target_xy[:, 0] = 3.5

        def _refresh_coach_plans(local_mask: torch.Tensor) -> None:
            if coach_buff is None or n_coach == 0 or not bool(local_mask.any().item()):
                return
            loc = local_mask.nonzero(as_tuple=False).squeeze(-1)
            c_ids = coach_courts[loc]
            l_sides = learner_side[c_ids]
            l_is_0 = (l_sides == 0).unsqueeze(-1)
            l_pos = torch.where(
                l_is_0,
                base._robots[0].data.root_pos_w[c_ids] - origins[c_ids],
                base._robots[1].data.root_pos_w[c_ids] - origins[c_ids],
            )
            l_vel = torch.where(l_is_0, base._robots[0].data.root_lin_vel_w[c_ids], base._robots[1].data.root_lin_vel_w[c_ids])
            l_sgn = torch.where(l_sides == 0, 1.0, -1.0).unsqueeze(-1)
            c_sides = 1 - l_sides
            is_srv = (base.initial_hitter[c_ids] == c_sides) & (base.hit_count[c_ids, c_sides] == 0)
            tgt_c, arc_c, _ = coach_buff.select_pre_contact_targets(
                l_pos[:, :2] * l_sgn, learner_pelvis_vel_l=l_vel[:, :2] * l_sgn, court_slots=loc, is_serve=is_srv
            )
            coach_plan_xy[loc] = tgt_c
            coach_plan_arc[loc] = arc_c
            coach_plan_valid[loc] = True
            coach_last_target_xy[loc] = tgt_c

        def _apply_coach_kinematic_assist() -> None:
            if coach_buff is None or n_coach == 0:
                return
            coach_sides = 1 - learner_side[coach_courts]
            for s in (0, 1):
                sel = (coach_sides == s).nonzero(as_tuple=False).squeeze(-1)
                if len(sel) == 0:
                    continue
                ids = coach_courts[sel]
                rd = base._robots[s].data
                vel_6d, modified = compute_coach_kinematic_assist(
                    root_pos_local=rd.root_pos_w[ids] - origins[ids],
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
                if len(m_ids) > 0:
                    base._robots[s].write_root_velocity_to_sim(vel_6d[modified], env_ids=m_ids)

        def _apply_coach_aimbot(done_mask: torch.Tensor) -> None:
            if coach_buff is None or n_coach == 0:
                return
            coach_sides = 1 - learner_side[coach_courts]
            foul = base.serve_height_fault[coach_courts] | base.double_hit_fault[coach_courts]
            jh = base.just_hit[coach_courts, coach_sides] & (~done_mask[coach_courts]) & (~foul)
            if not bool(jh.any().item()):
                return
            hit_loc = jh.nonzero(as_tuple=False).squeeze(-1)
            hit_c = coach_courts[hit_loc]
            hit_s = coach_sides[hit_loc]
            l_s = learner_side[hit_c]
            l_is_0 = (l_s == 0).unsqueeze(-1)
            c_sgn = torch.where(hit_s == 0, 1.0, -1.0).unsqueeze(-1)
            l_sgn = torch.where(l_s == 0, 1.0, -1.0).unsqueeze(-1)
            sh_p = (base._shuttle.data.root_pos_w[hit_c] - origins[hit_c]).clone()
            sh_v = base._shuttle.data.root_lin_vel_w[hit_c].clone()
            sh_p[:, :2] *= c_sgn
            sh_v[:, :2] *= c_sgn
            l_pos = torch.where(
                l_is_0,
                base._robots[0].data.root_pos_w[hit_c] - origins[hit_c],
                base._robots[1].data.root_pos_w[hit_c] - origins[hit_c],
            )
            l_vel = torch.where(l_is_0, base._robots[0].data.root_lin_vel_w[hit_c], base._robots[1].data.root_lin_vel_w[hit_c])
            is_srv = (base.initial_hitter[hit_c] == hit_s) & (base.hit_count[hit_c, hit_s] == 1) & (base.hit_count[hit_c, l_s] == 0)
            vel_new_c, valid_aim, _ = coach_buff.compute_aimed_launch_velocity(
                sh_p,
                sh_v,
                learner_pelvis_xy_l=l_pos[:, :2] * l_sgn,
                learner_pelvis_vel_l=l_vel[:, :2] * l_sgn,
                court_slots=hit_loc,
                is_serve=is_srv,
                preferred_target_xy_c=coach_last_target_xy[hit_loc],
            )
            if bool(valid_aim.any().item()):
                v_ids = hit_c[valid_aim]
                v_w = vel_new_c[valid_aim].clone()
                v_w[:, :2] *= c_sgn[valid_aim]
                ss = base._shuttle.data.root_state_w[v_ids].clone()
                ss[:, 7:10] = v_w
                base._shuttle.write_root_state_to_sim(ss, env_ids=v_ids)

        # Initial env reset
        raw_env.reset()
        _reset_multiball(mb_courts)
        if n_hist > 0:
            hist_assign = _sample_hist_slots(n_hist)
        base.scene.write_data_to_sim()
        base.sim.forward()
        base.prev_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
        base.curr_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
        check_physics("init")

        # Hidden states
        court_reset = torch.ones(n_courts, dtype=torch.bool, device=dev)
        learner_h = torch.zeros((n_courts, hidden_dim), device=dev)
        learner_last_a = torch.zeros((n_courts, E2E_ACTION_DIM), device=dev)
        ref_h = torch.zeros((n_courts, hidden_dim), device=dev)
        v3_opp_h = torch.zeros((n_self + n_hist, hidden_dim), device=dev)
        v3_opp_last_a = torch.zeros((n_self + n_hist, E2E_ACTION_DIM), device=dev)
        court_fell = torch.zeros((n_courts, 2), dtype=torch.bool, device=dev)
        court_min_rk_dist = torch.full((n_courts,), 9.9, device=dev)

        # GPU rollout buffers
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

        def _extract_learner_inputs(r0: torch.Tensor, r1: torch.Tensor, rst: torch.Tensor):
            raw_both = torch.stack((r0, r1), dim=1)
            l_raw = raw_both[all_courts, learner_side]
            la = torch.where(rst.unsqueeze(-1), torch.zeros_like(learner_last_a), learner_last_a)
            feats, _ = preprocess_raw_115_to_140(l_raw, la)
            priv = build_privileged_critic_feats(
                base,
                all_courts,
                learner_side,
                feats[:, 125:128],
                feats[:, 128:131],
                feats[:, 14:17],
                torch.atan2(feats[:, 21], feats[:, 20]),
                feats[:, 2],
                feats[:, 8:11],
                feats[:, 112:115],
                feats[:, 122:125],
            )
            return raw_both, l_raw, feats, priv

        def _step_opponents(raw_both: torch.Tensor, opp_side: torch.Tensor, learner_act: torch.Tensor) -> torch.Tensor:
            nonlocal v3_opp_h, v3_opp_last_a, coach_tgt_xy
            act_both = torch.empty((n_courts, 2, E2E_ACTION_DIM), device=dev)
            act_both[all_courts, learner_side] = learner_act
            act_both[:n_mb, 1] = z23_mb

            n_sh = n_self + n_hist
            if n_sh > 0:
                opp_rst = court_reset[c_mb_end:c_hist_end]
                if bool(opp_rst.any()):
                    v3_opp_h = torch.where(opp_rst.unsqueeze(-1), torch.zeros_like(v3_opp_h), v3_opp_h)
                    v3_opp_last_a = torch.where(opp_rst.unsqueeze(-1), torch.zeros_like(v3_opp_last_a), v3_opp_last_a)
                opp_raw = raw_both[c_mb_end:c_hist_end, opp_side[c_mb_end:c_hist_end]]
                opp_feats, _ = preprocess_raw_115_to_140(opp_raw, v3_opp_last_a)
                a_s, h_s, _ = self_opp_actor.step_features(opp_feats[:n_self], v3_opp_h[:n_self], opp_rst[:n_self])
                act_both[self_courts, opp_side[self_courts]] = a_s
                a_h = torch.empty((n_hist, E2E_ACTION_DIM), device=dev)
                h_h = torch.empty((n_hist, hidden_dim), device=dev)
                for k_idx, snap in enumerate(hist_snapshots):
                    mk = hist_assign == k_idx
                    if bool(mk.any()):
                        ak, hk, _ = snap.step_features(opp_feats[n_self:][mk], v3_opp_h[n_self:][mk], opp_rst[n_self:][mk])
                        a_h[mk] = ak
                        h_h[mk] = hk
                act_both[hist_courts, opp_side[hist_courts]] = a_h
                v3_opp_h = torch.cat((h_s, h_h), dim=0).detach()
                v3_opp_last_a = torch.cat((a_s, a_h), dim=0).detach()

            if n_v2_slots > 0 and v2_opp is not None:
                ov_t = ov_a = ov_m = None
                opp_raw_v2 = raw_both[v2_and_coach_courts, opp_side[v2_and_coach_courts]]
                if coach_buff is not None and n_coach > 0:
                    need_plan = court_reset[coach_courts] | (~coach_plan_valid)
                    if bool(need_plan.any()):
                        _refresh_coach_plans(need_plan)
                    ov_t = torch.zeros((n_v2_slots, 2), device=dev)
                    ov_a = torch.zeros(n_v2_slots, device=dev)
                    ov_m = torch.zeros(n_v2_slots, dtype=torch.bool, device=dev)
                    ov_t[n_v2:] = coach_plan_xy
                    ov_a[n_v2:] = coach_plan_arc
                    ov_m[n_v2:] = coach_plan_valid
                a_v2, _, v2_info = v2_opp.step_raw_115(
                    opp_raw_v2, target_lead_mask=target_lead_mask, override_target_xy=ov_t, override_arc=ov_a, override_mask=ov_m
                )
                act_both[v2_and_coach_courts, opp_side[v2_and_coach_courts]] = a_v2
                if n_coach > 0:
                    coach_tgt_xy = v2_info["tgt_xy"][n_v2:]

            if n_v8 > 0 and v8_opp is not None:
                opp_raw_v8 = raw_both[v8_courts, opp_side[v8_courts]]
                with torch.inference_mode():
                    a_v8 = v8_opp(opp_raw_v8).to(device=dev, dtype=torch.float32)
                act_both[v8_courts, opp_side[v8_courts]] = a_v8
            return act_both

        # EMAs
        ema_mb_cln = ema_mb_s2 = ema_mb_lg = ema_mb_fall = 0.0
        ema_win_v2 = ema_win_v8 = ema_win_coach = ema_win_self = ema_match_fall = ema_hits = 0.0
        ema_init = False
        best_score = -1e9
        t_wall = time.time()

        for it in range(start_iter, args_cli.max_iterations):
            t_it0 = time.time()
            in_warmup = it < args_cli.critic_warmup_iters
            frac_prog = min(1.0, max(0.0, float(it - args_cli.critic_warmup_iters) / max(1.0, float(args_cli.max_iterations - args_cli.critic_warmup_iters))))
            kl_leg = args_cli.kl_anchor_leg_start + frac_prog * (args_cli.kl_anchor_leg_end - args_cli.kl_anchor_leg_start)
            kl_upper = args_cli.kl_anchor_upper_start + frac_prog * (args_cli.kl_anchor_upper_end - args_cli.kl_anchor_upper_start)

            student.eval()
            critic.eval()
            old_std_active = _get_std()[active_idx_t].detach()

            mb_s1_ok = mb_s1_tot = mb_s2_ok = mb_s2_tot = mb_oob_ok = mb_oob_tot = mb_fl = mb_ep = 0
            w_self = t_self = w_hist = t_hist = w_v2 = t_v2 = w_v8 = t_v8 = w_co = t_co = 0
            m_fl = m_ep = 0
            m_hits = 0.0

            with torch.no_grad():
                for step in range(h_steps):
                    if step % c_len == 0:
                        buf_h_inits[step // c_len] = torch.where(
                            court_reset.unsqueeze(-1), torch.zeros_like(learner_h), learner_h
                        )

                    raw0 = extractor.build_raw_115(0, court_reset)
                    raw1 = extractor.build_raw_115(1, court_reset)
                    raw_both, _, feats, priv = _extract_learner_inputs(raw0, raw1, court_reset)
                    if bool(court_reset.any()):
                        learner_h = torch.where(court_reset.unsqueeze(-1), torch.zeros_like(learner_h), learner_h)
                        learner_last_a = torch.where(court_reset.unsqueeze(-1), torch.zeros_like(learner_last_a), learner_last_a)
                        ref_h = torch.where(court_reset.unsqueeze(-1), torch.zeros_like(ref_h), ref_h)

                    mu, h_next, _ = student.step_features(feats, learner_h, court_reset)
                    val = critic(student.obs_norm(feats), student.gru_ln(h_next), priv)
                    ref_mu, ref_h_next, _ = ref_actor.step_features(feats, ref_h, court_reset)

                    latent, act, logp = _sample_clipped_gaussian(mu, old_std_active, active_idx_t)
                    opp_side = 1 - learner_side
                    act_both = _step_opponents(raw_both, opp_side, act)

                    smooth_rew = args_cli.smooth_coef * (act - learner_last_a).square().sum(dim=-1) * (~court_reset).float()
                    ball_z_before = base._shuttle.data.root_pos_w[:, 2] - origins[:, 2]
                    _apply_coach_kinematic_assist()

                    _, _, terminated, truncated, _ = raw_env.step(torch.cat((act_both[:, 0], act_both[:, 1]), dim=-1))
                    rew = smooth_rew.clone()

                    # Upright stability margins & fall detection across ALL 8,192 courts
                    learner_tilt = torch.zeros(n_courts, device=dev)
                    for s in (0, 1):
                        rd = base._robots[s].data
                        h_rel = rd.root_pos_w[:, 2] - origins[:, 2]
                        tilt = torch.acos((-rd.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
                        already_fell = court_fell[:, s]
                        is_l = learner_side == s
                        learner_tilt = torch.where(is_l, tilt, learner_tilt)
                        stab_pen = stability_margin_penalty(
                            h_rel,
                            tilt,
                            rd.root_ang_vel_b[:, :2].norm(dim=-1),
                            already_fell,
                            dt=float(base.step_dt),
                            tilt_margin_rad=0.65,
                            tilt_coef=args_cli.tilt_margin_coef,
                            height_margin_m=0.50,
                            height_coef=args_cli.height_margin_coef,
                            brake_angvel_coef=args_cli.brake_angvel_coef,
                        )
                        rew += stab_pen * is_l.float()
                        newly_fell = (~already_fell) & ((h_rel < 0.45) | (tilt > 1.25))
                        court_fell[:, s] |= newly_fell
                        rew += args_cli.fall_penalty * (newly_fell & is_l).float()

                    # Track closest racket distance for standing-miss shaping
                    opp_jh = base.just_hit[all_courts, 1 - learner_side]
                    if bool(opp_jh.any()):
                        court_min_rk_dist = torch.where(opp_jh, torch.full_like(court_min_rk_dist, 9.9), court_min_rk_dist)
                    sh_loc_all = base._shuttle.data.root_pos_w - origins
                    in_own_half = (sh_loc_all[:, 0] * torch.where(learner_side == 0, 1.0, -1.0)) < 0.0
                    rk_pos_l = torch.where(
                        (learner_side == 0).unsqueeze(-1),
                        base._robots[0].data.body_link_pos_w[:, extractor._sweet_ids[0]] - origins,
                        base._robots[1].data.body_link_pos_w[:, extractor._sweet_ids[1]] - origins,
                    )
                    court_min_rk_dist = torch.where(
                        in_own_half, torch.minimum(court_min_rk_dist, (rk_pos_l - sh_loc_all).norm(dim=-1)), court_min_rk_dist
                    )

                    # =========================================================
                    # TRACK A: MULTI-BALL FUNDAMENTALS & 2-SHOT RECOVERY REWARDS
                    # =========================================================
                    _set_robot(1, mb_courts, mb_opp_x, mb_opp_y, mb_opp_yaw)
                    mb_need_reset = truncated[:n_mb].clone()
                    sh_teleported = torch.zeros(n_courts, dtype=torch.bool, device=dev)

                    p0 = mb_phase == 0
                    p1 = mb_phase == 1
                    p2 = mb_phase == 2

                    if bool(p0.any()):
                        mb_timer[p0] -= 1
                        p0_still = p0 & (mb_timer > 0)
                        if bool(p0_still.any()):
                            ids = p0_still.nonzero(as_tuple=False).squeeze(-1)
                            _set_shuttle(ids, mb_feed_pos[ids], torch.zeros((len(ids), 3), device=dev))
                            _clear_mb_referee(ids)
                            sh_teleported[ids] = True
                        p0_go = p0 & (mb_timer <= 0)
                        if bool(p0_go.any()):
                            ids = p0_go.nonzero(as_tuple=False).squeeze(-1)
                            _set_shuttle(ids, mb_feed_pos[ids], mb_feed_vel[ids])
                            _clear_mb_referee(ids)
                            court_min_rk_dist[ids] = 9.9
                            sh_teleported[ids] = True
                            mb_phase[ids] = 1
                            mb_flight_steps[ids] = 0

                    if bool(p1.any()):
                        mb_flight_steps[p1] += 1
                        p1_hit = p1 & base.just_hit[:n_mb, 0]
                        if bool(p1_hit.any()):
                            ids = p1_hit.nonzero(as_tuple=False).squeeze(-1)
                            sp = (base._shuttle.data.root_pos_w[ids] - origins[ids]).clone()
                            sv = base._shuttle.data.root_lin_vel_w[ids].clone()
                            sq_rew, q = outgoing_shot_quality_reward(
                                sp,
                                sv,
                                clean_shot_bonus=0.0,
                                net_margin_m=args_cli.shot_net_margin_m,
                                net_margin_coef=args_cli.shot_net_margin_coef,
                                side_margin_m=args_cli.shot_side_margin_m,
                                base_margin_m=args_cli.shot_base_margin_m,
                                out_margin_coef=args_cli.shot_out_margin_coef,
                                own_side_coef=args_cli.shot_own_side_coef,
                            )
                            is_oob_h = mb_is_oob[ids]
                            clean_ok = q["clean_legal"] & q["landed"] & (~is_oob_h) & (~court_fell[ids, 0])
                            is_s2 = mb_shot_idx[ids] >= 2

                            # Reward clean return (+ extra Shot 2/3 bonus + wide save + dynamic placement!)
                            r_hit = torch.where(
                                is_oob_h,
                                torch.full((len(ids),), args_cli.mb_oob_chase_penalty, device=dev),
                                torch.where(
                                    clean_ok,
                                    args_cli.mb_clean_reward + args_cli.mb_chain_bonus * is_s2.float() + sq_rew,
                                    torch.full((len(ids),), args_cli.mb_err_penalty, device=dev),
                                ),
                            )
                            r_hit = r_hit + wide_save_bonus(
                                sp[:, 1], clean_ok, forehand_bonus=args_cli.wide_fh_save_bonus, backhand_bonus=args_cli.wide_bh_save_bonus
                            )
                            place_r, _ = dynamic_placement_reward(
                                q,
                                feats[ids, 112:114],
                                feats[ids, 117:119],
                                torch.minimum(ball_z_before[ids], sp[:, 2]),
                                learner_tilt[ids],
                                clean_ok,
                                placement_bonus=args_cli.mb_placement_bonus,
                            )
                            rew[ids] += r_hit + place_r

                            # Tallies
                            leg_m = ~is_oob_h
                            s1_m = leg_m & (~is_s2)
                            s2_m = leg_m & is_s2
                            mb_s1_tot += int(s1_m.sum().item())
                            mb_s1_ok += int((clean_ok & s1_m).sum().item())
                            mb_s2_tot += int(s2_m.sum().item())
                            mb_s2_ok += int((clean_ok & s2_m).sum().item())
                            mb_oob_tot += int(is_oob_h.sum().item())

                            can_chain = clean_ok & (mb_shot_idx[ids] < mb_max_shots[ids])
                            if bool(can_chain.any()):
                                c_ids = ids[can_chain]
                                mb_phase[c_ids] = 2
                                mb_timer[c_ids] = torch.randint(22, 33, (len(c_ids),), device=dev, dtype=torch.long)
                                mb_prev_cdist[c_ids] = _pelvis_center_dist(c_ids, torch.zeros_like(c_ids))
                            end_ids = ids[~can_chain]
                            if len(end_ids) > 0:
                                mb_need_reset[end_ids] = True

                        p1_res = p1 & (~p1_hit) & (base.rally_resolved[:n_mb] | (mb_flight_steps >= 105))
                        if bool(p1_res.any()):
                            ids = p1_res.nonzero(as_tuple=False).squeeze(-1)
                            is_oob_r = mb_is_oob[ids]
                            upright = ~court_fell[ids, 0]
                            r_end = torch.where(
                                is_oob_r,
                                torch.where(upright, torch.full((len(ids),), args_cli.mb_oob_letgo_reward, device=dev), torch.zeros(len(ids), device=dev)),
                                torch.full((len(ids),), args_cli.mb_miss_penalty, device=dev),
                            )
                            rew[ids] += r_end
                            # Tallies
                            leg_r = ~is_oob_r
                            is_s2_r = mb_shot_idx[ids] >= 2
                            mb_s1_tot += int((leg_r & (~is_s2_r)).sum().item())
                            mb_s2_tot += int((leg_r & is_s2_r).sum().item())
                            mb_oob_tot += int(is_oob_r.sum().item())
                            mb_oob_ok += int(is_oob_r.sum().item())
                            mb_need_reset[ids] = True

                    if bool(p2.any()):
                        mb_timer[p2] -= 1
                        p2_ids = p2.nonzero(as_tuple=False).squeeze(-1)
                        # Telescoping potential-based post-hit active center recovery reward!
                        d_now = _pelvis_center_dist(p2_ids, torch.zeros_like(p2_ids))
                        delta_d = (mb_prev_cdist[p2_ids] - d_now).clamp(-0.25, 0.25)
                        ok_rec = (~court_fell[p2_ids, 0]) & (learner_tilt[p2_ids] < 0.72)
                        rew[p2_ids] += args_cli.mb_center_rec_coef * delta_d * ok_rec.float()
                        mb_prev_cdist[p2_ids] = d_now

                        p2_bad = p2 & (court_fell[:n_mb, 0] | base.double_hit_fault[:n_mb])
                        if bool(p2_bad.any()):
                            mb_need_reset[p2_bad] = True
                        p2_wait = p2 & (~p2_bad) & (mb_timer > 0) & base.rally_resolved[:n_mb]
                        if bool(p2_wait.any()):
                            ids = p2_wait.nonzero(as_tuple=False).squeeze(-1)
                            park = torch.stack((mb_opp_x[ids], mb_opp_y[ids], torch.full((len(ids),), 1.95, device=dev)), dim=-1)
                            _set_shuttle(ids, park, torch.zeros((len(ids), 3), device=dev))
                            _clear_mb_referee(ids)
                            sh_teleported[ids] = True
                        p2_go = p2 & (~p2_bad) & (mb_timer <= 0)
                        if bool(p2_go.any()):
                            ids = p2_go.nonzero(as_tuple=False).squeeze(-1)
                            sp2, sv2, sl2 = feed_bank.sample_chained_shot(mb_land_xy[ids])
                            mb_feed_pos[ids] = sp2
                            mb_feed_vel[ids] = sv2
                            mb_land_xy[ids] = sl2
                            mb_shot_idx[ids] += 1
                            mb_flight_steps[ids] = 0
                            mb_phase[ids] = 1
                            _set_shuttle(ids, sp2, sv2)
                            _clear_mb_referee(ids)
                            court_min_rk_dist[ids] = 9.9
                            sh_teleported[ids] = True

                    # =========================================================
                    # TRACK B: COMPETITIVE MATCH REWARDS (courts n_mb..n_courts)
                    # =========================================================
                    # Match post-hit telescoping center recovery
                    m_rec = (match_rec_timer > 0)
                    m_rec[:n_mb] = False
                    if bool(m_rec.any()):
                        r_ids = m_rec.nonzero(as_tuple=False).squeeze(-1)
                        d_now = _pelvis_center_dist(r_ids, learner_side[r_ids])
                        delta_d = (match_prev_cdist[r_ids] - d_now).clamp(-0.25, 0.25)
                        ok_rec = (~court_fell[r_ids, learner_side[r_ids]]) & (learner_tilt[r_ids] < 0.72)
                        rew[r_ids] += args_cli.match_center_rec_coef * delta_d * ok_rec.float()
                        match_prev_cdist[r_ids] = d_now
                        match_rec_timer[r_ids] -= 1

                    m_jh = base.just_hit[all_courts, learner_side].clone()
                    m_jh[:n_mb] = False
                    if bool(m_jh.any()):
                        hit_ids = m_jh.nonzero(as_tuple=False).squeeze(-1)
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
                        under_cap = base.hit_count[hit_ids, learner_side[hit_ids]] <= int(args_cli.clean_shot_max_hits)
                        shot_rew = shot_rew - float(args_cli.clean_shot_bonus) * (shot_info["clean_legal"] & (~under_cap)).float()
                        shot_rew = shot_rew + wide_save_bonus(
                            sh_pos_c[:, 1],
                            shot_info["clean_legal"] & under_cap,
                            forehand_bonus=args_cli.wide_fh_save_bonus,
                            backhand_bonus=args_cli.wide_bh_save_bonus,
                        )
                        opening = (
                            (base.initial_hitter[hit_ids] == learner_side[hit_ids])
                            & (base.hit_count[hit_ids, learner_side[hit_ids]] == 1)
                            & (base.hit_count[hit_ids, 1 - learner_side[hit_ids]] == 0)
                        )
                        foul_h = base.serve_height_fault[hit_ids] | base.double_hit_fault[hit_ids]
                        p_elig = under_cap & (~opening) & (~foul_h) & (~court_fell[hit_ids, learner_side[hit_ids]])
                        place_rew, _ = dynamic_placement_reward(
                            shot_info,
                            feats[hit_ids, 112:114],
                            feats[hit_ids, 117:119],
                            torch.minimum(ball_z_before[hit_ids], sh_pos_c[:, 2]),
                            learner_tilt[hit_ids],
                            p_elig,
                            placement_bonus=args_cli.placement_bonus,
                        )
                        rew[hit_ids] += shot_rew + place_rew

                        # Start 25-step telescoping recovery after clean non-serve hits
                        start_rec = shot_info["clean_legal"] & (~opening) & (~foul_h)
                        if bool(start_rec.any()):
                            sr_ids = hit_ids[start_rec]
                            match_rec_timer[sr_ids] = 25
                            match_prev_cdist[sr_ids] = _pelvis_center_dist(sr_ids, learner_side[sr_ids])

                    match_term = torch.zeros(n_courts, dtype=torch.bool, device=dev)
                    match_tout = torch.zeros(n_courts, dtype=torch.bool, device=dev)
                    match_term[c_mb_end:] = base.rally_resolved[c_mb_end:] | terminated[c_mb_end:]
                    match_tout[c_mb_end:] = (~match_term[c_mb_end:]) & truncated[c_mb_end:]
                    match_done = match_term | match_tout

                    _apply_coach_aimbot(match_done)
                    if coach_buff is not None and n_coach > 0:
                        l_jh_c = m_jh[coach_courts] & (~match_done[coach_courts])
                        if bool(l_jh_c.any()):
                            _refresh_coach_plans(l_jh_c)

                    if bool(match_term.any()):
                        loser = base.rally_loser
                        valid = match_term & (loser >= 0) & (loser <= 1)
                        won = valid & (loser != learner_side)
                        lost = valid & (loser == learner_side)
                        foul = base.serve_height_fault | base.double_hit_fault
                        l_fell = court_fell[all_courts, learner_side]
                        rew += rally_win_loss_reward(won, lost, l_fell, win_reward=args_cli.win_reward, void_win_on_fall=True)
                        rew += args_cli.fault_penalty * (lost & foul).float()
                        rew += args_cli.out_penalty * (lost & base.out_fault).float()
                        rew += args_cli.net_penalty * (lost & base.net_fault).float()
                        own_side = own_side_landing_loss(base.shuttle_landed, loser, base.last_hitter, foul | base.out_fault | base.net_fault)
                        rew += args_cli.own_side_penalty * (lost & own_side).float()
                        missed_inc = (
                            lost
                            & (~l_fell)
                            & (~foul)
                            & (~base.out_fault)
                            & (~base.net_fault)
                            & (~own_side)
                            & base.shuttle_landed
                            & (court_min_rk_dist < 8.0)
                        )
                        sh_y_c = (base._shuttle.data.root_pos_w[:, 1] - origins[:, 1]) * torch.where(learner_side == 0, 1.0, -1.0)
                        rew += miss_proximity_penalty(missed_inc, court_min_rk_dist, sh_y_c, coef=args_cli.miss_prox_coef, forehand_mult=1.4, backhand_mult=1.0)

                        # Update tallies & PFSP/coach trackers
                        v_ids = valid.nonzero(as_tuple=False).squeeze(-1)
                        if len(v_ids) > 0:
                            v_won = won[v_ids]
                            m_ep += len(v_ids)
                            m_fl += int(l_fell[v_ids].sum().item())
                            m_hits += float(base.hit_count[v_ids].sum(dim=-1).float().sum().item())
                            for lo_c, hi_c, tag in (
                                (c_mb_end, c_self_end, "self"),
                                (c_self_end, c_hist_end, "hist"),
                                (c_hist_end, c_v2_end, "v2"),
                                (c_v2_end, c_coach_end, "coach"),
                                (c_coach_end, n_courts, "v8"),
                            ):
                                m_b = (v_ids >= lo_c) & (v_ids < hi_c)
                                cnt = int(m_b.sum().item())
                                if cnt == 0:
                                    continue
                                ws = int(v_won[m_b].sum().item())
                                if tag == "self":
                                    w_self += ws
                                    t_self += cnt
                                elif tag == "hist":
                                    w_hist += ws
                                    t_hist += cnt
                                    h_loc = v_ids[m_b] - c_self_end
                                    h_slots = hist_assign[h_loc]
                                    for ki in range(len(hist_snapshots)):
                                        mk = h_slots == ki
                                        if bool(mk.any()):
                                            hist_win_ema[ki] = 0.90 * hist_win_ema[ki] + 0.10 * float(v_won[m_b][mk].float().mean().item())
                                elif tag == "v2":
                                    w_v2 += ws
                                    t_v2 += cnt
                                elif tag == "coach":
                                    w_co += ws
                                    t_co += cnt
                                    if coach_buff is not None:
                                        coach_buff.update_win_rate(ws, cnt)
                                elif tag == "v8":
                                    w_v8 += ws
                                    t_v8 += cnt

                    # Unified done mask across Track A & Track B
                    done_mask = match_done.clone()
                    done_mask[:n_mb] = mb_need_reset

                    # Store rollout transition BEFORE updating hidden states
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

                    # Exact timeout bootstrapping for Track B timeouts
                    if bool(match_tout.any()):
                        z_rst = torch.zeros_like(court_reset)
                        r0_t = extractor.build_raw_115(0, z_rst)
                        r1_t = extractor.build_raw_115(1, z_rst)
                        _, _, ft_t, pr_t = _extract_learner_inputs(r0_t, r1_t, z_rst)
                        _, ht_n, _ = student.step_features(ft_t, learner_h, z_rst)
                        vt_n = critic(student.obs_norm(ft_t), student.gru_ln(ht_n), pr_t)
                        rew = torch.where(match_tout, rew + args_cli.gamma * vt_n, rew)

                    buf_rewards[step] = rew

                    # Reset finished Multi-Ball & Match courts
                    mb_done_ids = mb_need_reset.nonzero(as_tuple=False).squeeze(-1)
                    if len(mb_done_ids) > 0:
                        mb_ep += len(mb_done_ids)
                        mb_fl += int(court_fell[mb_done_ids, 0].sum().item())
                        _reset_multiball(mb_done_ids)
                        court_fell[mb_done_ids] = False
                        court_min_rk_dist[mb_done_ids] = 9.9
                        sh_teleported[mb_done_ids] = True

                    if bool(match_done.any()):
                        m_done_ids = match_done.nonzero(as_tuple=False).squeeze(-1)
                        base._reset_idx(m_done_ids)
                        _maybe_wide_serve_spawn(m_done_ids)
                        court_fell[m_done_ids] = False
                        court_min_rk_dist[m_done_ids] = 9.9
                        match_rec_timer[m_done_ids] = 0
                        learner_side[m_done_ids] = torch.randint(0, 2, (len(m_done_ids),), device=dev, dtype=torch.long)
                        if n_hist > 0:
                            in_h = (m_done_ids >= c_self_end) & (m_done_ids < c_hist_end)
                            if bool(in_h.any()):
                                hist_assign[m_done_ids[in_h] - c_self_end] = _sample_hist_slots(int(in_h.sum().item()))
                        if n_coach > 0:
                            in_c = (m_done_ids >= c_v2_end) & (m_done_ids < c_coach_end)
                            if bool(in_c.any()):
                                cloc = m_done_ids[in_c] - c_v2_end
                                coach_plan_valid[cloc] = False
                                coach_last_target_xy[cloc, 0] = 3.5
                                coach_last_target_xy[cloc, 1] = 0.0
                        sh_teleported |= match_done

                    base.scene.write_data_to_sim()
                    if bool(sh_teleported.any()):
                        base.sim.forward()
                        tele_ids = sh_teleported.nonzero(as_tuple=False).squeeze(-1)
                        base.prev_shuttle_pos_w[tele_ids] = base._shuttle.data.root_pos_w[tele_ids]
                        base.curr_shuttle_pos_w[tele_ids] = base._shuttle.data.root_pos_w[tele_ids]

                    court_reset = done_mask.clone()

                # Bootstrap final value & compute GAE
                r0_e = extractor.build_raw_115(0, court_reset)
                r1_e = extractor.build_raw_115(1, court_reset)
                _, _, f_e, p_e = _extract_learner_inputs(r0_e, r1_e, court_reset)
                h_e_in = torch.where(court_reset.unsqueeze(-1), torch.zeros_like(learner_h), learner_h)
                _, h_e_n, _ = student.step_features(f_e, h_e_in, court_reset)
                next_val = critic(student.obs_norm(f_e), student.gru_ln(h_e_n), p_e)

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

            # Reshape into (c_len, n_seqs, ...)
            n_seqs = n_chunks_per_court * n_courts

            def _chunkify(x: torch.Tensor) -> torch.Tensor:
                rest = x.shape[2:]
                return x.view(n_chunks_per_court, c_len, n_courts, *rest).permute(1, 0, 2, *range(3, 3 + len(rest))).reshape(c_len, n_seqs, *rest)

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

            # =================================================================
            # RECURRENT PPO + PRIVILEGED CRITIC UPDATE (BF16 TENSOR CORES)
            # =================================================================
            student.train()
            critic.train()
            pi_sum = vf_sum = kl_sum = n_upd = n_act = n_kl = 0
            early_stop = False
            mb = min(args_cli.minibatch_seqs, n_seqs)
            need_aux = args_cli.aux_ballistic_coef > 0.0

            for _ep in range(args_cli.epochs):
                if early_stop:
                    break
                ep_kl = 0.0
                ep_kl_n = 0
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

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args_cli.bf16)):
                        mu_mb_b, h_norms_mb_b, _, aux_mb_b = student.forward_sequence(f_mb, h0_mb, r_mb, return_aux=need_aux)
                        x_norm_mb = student.obs_norm(f_mb).detach()
                        v_pred_b = critic(x_norm_mb, h_norms_mb_b.detach(), p_mb)

                    v_pred = v_pred_b.float()
                    v_clip = old_v_mb + (v_pred - old_v_mb).clamp(-0.2, 0.2)
                    vf_loss = 0.5 * torch.maximum((v_pred - ret_mb).square(), (v_clip - ret_mb).square()).mean()
                    critic_opt.zero_grad(set_to_none=True)
                    vf_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    critic_opt.step()

                    if not in_warmup:
                        mu_mb = mu_mb_b.float()
                        std_mb = _get_std()
                        std_act = std_mb[active_idx_t]
                        mu_act = mu_mb[..., active_idx_t]
                        old_mu_act = old_mu_mb[..., active_idx_t]
                        a_act = a_mb[..., active_idx_t]

                        new_lp = _gaussian_log_prob(a_act, mu_act, std_act)
                        ratio = torch.exp((new_lp - old_lp_mb).clamp(-10.0, 10.0))

                        with torch.no_grad():
                            kl_val = float(
                                (
                                    torch.log(std_act / old_std_active.clamp_min(1e-6))
                                    + (old_std_active.square() + (old_mu_act - mu_act).square()) / (2.0 * std_act.square().clamp_min(1e-8))
                                    - 0.5
                                )
                                .sum(dim=-1)
                                .mean()
                                .item()
                            )
                        if n_act > 0 and kl_val > args_cli.target_kl * 2.5:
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

                        diff_sq = (mu_mb - ref_mb).square()
                        leg_kl = (0.5 * diff_sq[..., leg_idx_t] / std_mb[leg_idx_t].detach().square().clamp_min(1e-6)).sum(dim=-1).mean()
                        up_kl = (0.5 * diff_sq[..., upper_idx_t] / std_mb[upper_idx_t].detach().square().clamp_min(1e-6)).sum(dim=-1).mean()
                        head_mse = diff_sq[..., head_idx_t].sum(dim=-1).mean()
                        total_pi = pi_loss + kl_leg * leg_kl + kl_upper * up_kl + args_cli.head_anchor_coef * head_mse - args_cli.entropy_coef * ent

                        if need_aux and aux_mb_b is not None:
                            loss_aux, _ = _ballistic_aux_loss(aux_mb_b.float(), p_mb)
                            total_pi = total_pi + args_cli.aux_ballistic_coef * loss_aux

                        actor_opt.zero_grad(set_to_none=True)
                        if aux_opt is not None:
                            aux_opt.zero_grad(set_to_none=True)
                        total_pi.backward()
                        torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
                        actor_opt.step()
                        if aux_opt is not None:
                            torch.nn.utils.clip_grad_norm_(student.aux_head.parameters(), 1.0)
                            aux_opt.step()

                        pi_sum += float(pi_loss.item())
                        if n_act > 0:
                            kl_sum += kl_val
                            ep_kl += kl_val
                            ep_kl_n += 1
                            n_kl += 1
                        n_act += 1
                    vf_sum += float(vf_loss.item())
                    n_upd += 1

                if (not in_warmup) and (not early_stop) and ep_kl_n > 0:
                    ep_kl_m = ep_kl / ep_kl_n
                    if ep_kl_m > args_cli.target_kl * 1.5:
                        lr_act_now = max(args_cli.lr_actor_min, lr_act_now / 1.4)
                    elif ep_kl_m < args_cli.target_kl * 0.5:
                        lr_act_now = min(args_cli.lr_actor_max, lr_act_now * 1.25)
                    for pg in actor_opt.param_groups:
                        pg["lr"] = lr_act_now

            self_opp_actor = _clone_frozen_actor(student, dev)
            if (not in_warmup) and ((it + 1) % args_cli.snapshot_interval == 0):
                hist_snapshots.append(_clone_frozen_actor(student, dev))
                hist_win_ema.append(0.5)
                if len(hist_snapshots) > args_cli.max_hist_pool:
                    # Keep index 0 (V9_DAgger anchor) + most recent/hardest
                    hist_snapshots.pop(1)
                    hist_win_ema.pop(1)

            alpha = 1.0 if not ema_init else 0.15
            if mb_s1_tot > 0:
                ema_mb_cln = (1 - alpha) * ema_mb_cln + alpha * (mb_s1_ok / mb_s1_tot)
            if mb_s2_tot > 0:
                ema_mb_s2 = (1 - alpha) * ema_mb_s2 + alpha * (mb_s2_ok / mb_s2_tot)
            if mb_oob_tot > 0:
                ema_mb_lg = (1 - alpha) * ema_mb_lg + alpha * (mb_oob_ok / mb_oob_tot)
            if mb_ep > 0:
                ema_mb_fall = (1 - alpha) * ema_mb_fall + alpha * (mb_fl / mb_ep)
            if t_v2 > 0:
                ema_win_v2 = (1 - alpha) * ema_win_v2 + alpha * (w_v2 / t_v2)
            if t_v8 > 0:
                ema_win_v8 = (1 - alpha) * ema_win_v8 + alpha * (w_v8 / t_v8)
            if t_co > 0:
                ema_win_coach = (1 - alpha) * ema_win_coach + alpha * (w_co / t_co)
            if t_self > 0:
                ema_win_self = (1 - alpha) * ema_win_self + alpha * (w_self / t_self)
            if m_ep > 0:
                ema_match_fall = (1 - alpha) * ema_match_fall + alpha * (m_fl / m_ep)
                ema_hits = (1 - alpha) * ema_hits + alpha * (m_hits / m_ep)
                ema_init = True

            if it % 10 == 0:
                check_physics(f"iter_{it}")

            dt_it = time.time() - t_it0
            std_now = _get_std()
            metrics = {
                "RL/lr_actor": lr_act_now,
                "RL/vf_loss": vf_sum / max(1, n_upd),
                "RL/kl": kl_sum / max(1, n_kl),
                "RL/std_leg": float(std_now[leg_idx_t].mean().item()),
                "RL/std_upper": float(std_now[upper_idx_t].mean().item()),
                "MB/s1_clean": ema_mb_cln,
                "MB/s2_clean": ema_mb_s2,
                "MB/oob_letgo": ema_mb_lg,
                "MB/fall": ema_mb_fall,
                "Match/win_v2": ema_win_v2,
                "Match/win_v8": ema_win_v8,
                "Match/win_coach": ema_win_coach,
                "Match/win_self": ema_win_self,
                "Match/fall": ema_match_fall,
                "Match/hits": ema_hits,
                "Perf/iter_sec": dt_it,
            }

            if it % 5 == 0 or it == args_cli.max_iterations - 1:
                el_m = (time.time() - t_wall) / 60.0
                c_lvl = coach_buff.coach_level if coach_buff is not None else 0.0
                kl_now = metrics["RL/kl"]
                mode_s = "WARM" if in_warmup else f"lr={lr_act_now:.1e} kl={kl_now:.4f}"
                print(
                    f"[RL-V9] iter {it:03d}/{args_cli.max_iterations} | {mode_s} | "
                    f"MB: s1={100*ema_mb_cln:.1f}% s2={100*ema_mb_s2:.1f}% lg={100*ema_mb_lg:.1f}% fl={100*ema_mb_fall:.2f}% | "
                    f"Match: V2={100*ema_win_v2:.1f}% V8={100*ema_win_v8:.1f}% Co({c_lvl:.2f})={100*ema_win_coach:.1f}% "
                    f"fl={100*ema_match_fall:.2f}% hits={ema_hits:.2f} | {dt_it:.1f}s ({el_m:.1f}m)",
                    flush=True,
                )

            if (it + 1) % args_cli.save_interval == 0 or it == args_cli.max_iterations - 1:
                ck_p = log_dir / f"model_{it}.pt"
                _save_ckpt(ck_p, student, critic, ref_actor, actor_opt, critic_opt, it, metrics, coach_buff)
                if args_cli.export_interval > 0 and ((it + 1) % args_cli.export_interval == 0):
                    sub_e = export_dir / f"iter_{it}"
                    export_checkpoint_to_dir(ck_p, sub_e, stage_label=f"v9_dualtrack_iter{it}", write_zip=False)
                    print(f"[RL-V9] Live exported -> {sub_e / 'policy.pt'}", flush=True)

            if not in_warmup:
                sc = (
                    0.30 * ema_mb_cln
                    + 0.20 * ema_mb_s2
                    + 0.25 * ema_win_v8
                    + 0.20 * ema_win_v2
                    + 0.05 * ema_mb_lg
                    - 1.5 * ema_mb_fall
                    - 1.5 * ema_match_fall
                )
                if sc > best_score:
                    best_score = sc
                    _save_ckpt(log_dir / "model_best.pt", student, critic, ref_actor, actor_opt, critic_opt, it, metrics, coach_buff)

        check_physics("final")
        final_p = log_dir / "model_final.pt"
        _save_ckpt(final_p, student, critic, ref_actor, actor_opt, critic_opt, args_cli.max_iterations - 1, metrics, coach_buff)
        chosen = (log_dir / "model_best.pt") if (log_dir / "model_best.pt").is_file() else final_p
        meta = export_checkpoint_to_dir(chosen, export_dir, stage_label="v9_dualtrack_final", write_zip=False)
        (log_dir / "phase2_summary.json").write_text(
            json.dumps({"chosen_checkpoint": str(chosen), "final_metrics": metrics, "export": meta}, indent=2),
            encoding="utf-8",
        )
        print(f"[RL-V9] DONE! Exported pure GRU -> {export_dir / 'policy.pt'}", flush=True)
    finally:
        raw_env.close()
        log_reader.close()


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
