"""Phase 1 (V9 Reborn): 4,096-Court Multi-Ball Fundamentals + Match Online DAgger v2.

Fixes the root cause identified by the 10-generation longitudinal degradation audit:
V3_DAgger224 lost 72% of V2 Teacher's fundamentals at Step 0 (before any PPO) because
pure match-only DAgger starved the single GRU of deep high clears, wide stretches,
body jams, cold-start variety, extreme opponent positions, OOB backward braking, and
active post-hit center recovery.

Arena split (4,096 real 1 ms x 20 PhysX courts):
  - 50.0% (2,048 courts): Multi-Ball Fundamentals & 2-3 Shot Recovery Arena
      * Pre-solved, RK4-verified GPU feed bank across 15 zones, deep high clears,
        wide FH/BH stretches, tight net drops, body jams/drives/smashes, and OOB/net let-go.
      * Randomized robot starts (pos, yaw, velocity perturbation) + randomized warmup
        delays (including 25% exact cold-start w=0) -> kills GRU cold-warm gap.
      * Randomized extreme opponent positions + anti-opponent teacher targeting -> kills Opp-OOD.
      * Chained 2-3 shot opposite-corner sequences with V2TeacherGPU active center recovery
        (override_home_xy=(-3.35, 0.0)) + smart_intercept + target_lead -> exceeds plain V2!
  - 50.0% (2,048 courts): Full-Rally Match Arena (with 30% wide-box serve robustness)
      * 1,024 courts: Both-sides learner self-play (2,048 supervised slots)
      *   512 courts: Learner vs Frozen V2-50Hz teacher (512 supervised slots)
      *   512 courts: Learner vs Frozen V8 (512 supervised slots — exposes student to V8 shot pace)
Total: 5,120 supervised 50 Hz trajectories per sim step!

Exports 100% pure single-GRU TorchScript policy.pt (869,911 params, zero RK4/aux head/rule gates).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

torch.set_num_threads(12)

from isaaclab.app import AppLauncher

REPO = Path(__file__).resolve().parents[2]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="T1-Be2eV2-SelfPlay-v0")
parser.add_argument("--num_envs", type=int, default=8192)
parser.add_argument("--num_threads", type=int, default=6, help="PyTorch intra-op CPU threads (keep total <= 20 cores).")
parser.add_argument("--frac_multiball", type=float, default=0.50, help="Fraction of courts running multi-ball drills.")
parser.add_argument("--seed", type=int, default=20261209)
parser.add_argument("--max_iterations", type=int, default=200)
parser.add_argument("--chunk_len", type=int, default=32, help="BPTT rollout chunk length in 50 Hz steps.")
parser.add_argument("--epochs", type=int, default=4)
parser.add_argument("--minibatch_seqs", type=int, default=2048)
parser.add_argument("--bf16", action="store_true", default=True, help="Use BF16 Tensor Core autocast for BPTT updates.")
parser.add_argument("--no_bf16", action="store_false", dest="bf16")
parser.add_argument("--export_interval", type=int, default=50, help="Auto-export TorchScript policy every N iters.")
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--lr_min", type=float, default=8e-5)
parser.add_argument("--weight_decay", type=float, default=1e-4)
parser.add_argument("--hidden_dim", type=int, default=256)
parser.add_argument("--beta_warmup_iters", type=int, default=6, help="Pure teacher control iters.")
parser.add_argument("--beta_decay_end_iter", type=int, default=40, help="Iter when beta reaches 0.0.")
parser.add_argument("--norm_freeze_iter", type=int, default=28, help="Freeze RunningMeanStd after this iter.")
parser.add_argument("--strike_weight", type=float, default=2.0, help="Extra action-loss weight during active strikes.")
parser.add_argument("--recovery_weight", type=float, default=1.6, help="Extra action-loss weight during post-hit recovery.")
parser.add_argument("--oob_weight", type=float, default=1.5, help="Extra action-loss weight during OOB let-go braking.")
parser.add_argument("--aux_hit_weight", type=float, default=0.5)
parser.add_argument("--aux_phys_weight", type=float, default=0.5)
parser.add_argument("--aux_tac_weight", type=float, default=0.35)
parser.add_argument("--wide_serve_prob", type=float, default=0.30, help="Wide service-box probability on match courts.")
parser.add_argument("--save_interval", type=int, default=25)
parser.add_argument("--log_dir", default=str(REPO / "logs/be2e_v3/v9_dagger_multiball"))
parser.add_argument("--export_dir", default=str(REPO / "outputs/export_v3/v9_dagger_multiball"))
parser.add_argument(
    "--v8_checkpoint",
    default=str(REPO / "outputs/submissions/ready_to_submit/v8_be2e_v3_iter1559/policy.pt"),
)
parser.add_argument("--resume", default=None, help="Optional checkpoint to resume from.")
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
from badmintonlab_game.be2e import ball_state as BS  # noqa: E402
from badmintonlab_game.be2e.ball_feeder import solve_launch  # noqa: E402
from badmintonlab_game.be2e_v2.ballistic_solver import solve_shuttle_decision  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import (  # noqa: E402
    Q_READY_DICT,
    READY_PITCH_RAD,
    READY_ROOT_Z,
    ordered_joint_tensor,
)
from badmintonlab_game.be2e_v3 import (  # noqa: E402
    AUX_TARGET_DIM,
    E2E_ACTION_DIM,
    E2E_FEAT_DIM,
    V3EndToEndGRUCore,
    preprocess_raw_115_to_140,
)
from badmintonlab_game.be2e_v3.multiball_arena import MultiBallFeedBank  # noqa: E402
from badmintonlab_game.be2e_v3.rewards import outgoing_shot_quality_reward  # noqa: E402
from badmintonlab_game.be2e_v3.v2_teacher_gpu import (  # noqa: E402
    CourtRawObsExtractor,
    V2TeacherGPU,
)
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from export_v3 import export_checkpoint_to_dir  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _beta_at_iter(it: int, warmup: int, decay_end: int) -> float:
    if it < warmup:
        return 1.0
    if it >= decay_end:
        return 0.0
    span = max(1, decay_end - warmup)
    return max(0.0, 1.0 - float(it - warmup) / float(span))


def _cosine_lr(it: int, max_iters: int, lr_max: float, lr_min: float) -> float:
    frac = min(1.0, max(0.0, float(it) / float(max(1, max_iters - 1))))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))


def _save_ckpt(
    path: Path,
    student: V3EndToEndGRUCore,
    opt: torch.optim.Optimizer,
    iteration: int,
    metrics: dict,
) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "format": "be2e_v3_dagger_ckpt",
            "version": "v9_multiball_dagger_v2",
            "iteration": int(iteration),
            "hidden_dim": int(student.hidden_dim),
            "student_state_dict": student.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "metrics": metrics,
        },
        tmp,
    )
    os.replace(tmp, path)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, _agent_cfg):
    torch.manual_seed(args_cli.seed)
    n_courts = int(args_cli.num_envs)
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
    #   [0, n_mb)                 : Multi-Ball Fundamentals & 2-3 Shot Recovery (learner = side 0)
    #   [n_mb, c_self_end)        : Match Both-Sides Learner Self-Play (2 slots/court)
    #   [c_self_end, c_v2_end)    : Match Learner vs Frozen V2-50Hz
    #   [c_v2_end, n_courts)      : Match Learner vs Frozen V8
    n_mb = int(round(n_courts * float(args_cli.frac_multiball)))
    n_match = n_courts - n_mb
    n_self = n_match // 2
    n_vs_v2 = n_match // 4
    n_vs_v8 = n_match - n_self - n_vs_v2

    c_mb_end = n_mb
    c_self_end = c_mb_end + n_self
    c_v2_end = c_self_end + n_vs_v2
    n_learner_slots = n_mb + 2 * n_self + n_vs_v2 + n_vs_v8
    n_teacher_slots = n_learner_slots + n_vs_v2

    print(
        f"[DAgger-V9] courts={n_courts} (multiball={n_mb}, self={n_self}, vs_v2={n_vs_v2}, vs_v8={n_vs_v8}) "
        f"-> learner_slots={n_learner_slots}, teacher_slots={n_teacher_slots}, T={args_cli.chunk_len}",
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

        extractor = CourtRawObsExtractor(base)
        teacher = V2TeacherGPU.from_default_v2(n_teacher_slots, dev, base._robots[0], repo_root=str(REPO))
        v8_policy = torch.jit.load(args_cli.v8_checkpoint, map_location=dev).eval()
        feed_bank = MultiBallFeedBank(dev, seed=args_cli.seed)

        student = V3EndToEndGRUCore(
            feat_dim=E2E_FEAT_DIM,
            hidden_dim=args_cli.hidden_dim,
            action_dim=E2E_ACTION_DIM,
            aux_dim=AUX_TARGET_DIM,
        ).to(dev)
        optimizer = torch.optim.AdamW(student.parameters(), lr=args_cli.lr, weight_decay=args_cli.weight_decay)

        start_iter = 0
        best_score = -1e9
        if args_cli.resume and os.path.isfile(args_cli.resume):
            ck = torch.load(args_cli.resume, map_location=dev, weights_only=False)
            student.load_state_dict(ck["student_state_dict"], strict=True)
            if "optimizer_state_dict" in ck:
                optimizer.load_state_dict(ck["optimizer_state_dict"])
            start_iter = int(ck.get("iteration", 0)) + 1
            print(f"[DAgger-V9] Resumed from {args_cli.resume} at iter {start_iter}", flush=True)

        # Court index tensors
        mb_courts = torch.arange(0, c_mb_end, dtype=torch.long, device=dev)
        v2_courts = torch.arange(c_self_end, c_v2_end, dtype=torch.long, device=dev)
        v8_courts = torch.arange(c_v2_end, n_courts, dtype=torch.long, device=dev)
        learner_side_v2 = torch.randint(0, 2, (n_vs_v2,), device=dev, dtype=torch.long)
        learner_side_v8 = torch.randint(0, 2, (n_vs_v8,), device=dev, dtype=torch.long)

        # Multi-ball state machine (per court in 0..n_mb-1)
        # phase: 0 = warmup wait, 1 = shuttle incoming, 2 = post-hit active center recovery window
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
        mb_use_tac_aim = torch.zeros(n_mb, dtype=torch.bool, device=dev)
        mb_tac_tgt = torch.zeros((n_mb, 2), device=dev)
        mb_tac_arc = torch.zeros(n_mb, device=dev)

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

        def _compute_anti_opp_target(ox: torch.Tensor, oy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            k = ox.shape[0]
            rand_sign = torch.where(torch.rand(k, device=dev) < 0.5, 1.0, -1.0)
            ty_away = torch.where(oy < -0.40, 1.65, torch.where(oy > 0.40, -1.65, 1.45 * rand_sign))
            ty = (ty_away + (torch.rand(k, device=dev) * 0.70 - 0.35)).clamp(-2.25, 2.25)
            near_net = ox < 2.60
            deep_opp = ox > 4.60
            tx_mid = 4.20 + 1.60 * torch.rand(k, device=dev)
            tx = torch.where(
                near_net,
                5.35 + 0.75 * torch.rand(k, device=dev),
                torch.where(deep_opp, 1.65 + 0.65 * torch.rand(k, device=dev), tx_mid),
            )
            arc = torch.where(
                near_net,
                torch.full((k,), 0.55, device=dev),
                torch.where(deep_opp, torch.full((k,), -0.50, device=dev), torch.rand(k, device=dev) * 0.6 - 0.3),
            )
            return torch.stack((tx, ty), dim=-1), arc

        def _reset_multiball(local_ids: torch.Tensor) -> None:
            k = len(local_ids)
            if k == 0:
                return
            base._reset_idx(local_ids)
            # Sample Shot 1 from verified bank
            sp, sv, sl, is_oob = feed_bank.sample_shot1(k)
            mb_feed_pos[local_ids] = sp
            mb_feed_vel[local_ids] = sv
            mb_land_xy[local_ids] = sl
            mb_is_oob[local_ids] = is_oob
            mb_shot_idx[local_ids] = 1
            mb_max_shots[local_ids] = torch.where(
                is_oob,
                torch.ones(k, dtype=torch.long, device=dev),
                torch.randint(2, 4, (k,), device=dev, dtype=torch.long),  # 2 or 3 chained shots!
            )
            mb_flight_steps[local_ids] = 0

            # Randomize learner start (30% canonical center, 70% wide court + yaw + 30% velocity perturbation)
            centered = torch.rand(k, device=dev) < 0.30
            r0x = torch.where(centered, torch.full((k,), -3.35, device=dev), -4.55 + 2.45 * torch.rand(k, device=dev))
            r0y = torch.where(centered, torch.zeros(k, device=dev), -1.35 + 2.70 * torch.rand(k, device=dev))
            r0yaw = torch.where(centered, torch.zeros(k, device=dev), -0.35 + 0.70 * torch.rand(k, device=dev))
            pert = torch.rand(k, device=dev) < 0.30
            r0vx = torch.where(pert, -0.45 + 0.90 * torch.rand(k, device=dev), torch.zeros(k, device=dev))
            r0vy = torch.where(pert, -0.45 + 0.90 * torch.rand(k, device=dev), torch.zeros(k, device=dev))
            _set_robot(0, local_ids, r0x, r0y, r0yaw, r0vx, r0vy)

            # Randomize opponent across ENTIRE opponent court (kills Opp-OOD!)
            ox = 1.15 + 4.95 * torch.rand(k, device=dev)
            oy = -2.30 + 4.60 * torch.rand(k, device=dev)
            oyaw = math.pi + (-0.35 + 0.70 * torch.rand(k, device=dev))
            mb_opp_x[local_ids] = ox
            mb_opp_y[local_ids] = oy
            mb_opp_yaw[local_ids] = oyaw
            _set_robot(1, local_ids, ox, oy, oyaw)

            tgt, arc = _compute_anti_opp_target(ox, oy)
            mb_use_tac_aim[local_ids] = torch.rand(k, device=dev) < 0.65
            mb_tac_tgt[local_ids] = tgt
            mb_tac_arc[local_ids] = arc

            # Warmup delay: 25% exact Cold-Start (0 steps), 75% random [5..38] steps!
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

        # Initial environment reset
        raw_env.reset()
        _reset_multiball(mb_courts)
        base.scene.write_data_to_sim()
        base.sim.forward()
        base.prev_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
        base.curr_shuttle_pos_w.copy_(base._shuttle.data.root_pos_w)
        check_physics("init")

        # Teacher override buffers (constant home_xy = (-3.35, 0.0)!)
        home_center = torch.tensor((-3.35, 0.0), device=dev).unsqueeze(0).expand(n_teacher_slots, -1).contiguous()
        ov_home_mask = torch.zeros(n_teacher_slots, dtype=torch.bool, device=dev)
        ov_home_mask[:n_mb] = True  # 100% of Multi-Ball learner slots get active center recovery!
        ov_home_mask[n_mb:n_learner_slots] = True  # All match learner slots also learn active center recovery!
        smart_mask = torch.zeros(n_teacher_slots, dtype=torch.bool, device=dev)
        smart_mask[:n_mb] = True
        smart_mask[n_mb : n_mb + n_self] = True  # 50% of match slots + 100% multiball use adaptive intercept!
        lead_mask = torch.zeros(n_teacher_slots, dtype=torch.bool, device=dev)
        lead_mask[:n_mb] = True

        court_reset_flags = torch.ones(n_courts, dtype=torch.bool, device=dev)
        student_h = torch.zeros((n_learner_slots, args_cli.hidden_dim), device=dev)
        student_last_a = torch.zeros((n_learner_slots, E2E_ACTION_DIM), device=dev)
        use_teacher_ctrl = torch.ones(n_learner_slots, dtype=torch.bool, device=dev)
        court_fell = torch.zeros((n_courts, 2), dtype=torch.bool, device=dev)

        # Pre-allocate GPU rollout buffers
        t_len = int(args_cli.chunk_len)
        buf_feats = torch.empty((t_len, n_learner_slots, E2E_FEAT_DIM), device=dev)
        buf_resets = torch.empty((t_len, n_learner_slots), dtype=torch.bool, device=dev)
        buf_a_teach = torch.empty((t_len, n_learner_slots, E2E_ACTION_DIM), device=dev)
        buf_aux = torch.empty((t_len, n_learner_slots, AUX_TARGET_DIM), device=dev)
        buf_should_hit = torch.empty((t_len, n_learner_slots), dtype=torch.bool, device=dev)
        buf_incoming = torch.empty((t_len, n_learner_slots), dtype=torch.bool, device=dev)
        buf_weight = torch.empty((t_len, n_learner_slots), device=dev)

        # Rolling EMA stats
        ema_win_v2 = 0.5
        ema_win_v8 = 0.3
        ema_mb_clean = 0.3
        ema_mb_oob_lg = 0.8
        ema_mb_fall = 0.05
        ema_match_fall = 0.02
        ema_srv_legal = 0.98
        ema_hits = 4.0

        t_wall_start = time.time()
        for it in range(start_iter, args_cli.max_iterations):
            t_iter0 = time.time()
            beta = _beta_at_iter(it, args_cli.beta_warmup_iters, args_cli.beta_decay_end_iter)
            lr_now = _cosine_lr(it, args_cli.max_iterations, args_cli.lr, args_cli.lr_min)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            if beta == 0.0:
                use_teacher_ctrl.fill_(False)

            student.eval()
            h_chunk_init = student_h.clone()

            v2_wins = v2_tot = v8_wins = v8_tot = 0
            mb_leg_ok = mb_leg_tot = mb_oob_ok = mb_oob_tot = mb_fall_cnt = mb_ep_tot = 0
            match_rallies = match_falls = srv_tot = srv_leg = 0
            match_hits_sum = 0.0

            with torch.no_grad():
                for step in range(t_len):
                    raw0 = extractor.build_raw_115(0, court_reset_flags)
                    raw1 = extractor.build_raw_115(1, court_reset_flags)
                    raw_both = torch.stack((raw0, raw1), dim=1)  # (C, 2, 115)

                    # Gather 5,120 learner raw obs + 512 V2-opponent raw obs
                    l_raw_mb = raw0[:c_mb_end]
                    l_raw_self0 = raw0[c_mb_end:c_self_end]
                    l_raw_self1 = raw1[c_mb_end:c_self_end]
                    l_raw_v2 = raw_both[v2_courts, learner_side_v2]
                    l_raw_v8 = raw_both[v8_courts, learner_side_v8]
                    learner_raw = torch.cat((l_raw_mb, l_raw_self0, l_raw_self1, l_raw_v2, l_raw_v8), dim=0)
                    opp_raw_v2 = raw_both[v2_courts, 1 - learner_side_v2]
                    opp_raw_v8 = raw_both[v8_courts, 1 - learner_side_v8]

                    teacher_raw = torch.cat((learner_raw, opp_raw_v2), dim=0)
                    # Build tactical anti-opponent overrides for selected Multi-Ball slots (65%)
                    # AND active center recovery (-3.35, 0.0) across ALL learner slots!
                    ov_tac_mask = torch.zeros(n_teacher_slots, dtype=torch.bool, device=dev)
                    ov_tac_mask[:n_mb] = mb_use_tac_aim
                    ov_tgt_all = torch.zeros((n_teacher_slots, 2), device=dev)
                    ov_arc_all = torch.zeros(n_teacher_slots, device=dev)
                    ov_tgt_all[:n_mb] = mb_tac_tgt
                    ov_arc_all[:n_mb] = mb_tac_arc
                    t_act_all, t_aux_all, t_info_all = teacher.step_raw_115(
                        teacher_raw,
                        override_target_xy=ov_tgt_all,
                        override_arc=ov_arc_all,
                        override_mask=ov_tac_mask,
                        override_home_xy=home_center,
                        override_home_mask=ov_home_mask,
                        smart_intercept_mask=smart_mask,
                        target_lead_mask=lead_mask,
                    )

                    a_teacher = t_act_all[:n_learner_slots]
                    a_opp_v2 = t_act_all[n_learner_slots:]
                    aux_t = t_aux_all[:n_learner_slots]
                    sh_t = t_info_all["should_hit"][:n_learner_slots]
                    inc_t = t_info_all["incoming"][:n_learner_slots] | t_info_all["is_serve"][:n_learner_slots]

                    slot_reset = torch.cat(
                        (
                            court_reset_flags[:c_mb_end],
                            court_reset_flags[c_mb_end:c_self_end],
                            court_reset_flags[c_mb_end:c_self_end],
                            court_reset_flags[v2_courts],
                            court_reset_flags[v8_courts],
                        ),
                        dim=0,
                    )
                    if bool(slot_reset.any()):
                        student_last_a = torch.where(
                            slot_reset.unsqueeze(-1), torch.zeros_like(student_last_a), student_last_a
                        )
                        student_h = torch.where(slot_reset.unsqueeze(-1), torch.zeros_like(student_h), student_h)
                        if beta > 0.0:
                            draw = torch.rand(n_learner_slots, device=dev) < beta
                            use_teacher_ctrl = torch.where(slot_reset, draw, use_teacher_ctrl)
                        else:
                            use_teacher_ctrl.fill_(False)

                    feats, _ = preprocess_raw_115_to_140(learner_raw, student_last_a)
                    if it < args_cli.norm_freeze_iter:
                        student.obs_norm.update(feats)

                    a_student, h_next, _ = student.step_features(feats, student_h, slot_reset)
                    a_exec = torch.where(use_teacher_ctrl.unsqueeze(-1), a_teacher, a_student)

                    # Compute per-slot supervision weights (prioritize strikes, post-hit recovery, OOB braking)
                    w_slot = torch.where(sh_t, float(args_cli.strike_weight), 1.0)
                    mb_rec_mask = mb_phase == 2
                    mb_oob_mask = (mb_phase == 1) & mb_is_oob
                    w_slot[:n_mb] = torch.where(
                        mb_rec_mask,
                        torch.full((n_mb,), float(args_cli.recovery_weight), device=dev),
                        torch.where(
                            mb_oob_mask,
                            torch.full((n_mb,), float(args_cli.oob_weight), device=dev),
                            w_slot[:n_mb],
                        ),
                    )

                    buf_feats[step] = feats
                    buf_resets[step] = slot_reset
                    buf_a_teach[step] = a_teacher
                    buf_aux[step] = aux_t
                    buf_should_hit[step] = sh_t
                    buf_incoming[step] = inc_t
                    buf_weight[step] = w_slot

                    student_h = h_next.detach()
                    student_last_a = a_exec.detach()

                    # V8 opponent inference on vs_v8 courts
                    with torch.inference_mode():
                        a_opp_v8 = v8_policy(opp_raw_v8).to(device=dev, dtype=torch.float32)

                    # Scatter actions into (n_courts, 2, 23)
                    act_both = torch.empty((n_courts, 2, E2E_ACTION_DIM), device=dev)
                    act_both[:c_mb_end, 0] = a_exec[:n_mb]
                    act_both[:c_mb_end, 1] = z23_mb
                    o1 = n_mb
                    act_both[c_mb_end:c_self_end, 0] = a_exec[o1 : o1 + n_self]
                    act_both[c_mb_end:c_self_end, 1] = a_exec[o1 + n_self : o1 + 2 * n_self]
                    o2 = o1 + 2 * n_self
                    act_both[v2_courts, learner_side_v2] = a_exec[o2 : o2 + n_vs_v2]
                    act_both[v2_courts, 1 - learner_side_v2] = a_opp_v2
                    o3 = o2 + n_vs_v2
                    act_both[v8_courts, learner_side_v8] = a_exec[o3:]
                    act_both[v8_courts, 1 - learner_side_v8] = a_opp_v8

                    _, _, terminated, truncated, _ = raw_env.step(torch.cat((act_both[:, 0], act_both[:, 1]), dim=-1))

                    # Track falls on all courts
                    for s in (0, 1):
                        rd = base._robots[s].data
                        h_rel = rd.root_pos_w[:, 2] - origins[:, 2]
                        tilt = torch.acos((-rd.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
                        court_fell[:, s] |= (h_rel < 0.45) | (tilt > 1.25)

                    # =========================================================
                    # MULTI-BALL STATE MACHINE UPDATE (courts 0..n_mb-1)
                    # =========================================================
                    # Hold stationary randomized opponent on Side 1 of all Multi-Ball courts
                    _set_robot(1, mb_courts, mb_opp_x, mb_opp_y, mb_opp_yaw)
                    mb_need_reset = truncated[:n_mb].clone()
                    sh_teleported = torch.zeros(n_courts, dtype=torch.bool, device=dev)
                    sim_dirty = True

                    # Snapshot phases before transitions so each phase advances cleanly once per step
                    p0 = mb_phase == 0
                    p1 = mb_phase == 1
                    p2 = mb_phase == 2

                    # Phase 0: Warmup wait — hold shuttle parked, count down, then launch!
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
                            sh_teleported[ids] = True
                            mb_phase[ids] = 1
                            mb_flight_steps[ids] = 0

                    # Phase 1: Incoming shuttle — detect hit, OOB let-go, or end
                    if bool(p1.any()):
                        mb_flight_steps[p1] += 1
                        p1_hit = p1 & base.just_hit[:n_mb, 0]
                        if bool(p1_hit.any()):
                            ids = p1_hit.nonzero(as_tuple=False).squeeze(-1)
                            sp = (base._shuttle.data.root_pos_w[ids] - origins[ids]).clone()
                            sv = base._shuttle.data.root_lin_vel_w[ids].clone()
                            _, q = outgoing_shot_quality_reward(sp, sv)
                            clean_hit = q["clean_legal"] & q["landed"] & (~mb_is_oob[ids])
                            # Tally pure-student MB metrics
                            stu_m = ~use_teacher_ctrl[ids]
                            leg_m = stu_m & (~mb_is_oob[ids])
                            oob_m = stu_m & mb_is_oob[ids]
                            if bool(leg_m.any()):
                                mb_leg_tot += int(leg_m.sum().item())
                                mb_leg_ok += int((clean_hit & leg_m).sum().item())
                            if bool(oob_m.any()):
                                # Student wrongly chased an OOB ball!
                                mb_oob_tot += int(oob_m.sum().item())

                            can_chain = clean_hit & (mb_shot_idx[ids] < mb_max_shots[ids])
                            if bool(can_chain.any()):
                                c_ids = ids[can_chain]
                                mb_phase[c_ids] = 2
                                mb_timer[c_ids] = torch.randint(22, 33, (len(c_ids),), device=dev, dtype=torch.long)
                            end_ids = ids[~can_chain]
                            if len(end_ids) > 0:
                                mb_need_reset[end_ids] = True

                        p1_res = p1 & (~p1_hit) & (base.rally_resolved[:n_mb] | (mb_flight_steps >= 105))
                        if bool(p1_res.any()):
                            ids = p1_res.nonzero(as_tuple=False).squeeze(-1)
                            stu_m = ~use_teacher_ctrl[ids]
                            leg_m = stu_m & (~mb_is_oob[ids])
                            oob_m = stu_m & mb_is_oob[ids]
                            if bool(leg_m.any()):
                                mb_leg_tot += int(leg_m.sum().item())
                            if bool(oob_m.any()):
                                mb_oob_tot += int(oob_m.sum().item())
                                mb_oob_ok += int(oob_m.sum().item())  # Correctly let OOB go!
                            mb_need_reset[ids] = True

                    # Phase 2: Post-hit active center recovery window -> launch opposite-corner Shot 2/3!
                    if bool(p2.any()):
                        mb_timer[p2] -= 1
                        # If learner fell or double-hit during recovery, reset cleanly
                        p2_bad = p2 & (court_fell[:n_mb, 0] | base.double_hit_fault[:n_mb])
                        if bool(p2_bad.any()):
                            mb_need_reset[p2_bad] = True
                        # Suppress early ground-landing resolution on opponent court during recovery window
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
                            sh_teleported[ids] = True

                    # Reset finished Multi-Ball courts
                    mb_done_ids = mb_need_reset.nonzero(as_tuple=False).squeeze(-1)
                    if len(mb_done_ids) > 0:
                        stu_m = ~use_teacher_ctrl[mb_done_ids]
                        if bool(stu_m.any()):
                            mb_ep_tot += int(stu_m.sum().item())
                            mb_fall_cnt += int(court_fell[mb_done_ids[stu_m], 0].sum().item())
                        _reset_multiball(mb_done_ids)
                        court_fell[mb_done_ids] = False
                        sh_teleported[mb_done_ids] = True

                    # =========================================================
                    # MATCH COURTS UPDATE (courts n_mb..n_courts-1)
                    # =========================================================
                    match_done_mask = torch.zeros(n_courts, dtype=torch.bool, device=dev)
                    match_done_mask[c_mb_end:] = (
                        base.rally_resolved[c_mb_end:] | terminated[c_mb_end:] | truncated[c_mb_end:]
                    )
                    if bool(match_done_mask.any()):
                        done_ids = match_done_mask.nonzero(as_tuple=False).squeeze(-1)
                        loser = base.rally_loser[done_ids]
                        valid = (loser >= 0) & (loser <= 1) & (~truncated[done_ids])
                        winner = 1 - loser
                        hits = base.hit_count[done_ids].sum(dim=-1).float()
                        init_srv = base.initial_hitter[done_ids]
                        srv_leg_f = base.serve_legal[done_ids, init_srv]

                        # Tally vs_v2
                        in_v2 = (done_ids >= c_self_end) & (done_ids < c_v2_end)
                        if bool(in_v2.any()):
                            v2_d = done_ids[in_v2]
                            v2_loc = v2_d - c_self_end
                            stu_ctrl = ~use_teacher_ctrl[n_mb + 2 * n_self + v2_loc]
                            v2_val = valid[in_v2] & stu_ctrl
                            if bool(v2_val.any()):
                                ls = learner_side_v2[v2_loc[v2_val]]
                                v2_wins += int((winner[in_v2][v2_val] == ls).sum().item())
                                v2_tot += int(v2_val.sum().item())
                                match_rallies += int(v2_val.sum().item())
                                match_falls += int(court_fell[v2_d[v2_val], ls].sum().item())
                                match_hits_sum += float(hits[in_v2][v2_val].sum().item())
                                ls_srv = init_srv[in_v2][v2_val] == ls
                                if bool(ls_srv.any()):
                                    srv_tot += int(ls_srv.sum().item())
                                    srv_leg += int(srv_leg_f[in_v2][v2_val][ls_srv].sum().item())

                        # Tally vs_v8
                        in_v8 = done_ids >= c_v2_end
                        if bool(in_v8.any()):
                            v8_d = done_ids[in_v8]
                            v8_loc = v8_d - c_v2_end
                            stu_ctrl = ~use_teacher_ctrl[n_mb + 2 * n_self + n_vs_v2 + v8_loc]
                            v8_val = valid[in_v8] & stu_ctrl
                            if bool(v8_val.any()):
                                ls = learner_side_v8[v8_loc[v8_val]]
                                v8_wins += int((winner[in_v8][v8_val] == ls).sum().item())
                                v8_tot += int(v8_val.sum().item())
                                match_rallies += int(v8_val.sum().item())
                                match_falls += int(court_fell[v8_d[v8_val], ls].sum().item())
                                match_hits_sum += float(hits[in_v8][v8_val].sum().item())
                                ls_srv = init_srv[in_v8][v8_val] == ls
                                if bool(ls_srv.any()):
                                    srv_tot += int(ls_srv.sum().item())
                                    srv_leg += int(srv_leg_f[in_v8][v8_val][ls_srv].sum().item())

                        base._reset_idx(done_ids)
                        _maybe_wide_serve_spawn(done_ids)
                        court_fell[done_ids] = False
                        if bool(in_v2.any()):
                            v2_loc_all = done_ids[in_v2] - c_self_end
                            learner_side_v2[v2_loc_all] = torch.randint(
                                0, 2, (len(v2_loc_all),), device=dev, dtype=torch.long
                            )
                        if bool(in_v8.any()):
                            v8_loc_all = done_ids[in_v8] - c_v2_end
                            learner_side_v8[v8_loc_all] = torch.randint(
                                0, 2, (len(v8_loc_all),), device=dev, dtype=torch.long
                            )

                    if sim_dirty or bool(match_done_mask.any()):
                        sh_teleported |= match_done_mask
                        base.scene.write_data_to_sim()
                        if bool(sh_teleported.any()):
                            base.sim.forward()
                            tele_ids = sh_teleported.nonzero(as_tuple=False).squeeze(-1)
                            base.prev_shuttle_pos_w[tele_ids] = base._shuttle.data.root_pos_w[tele_ids]
                            base.curr_shuttle_pos_w[tele_ids] = base._shuttle.data.root_pos_w[tele_ids]

                    court_reset_flags = match_done_mask.clone()
                    court_reset_flags[:n_mb] = mb_need_reset

            # =================================================================
            # SUPERVISED BPTT UPDATE OVER COLLECTED (T, 5120) CHUNK
            # =================================================================
            student.train()
            loss_act_sum = loss_aux_sum = mae_all_sum = mae_strike_sum = hit_acc_sum = 0.0
            n_updates = 0

            mb_size = min(args_cli.minibatch_seqs, n_learner_slots)
            for _ in range(args_cli.epochs):
                perm = torch.randperm(n_learner_slots, device=dev)
                for start in range(0, n_learner_slots, mb_size):
                    idx = perm[start : start + mb_size]
                    f_mb = buf_feats[:, idx]
                    r_mb = buf_resets[:, idx]
                    a_t_mb = buf_a_teach[:, idx]
                    aux_t_mb = buf_aux[:, idx]
                    sh_mb = buf_should_hit[:, idx]
                    inc_mb = buf_incoming[:, idx]
                    w_mb = buf_weight[:, idx].unsqueeze(-1)
                    h0_mb = h_chunk_init[idx]

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args_cli.bf16)):
                        a_pred, _, _, aux_pred = student.forward_sequence(f_mb, h0_mb, r_mb, return_aux=True)
                        assert aux_pred is not None

                        mse_e = (a_pred.float() - a_t_mb).square()
                        huber_e = F.smooth_l1_loss(a_pred.float(), a_t_mb, beta=0.15, reduction="none")
                        loss_act = ((0.7 * mse_e + 0.3 * huber_e) * w_mb).mean()

                        aux_f = aux_pred.float()
                        # Auxiliary physics & tactical losses on h_t (DROPPED at export!)
                        loss_hit = F.binary_cross_entropy_with_logits(aux_f[..., 3], aux_t_mb[..., 3])
                        inc_f = inc_mb.float().unsqueeze(-1)
                        inc_denom = inc_f.sum().clamp_min(1.0)
                        loss_phys = (
                            F.smooth_l1_loss(aux_f[..., 0:3], aux_t_mb[..., 0:3], beta=0.1, reduction="none") * inc_f
                        ).sum() / (3.0 * inc_denom)
                        sh_f = sh_mb.float().unsqueeze(-1)
                        sh_denom = sh_f.sum().clamp_min(1.0)
                        loss_tac_strike = (
                            F.smooth_l1_loss(aux_f[..., 4:9], aux_t_mb[..., 4:9], beta=0.1, reduction="none") * sh_f
                        ).sum() / (5.0 * sh_denom)
                        # Supervise home_xy (9..10) on ALL frames so GRU internalizes active center recovery!
                        loss_tac_home = F.smooth_l1_loss(aux_f[..., 9:11], aux_t_mb[..., 9:11], beta=0.1)
                        loss_aux = (
                            args_cli.aux_hit_weight * loss_hit
                            + args_cli.aux_phys_weight * loss_phys
                            + args_cli.aux_tac_weight * (0.7 * loss_tac_strike + 0.3 * loss_tac_home)
                        )
                        loss = loss_act + loss_aux
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                    optimizer.step()

                    with torch.no_grad():
                        abs_err = (a_pred - a_t_mb).abs()
                        mae_all_sum += float(abs_err.mean().item())
                        if bool(sh_mb.any()):
                            mae_strike_sum += float(abs_err[sh_mb].mean().item())
                        hit_pred = (aux_pred[..., 3] > 0.0) == sh_mb
                        hit_acc_sum += float(hit_pred.float().mean().item())
                        loss_act_sum += float(loss_act.item())
                        loss_aux_sum += float(loss_aux.item())
                        n_updates += 1

            # Update EMAs
            if v2_tot > 0:
                ema_win_v2 = 0.85 * ema_win_v2 + 0.15 * (v2_wins / v2_tot)
            if v8_tot > 0:
                ema_win_v8 = 0.85 * ema_win_v8 + 0.15 * (v8_wins / v8_tot)
            if mb_leg_tot > 0:
                ema_mb_clean = 0.85 * ema_mb_clean + 0.15 * (mb_leg_ok / mb_leg_tot)
            if mb_oob_tot > 0:
                ema_mb_oob_lg = 0.85 * ema_mb_oob_lg + 0.15 * (mb_oob_ok / mb_oob_tot)
            if mb_ep_tot > 0:
                ema_mb_fall = 0.85 * ema_mb_fall + 0.15 * (mb_fall_cnt / mb_ep_tot)
            if match_rallies > 0:
                ema_match_fall = 0.85 * ema_match_fall + 0.15 * (match_falls / match_rallies)
                ema_hits = 0.85 * ema_hits + 0.15 * (match_hits_sum / match_rallies)
            if srv_tot > 0:
                ema_srv_legal = 0.85 * ema_srv_legal + 0.15 * (srv_leg / srv_tot)

            if it % 10 == 0:
                check_physics(f"iter_{it}")

            dt_iter = time.time() - t_iter0
            metrics = {
                "DAgger/beta": beta,
                "DAgger/lr": lr_now,
                "DAgger/loss_act": loss_act_sum / max(1, n_updates),
                "DAgger/loss_aux": loss_aux_sum / max(1, n_updates),
                "DAgger/mae_all": mae_all_sum / max(1, n_updates),
                "DAgger/mae_strike": mae_strike_sum / max(1, n_updates),
                "DAgger/aux_should_hit_acc": hit_acc_sum / max(1, n_updates),
                "MB/legal_clean": ema_mb_clean,
                "MB/oob_letgo": ema_mb_oob_lg,
                "MB/fall_rate": ema_mb_fall,
                "Eval/win_vs_v2": ema_win_v2,
                "Eval/win_vs_v8": ema_win_v8,
                "Eval/match_fall_rate": ema_match_fall,
                "Eval/serve_legal_rate": ema_srv_legal,
                "Eval/mean_rally_hits": ema_hits,
                "Perf/iter_sec": dt_iter,
                "Perf/fps": float(t_len * n_courts) / max(dt_iter, 1e-6),
            }

            if it % 5 == 0 or it == args_cli.max_iterations - 1:
                elapsed_m = (time.time() - t_wall_start) / 60.0
                print(
                    f"[DAgger-V9] iter {it:03d}/{args_cli.max_iterations} | beta={beta:.2f} | "
                    f"mae={metrics['DAgger/mae_all']:.4f} (stk={metrics['DAgger/mae_strike']:.4f}) "
                    f"hit={100*metrics['DAgger/aux_should_hit_acc']:.1f}% | "
                    f"MB: cln={100*ema_mb_clean:.1f}% lg={100*ema_mb_oob_lg:.1f}% fall={100*ema_mb_fall:.2f}% | "
                    f"Match: vsV2={100*ema_win_v2:.1f}% vsV8={100*ema_win_v8:.1f}% srv={100*ema_srv_legal:.1f}% "
                    f"fall={100*ema_match_fall:.2f}% hits={ema_hits:.2f} | {dt_iter:.1f}s ({elapsed_m:.1f}m)",
                    flush=True,
                )

            if (it + 1) % args_cli.save_interval == 0 or it == args_cli.max_iterations - 1:
                ckpt_p = log_dir / f"model_{it}.pt"
                _save_ckpt(ckpt_p, student, optimizer, it, metrics)
                if args_cli.export_interval > 0 and ((it + 1) % args_cli.export_interval == 0):
                    sub_exp = export_dir / f"iter_{it}"
                    export_checkpoint_to_dir(ckpt_p, sub_exp, stage_label=f"v9_dagger_iter{it}", write_zip=False)
                    print(f"[DAgger-V9] Live exported -> {sub_exp / 'policy.pt'}", flush=True)
            if beta == 0.0 and it >= args_cli.beta_decay_end_iter + 10:
                score = (
                    0.45 * ema_mb_clean
                    + 0.25 * ema_win_v2
                    + 0.20 * ema_win_v8
                    + 0.10 * ema_mb_oob_lg
                    - 1.5 * ema_mb_fall
                    - 1.5 * ema_match_fall
                )
                if score > best_score:
                    best_score = score
                    _save_ckpt(log_dir / "model_best.pt", student, optimizer, it, metrics)

        check_physics("final")
        final_ckpt = log_dir / "model_final.pt"
        _save_ckpt(final_ckpt, student, optimizer, args_cli.max_iterations - 1, metrics)
        best_ckpt = log_dir / "model_best.pt"
        chosen = best_ckpt if best_ckpt.is_file() else final_ckpt
        meta = export_checkpoint_to_dir(chosen, export_dir, stage_label="v9_phase1_multiball_dagger", write_zip=False)
        (log_dir / "phase1_summary.json").write_text(
            json.dumps({"chosen_checkpoint": str(chosen), "final_metrics": metrics, "export": meta}, indent=2),
            encoding="utf-8",
        )
        print(f"[DAgger-V9] DONE! Exported pure GRU -> {export_dir / 'policy.pt'}", flush=True)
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
