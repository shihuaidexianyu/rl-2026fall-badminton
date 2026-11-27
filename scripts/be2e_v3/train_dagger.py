"""Phase 1: Online DAgger Distillation of V2-50Hz Teacher into Pure End-to-End Single-GRU (``be2e_v3``).

Runs 4,096 real 1 ms x 20 PhysX courts (``T1-Be2eV2-SelfPlay-v0``):
  - 50.0% courts: both sides learner (4,096 supervised trajectories/step)
  - 31.25% courts: learner vs frozen V2-50Hz teacher (1,280 supervised trajectories/step)
  - 18.75% courts: learner vs frozen V1 champion (768 supervised trajectories/step)
Total: 6,144 supervised 50 Hz trajectories per sim step!

The student takes ONLY pure 115-D raw obs (+ internal last_a -> 140-D SE(2) normalized features) with ZERO RK4
or rule gates. During training ONLY, an auxiliary head on h_t supervises implicit ballistics & should_hit so the
GRU internalizes aerodynamic drag & court-line awareness; the auxiliary head is discarded at TorchScript export.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="T1-Be2eV2-SelfPlay-v0")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_iterations", type=int, default=120)
parser.add_argument("--chunk_len", type=int, default=32, help="BPTT rollout chunk length in 50 Hz steps.")
parser.add_argument("--epochs", type=int, default=4)
parser.add_argument("--minibatch_seqs", type=int, default=1024)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--lr_min", type=float, default=1e-4)
parser.add_argument("--weight_decay", type=float, default=1e-4)
parser.add_argument("--hidden_dim", type=int, default=256)
parser.add_argument("--beta_warmup_iters", type=int, default=5, help="Pure teacher control iters.")
parser.add_argument("--beta_decay_end_iter", type=int, default=28, help="Iter when beta reaches 0.0.")
parser.add_argument("--norm_freeze_iter", type=int, default=22, help="Freeze RunningMeanStd after this iter.")
parser.add_argument("--strike_weight", type=float, default=2.0, help="Extra action-loss weight during active strikes.")
parser.add_argument("--aux_hit_weight", type=float, default=0.5)
parser.add_argument("--aux_phys_weight", type=float, default=0.5)
parser.add_argument("--aux_tac_weight", type=float, default=0.3)
parser.add_argument("--save_interval", type=int, default=20)
parser.add_argument("--log_dir", default="/personal_fast_storage/BadmintonLab-Game/logs/be2e_v3/v3_dagger_gru")
parser.add_argument("--export_dir", default="/personal_fast_storage/BadmintonLab-Game/outputs/export_v3/v3_dagger_e2e")
parser.add_argument(
    "--v1_checkpoint",
    default="/personal_fast_storage/BadmintonLab-Game/outputs/submissions/ready_to_submit/v1_be2e_iter75/policy.pt",
)
parser.add_argument("--resume", default=None, help="Optional V3 DAgger checkpoint to resume from.")
parser.add_argument("--swanlab", action="store_true")
parser.add_argument("--swanlab_project", default="badmintonlab-be2e-v3")
parser.add_argument("--swanlab_name", default="v3_phase1_dagger_gru256")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from badmintonlab_game.be2e_v3 import (  # noqa: E402
    AUX_TARGET_DIM,
    E2E_ACTION_DIM,
    E2E_FEAT_DIM,
    V3EndToEndGRUCore,
    preprocess_raw_115_to_140,
)
from badmintonlab_game.be2e_v3.v2_teacher_gpu import (  # noqa: E402
    CourtRawObsExtractor,
    V2TeacherGPU,
    reset_v1_side_pose,
)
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


def _init_swanlab(args: argparse.Namespace, config: dict):
    if not args.swanlab:
        return None
    try:
        import swanlab

        run = swanlab.init(
            project=args.swanlab_project,
            experiment_name=args.swanlab_name,
            config=config,
            mode="cloud",
        )
        return run
    except Exception as exc:
        print(f"[DAgger-V3] SwanLab init failed ({exc}), continuing without SwanLab.", flush=True)
        return None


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

    # Partition courts: 50% both-sides learner, 31.25% learner vs V2-50Hz, 18.75% learner vs V1-champ
    n_self = n_courts // 2
    n_vs_v1 = (n_courts * 3) // 16
    n_vs_v2 = n_courts - n_self - n_vs_v1
    c_self_end = n_self
    c_v2_end = n_self + n_vs_v2
    n_learner_slots = 2 * n_self + n_vs_v2 + n_vs_v1
    n_teacher_slots = n_learner_slots + n_vs_v2

    print(
        f"[DAgger-V3] courts={n_courts} (self={n_self}, vs_v2={n_vs_v2}, vs_v1={n_vs_v1}) "
        f"-> learner_slots={n_learner_slots}, teacher_slots={n_teacher_slots}, T={args_cli.chunk_len}",
        flush=True,
    )

    sw_run = _init_swanlab(
        args_cli,
        {
            "stage": "phase1_dagger",
            "num_envs": n_courts,
            "n_self": n_self,
            "n_vs_v2": n_vs_v2,
            "n_vs_v1": n_vs_v1,
            "learner_slots": n_learner_slots,
            "hidden_dim": args_cli.hidden_dim,
            "chunk_len": args_cli.chunk_len,
            "max_iterations": args_cli.max_iterations,
            "lr": args_cli.lr,
            "strike_weight": args_cli.strike_weight,
        },
    )

    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        base = raw_env.unwrapped
        base.defer_reset = True
        base.skip_manager_obs_rew = True
        dev = torch.device(base.device)

        extractor = CourtRawObsExtractor(base)
        teacher = V2TeacherGPU.from_default_v2(n_teacher_slots, dev, base._robots[0])
        v1_policy = torch.jit.load(args_cli.v1_checkpoint, map_location=dev).eval()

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
            print(f"[DAgger-V3] Resumed from {args_cli.resume} at iter {start_iter}", flush=True)

        # Court-side assignments & per-rally DAgger control mask
        v2_courts = torch.arange(c_self_end, c_v2_end, dtype=torch.long, device=dev)
        v1_courts = torch.arange(c_v2_end, n_courts, dtype=torch.long, device=dev)
        learner_side_v2 = torch.randint(0, 2, (n_vs_v2,), device=dev, dtype=torch.long)
        learner_side_v1 = torch.randint(0, 2, (n_vs_v1,), device=dev, dtype=torch.long)

        raw_env.reset()
        # Spawn V1 side in V1's default pose on V1 opponent courts
        v1_opp_side = 1 - learner_side_v1
        for s in (0, 1):
            m = v1_opp_side == s
            if m.any():
                reset_v1_side_pose(base, v1_courts[m], s)
        base.scene.write_data_to_sim()
        base.sim.forward()

        court_reset_flags = torch.ones(n_courts, dtype=torch.bool, device=dev)
        student_h = torch.zeros((n_learner_slots, args_cli.hidden_dim), device=dev)
        student_last_a = torch.zeros((n_learner_slots, E2E_ACTION_DIM), device=dev)
        v1_last_a = torch.zeros((n_vs_v1, E2E_ACTION_DIM), device=dev)
        use_teacher_ctrl = torch.ones(n_learner_slots, dtype=torch.bool, device=dev)

        # Per-rally fall tracker
        court_fell = torch.zeros((n_courts, 2), dtype=torch.bool, device=dev)

        # Pre-allocate rollout buffers on GPU
        t_len = int(args_cli.chunk_len)
        buf_feats = torch.empty((t_len, n_learner_slots, E2E_FEAT_DIM), device=dev)
        buf_resets = torch.empty((t_len, n_learner_slots), dtype=torch.bool, device=dev)
        buf_a_teach = torch.empty((t_len, n_learner_slots, E2E_ACTION_DIM), device=dev)
        buf_aux = torch.empty((t_len, n_learner_slots, AUX_TARGET_DIM), device=dev)
        buf_should_hit = torch.empty((t_len, n_learner_slots), dtype=torch.bool, device=dev)
        buf_incoming = torch.empty((t_len, n_learner_slots), dtype=torch.bool, device=dev)

        # Rolling EMA stats over pure student-controlled rallies
        ema_win_v2 = 0.5
        ema_win_v1 = 0.5
        ema_fall = 0.0
        ema_shf = 0.0
        ema_dhf = 0.0
        ema_srv_legal = 1.0
        ema_out_fault = 0.15
        ema_hits = 4.0

        t_wall_start = time.time()
        for it in range(start_iter, args_cli.max_iterations):
            t_iter0 = time.time()
            beta = _beta_at_iter(it, args_cli.beta_warmup_iters, args_cli.beta_decay_end_iter)
            lr_now = _cosine_lr(it, args_cli.max_iterations, args_cli.lr, args_cli.lr_min)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            # If beta dropped to 0 at start of chunk, make sure all slots use student immediately
            if beta == 0.0:
                use_teacher_ctrl.fill_(False)

            student.eval()
            h_chunk_init = student_h.clone()

            # Per-iter pure-student rally tallies
            v2_wins = 0
            v2_total = 0
            v1_wins = 0
            v1_total = 0
            stu_rallies = 0
            stu_falls = 0
            stu_shf = 0
            stu_dhf = 0
            stu_srv_total = 0
            stu_srv_legal = 0
            stu_out_fault = 0
            stu_hits_sum = 0.0

            with torch.no_grad():
                for step in range(t_len):
                    raw0 = extractor.build_raw_115(0, court_reset_flags)
                    raw1 = extractor.build_raw_115(1, court_reset_flags)
                    raw_both = torch.stack((raw0, raw1), dim=1)  # (C, 2, 115)

                    # Gather 6,144 learner raw obs + 1,280 V2-opponent raw obs
                    l_raw_self0 = raw0[:c_self_end]
                    l_raw_self1 = raw1[:c_self_end]
                    l_raw_v2 = raw_both[v2_courts, learner_side_v2]
                    l_raw_v1 = raw_both[v1_courts, learner_side_v1]
                    learner_raw = torch.cat((l_raw_self0, l_raw_self1, l_raw_v2, l_raw_v1), dim=0)
                    opp_raw_v2 = raw_both[v2_courts, 1 - learner_side_v2]

                    teacher_raw = torch.cat((learner_raw, opp_raw_v2), dim=0)
                    t_act_all, t_aux_all, t_info_all = teacher.step_raw_115(teacher_raw)

                    a_teacher = t_act_all[:n_learner_slots]
                    a_opp_v2 = t_act_all[n_learner_slots:]
                    aux_t = t_aux_all[:n_learner_slots]
                    sh_t = t_info_all["should_hit"][:n_learner_slots]
                    inc_t = t_info_all["incoming"][:n_learner_slots] | t_info_all["is_serve"][:n_learner_slots]

                    # Build slot resets matching learner_raw
                    slot_reset = torch.cat(
                        (
                            court_reset_flags[:c_self_end],
                            court_reset_flags[:c_self_end],
                            court_reset_flags[v2_courts],
                            court_reset_flags[v1_courts],
                        ),
                        dim=0,
                    )
                    if slot_reset.any():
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

                    # Store supervision transition
                    buf_feats[step] = feats
                    buf_resets[step] = slot_reset
                    buf_a_teach[step] = a_teacher
                    buf_aux[step] = aux_t
                    buf_should_hit[step] = sh_t
                    buf_incoming[step] = inc_t

                    student_h = h_next.detach()
                    student_last_a = a_exec.detach()

                    # V1 opponent inference on V1 courts (exact 116-D V1 obs)
                    v1_opp_side = 1 - learner_side_v1
                    v1_reset_sub = court_reset_flags[v1_courts]
                    if v1_reset_sub.any():
                        v1_last_a = torch.where(v1_reset_sub.unsqueeze(-1), torch.zeros_like(v1_last_a), v1_last_a)
                    raw_116_s0 = extractor.build_raw_116_v1(0, v1_last_a, court_reset_flags, v1_courts)
                    raw_116_s1 = extractor.build_raw_116_v1(1, v1_last_a, court_reset_flags, v1_courts)
                    raw_116_v1 = torch.where((v1_opp_side == 0).unsqueeze(-1), raw_116_s0, raw_116_s1)
                    with torch.inference_mode():
                        a_opp_v1 = v1_policy(raw_116_v1).to(device=dev, dtype=torch.float32)
                    v1_last_a = a_opp_v1.clone()

                    # Scatter actions into (n_courts, 2, 23)
                    act_both = torch.empty((n_courts, 2, E2E_ACTION_DIM), device=dev)
                    act_both[:c_self_end, 0] = a_exec[:n_self]
                    act_both[:c_self_end, 1] = a_exec[n_self : 2 * n_self]
                    act_both[v2_courts, learner_side_v2] = a_exec[2 * n_self : 2 * n_self + n_vs_v2]
                    act_both[v2_courts, 1 - learner_side_v2] = a_opp_v2
                    act_both[v1_courts, learner_side_v1] = a_exec[2 * n_self + n_vs_v2 :]
                    act_both[v1_courts, v1_opp_side] = a_opp_v1

                    _, _, terminated, truncated, _ = raw_env.step(torch.cat((act_both[:, 0], act_both[:, 1]), dim=-1))

                    # Track falls
                    origins = base.scene.env_origins
                    for s in (0, 1):
                        rd = base._robots[s].data
                        h_rel = rd.root_pos_w[:, 2] - origins[:, 2]
                        tilt = torch.acos((-rd.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
                        court_fell[:, s] |= (h_rel < 0.45) | (tilt > 1.25)

                    done_mask = base.rally_resolved | terminated | truncated
                    court_reset_flags = done_mask.clone()
                    if done_mask.any():
                        done_ids = done_mask.nonzero(as_tuple=False).squeeze(-1)
                        loser = base.rally_loser[done_ids]
                        valid = (loser >= 0) & (loser <= 1) & (~truncated[done_ids])
                        winner = 1 - loser
                        hits = base.hit_count[done_ids].sum(dim=-1).float()
                        shf = base.serve_height_fault[done_ids]
                        dhf = base.double_hit_fault[done_ids]
                        outf = base.out_fault[done_ids]
                        init_srv = base.initial_hitter[done_ids]
                        srv_leg = base.serve_legal[done_ids, init_srv]

                        # Tally pure-student rallies for vs_v2 and vs_v1
                        in_v2 = (done_ids >= c_self_end) & (done_ids < c_v2_end)
                        if in_v2.any():
                            v2_d = done_ids[in_v2]
                            v2_local = v2_d - c_self_end
                            stu_ctrl = ~use_teacher_ctrl[2 * n_self + v2_local]
                            v2_valid = valid[in_v2] & stu_ctrl
                            if v2_valid.any():
                                ls = learner_side_v2[v2_local[v2_valid]]
                                v2_wins += int((winner[in_v2][v2_valid] == ls).sum().item())
                                v2_total += int(v2_valid.sum().item())
                                stu_rallies += int(v2_valid.sum().item())
                                stu_falls += int(court_fell[v2_d[v2_valid], ls].sum().item())
                                stu_shf += int(shf[in_v2][v2_valid].sum().item())
                                stu_dhf += int(dhf[in_v2][v2_valid].sum().item())
                                stu_out_fault += int(outf[in_v2][v2_valid].sum().item())
                                stu_hits_sum += float(hits[in_v2][v2_valid].sum().item())
                                ls_srv = init_srv[in_v2][v2_valid] == ls
                                if ls_srv.any():
                                    stu_srv_total += int(ls_srv.sum().item())
                                    stu_srv_legal += int(srv_leg[in_v2][v2_valid][ls_srv].sum().item())

                        in_v1 = done_ids >= c_v2_end
                        if in_v1.any():
                            v1_d = done_ids[in_v1]
                            v1_local = v1_d - c_v2_end
                            stu_ctrl = ~use_teacher_ctrl[2 * n_self + n_vs_v2 + v1_local]
                            v1_valid = valid[in_v1] & stu_ctrl
                            if v1_valid.any():
                                ls = learner_side_v1[v1_local[v1_valid]]
                                v1_wins += int((winner[in_v1][v1_valid] == ls).sum().item())
                                v1_total += int(v1_valid.sum().item())
                                stu_rallies += int(v1_valid.sum().item())
                                stu_falls += int(court_fell[v1_d[v1_valid], ls].sum().item())
                                stu_shf += int(shf[in_v1][v1_valid].sum().item())
                                stu_dhf += int(dhf[in_v1][v1_valid].sum().item())
                                stu_out_fault += int(outf[in_v1][v1_valid].sum().item())
                                stu_hits_sum += float(hits[in_v1][v1_valid].sum().item())
                                ls_srv = init_srv[in_v1][v1_valid] == ls
                                if ls_srv.any():
                                    stu_srv_total += int(ls_srv.sum().item())
                                    stu_srv_legal += int(srv_leg[in_v1][v1_valid][ls_srv].sum().item())

                        # Reset finished courts + flip learner sides on vs_v2 / vs_v1
                        base._reset_idx(done_ids)
                        court_fell[done_ids] = False
                        if in_v2.any():
                            v2_local_all = done_ids[in_v2] - c_self_end
                            learner_side_v2[v2_local_all] = torch.randint(
                                0, 2, (len(v2_local_all),), device=dev, dtype=torch.long
                            )
                        if in_v1.any():
                            v1_d_all = done_ids[in_v1]
                            v1_local_all = v1_d_all - c_v2_end
                            new_ls = torch.randint(0, 2, (len(v1_local_all),), device=dev, dtype=torch.long)
                            learner_side_v1[v1_local_all] = new_ls
                            new_v1_side = 1 - new_ls
                            for s in (0, 1):
                                m = new_v1_side == s
                                if m.any():
                                    reset_v1_side_pose(base, v1_d_all[m], s)
                        base.scene.write_data_to_sim()
                        base.sim.forward()

            # Supervised BPTT update over collected (T, 6144) chunk
            student.train()
            loss_act_sum = 0.0
            loss_aux_sum = 0.0
            mae_all_sum = 0.0
            mae_strike_sum = 0.0
            hit_acc_sum = 0.0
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
                    h0_mb = h_chunk_init[idx]

                    a_pred, _, _, aux_pred = student.forward_sequence(f_mb, h0_mb, r_mb, return_aux=True)
                    assert aux_pred is not None

                    # Strike-weighted action loss (0.7 MSE + 0.3 SmoothL1)
                    w_frame = torch.where(sh_mb, float(args_cli.strike_weight), 1.0).unsqueeze(-1)
                    mse_e = (a_pred - a_t_mb).square()
                    huber_e = F.smooth_l1_loss(a_pred, a_t_mb, beta=0.15, reduction="none")
                    loss_act = ((0.7 * mse_e + 0.3 * huber_e) * w_frame).mean()

                    # Auxiliary physics & tactical losses on h_t (DROPPED at export!)
                    loss_hit = F.binary_cross_entropy_with_logits(aux_pred[..., 3], aux_t_mb[..., 3])
                    inc_f = inc_mb.float().unsqueeze(-1)
                    inc_denom = inc_f.sum().clamp_min(1.0)
                    loss_phys = (
                        F.smooth_l1_loss(aux_pred[..., 0:3], aux_t_mb[..., 0:3], beta=0.1, reduction="none") * inc_f
                    ).sum() / (3.0 * inc_denom)
                    sh_f = sh_mb.float().unsqueeze(-1)
                    sh_denom = sh_f.sum().clamp_min(1.0)
                    loss_tac = (
                        F.smooth_l1_loss(aux_pred[..., 4:11], aux_t_mb[..., 4:11], beta=0.1, reduction="none") * sh_f
                    ).sum() / (7.0 * sh_denom)
                    loss_aux = (
                        args_cli.aux_hit_weight * loss_hit
                        + args_cli.aux_phys_weight * loss_phys
                        + args_cli.aux_tac_weight * loss_tac
                    )

                    loss = loss_act + loss_aux
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                    optimizer.step()

                    with torch.no_grad():
                        abs_err = (a_pred - a_t_mb).abs()
                        mae_all_sum += float(abs_err.mean().item())
                        if sh_mb.any():
                            mae_strike_sum += float(abs_err[sh_mb].mean().item())
                        hit_pred = (aux_pred[..., 3] > 0.0) == sh_mb
                        hit_acc_sum += float(hit_pred.float().mean().item())
                        loss_act_sum += float(loss_act.item())
                        loss_aux_sum += float(loss_aux.item())
                        n_updates += 1

            # Update EMAs
            if v2_total > 0:
                ema_win_v2 = 0.85 * ema_win_v2 + 0.15 * (v2_wins / v2_total)
            if v1_total > 0:
                ema_win_v1 = 0.85 * ema_win_v1 + 0.15 * (v1_wins / v1_total)
            if stu_rallies > 0:
                ema_fall = 0.85 * ema_fall + 0.15 * (stu_falls / stu_rallies)
                ema_shf = 0.85 * ema_shf + 0.15 * (stu_shf / stu_rallies)
                ema_dhf = 0.85 * ema_dhf + 0.15 * (stu_dhf / stu_rallies)
                ema_out_fault = 0.85 * ema_out_fault + 0.15 * (stu_out_fault / stu_rallies)
                ema_hits = 0.85 * ema_hits + 0.15 * (stu_hits_sum / stu_rallies)
            if stu_srv_total > 0:
                ema_srv_legal = 0.85 * ema_srv_legal + 0.15 * (stu_srv_legal / stu_srv_total)

            dt_iter = time.time() - t_iter0
            metrics = {
                "DAgger/beta": beta,
                "DAgger/lr": lr_now,
                "DAgger/loss_act": loss_act_sum / max(1, n_updates),
                "DAgger/loss_aux": loss_aux_sum / max(1, n_updates),
                "DAgger/mae_all": mae_all_sum / max(1, n_updates),
                "DAgger/mae_strike": mae_strike_sum / max(1, n_updates),
                "DAgger/aux_should_hit_acc": hit_acc_sum / max(1, n_updates),
                "Eval/win_vs_v2": ema_win_v2,
                "Eval/win_vs_v1": ema_win_v1,
                "Eval/student_fall_rate": ema_fall,
                "Eval/serve_height_fault_rate": ema_shf,
                "Eval/double_hit_rate": ema_dhf,
                "Eval/serve_legal_rate": ema_srv_legal,
                "Eval/out_fault_rate": ema_out_fault,
                "Eval/mean_rally_hits": ema_hits,
                "Perf/iter_sec": dt_iter,
                "Perf/fps": float(t_len * n_courts) / max(dt_iter, 1e-6),
            }
            if sw_run is not None:
                try:
                    sw_run.log(metrics, step=it)
                except Exception:
                    pass

            if it % 5 == 0 or it == args_cli.max_iterations - 1:
                elapsed_m = (time.time() - t_wall_start) / 60.0
                print(
                    f"[DAgger-V3] iter {it:03d}/{args_cli.max_iterations} | beta={beta:.2f} | "
                    f"mae={metrics['DAgger/mae_all']:.4f} (strike={metrics['DAgger/mae_strike']:.4f}) | "
                    f"hit_acc={100*metrics['DAgger/aux_should_hit_acc']:.1f}% | "
                    f"winV2={100*ema_win_v2:.1f}% winV1={100*ema_win_v1:.1f}% | "
                    f"fall={100*ema_fall:.2f}% shf={100*ema_shf:.2f}% dhf={100*ema_dhf:.2f}% | "
                    f"hits={ema_hits:.2f} | {dt_iter:.1f}s ({elapsed_m:.1f}m)",
                    flush=True,
                )

            if (it + 1) % args_cli.save_interval == 0 or it == args_cli.max_iterations - 1:
                _save_ckpt(log_dir / f"model_{it}.pt", student, optimizer, it, metrics)
            if beta == 0.0 and it >= args_cli.beta_decay_end_iter + 10:
                score = 0.5 * ema_win_v2 + 0.5 * ema_win_v1 - 2.0 * (ema_shf + ema_dhf) - 1.0 * ema_fall
                if score > best_score:
                    best_score = score
                    _save_ckpt(log_dir / "model_best.pt", student, optimizer, it, metrics)

        final_ckpt = log_dir / "model_final.pt"
        _save_ckpt(final_ckpt, student, optimizer, args_cli.max_iterations - 1, metrics)
        best_ckpt = log_dir / "model_best.pt"
        chosen = best_ckpt if best_ckpt.is_file() else final_ckpt
        meta = export_checkpoint_to_dir(chosen, export_dir, stage_label="v3_phase1_dagger", write_zip=False)
        (log_dir / "phase1_summary.json").write_text(
            json.dumps({"chosen_checkpoint": str(chosen), "final_metrics": metrics, "export": meta}, indent=2),
            encoding="utf-8",
        )
        print(f"[DAgger-V3] DONE! Best/Final exported -> {export_dir / 'policy.pt'}", flush=True)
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
