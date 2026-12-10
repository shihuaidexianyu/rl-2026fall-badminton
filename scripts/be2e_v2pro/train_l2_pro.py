"""Train ``V2-Pro`` Stage 4 (L2 5 Hz Tactical Brain) via PFSP self-play over frozen Stage 2A + 2B (+ 2C dual-res).

Example:
    python scripts/be2e_v2pro/train_l2_pro.py --headless \
      --stage2a_checkpoint /personal_fast_storage/v2pro_runs/s1_2a_1ms_v5_turbo/model_400.pt \
      --stage2b_checkpoint /personal_fast_storage/v2pro_runs/s2_2b_pro_1ms/model_1800.pt \
      --num_envs 4096 --max_iterations 300 --num_threads 16 \
      --log_dir /personal_fast_storage/v2pro_runs/s4_l2_pro_1ms
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rsl_rl"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "be2e"))
import cli_args  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="T1-Be2eV2-SelfPlay-v0")
parser.add_argument("--stage2a_checkpoint", required=True, help="Frozen Stage 2A-Pro 12-DoF leg checkpoint.")
parser.add_argument(
    "--stage2b_checkpoint",
    required=True,
    help="Frozen Stage 2B-Pro (13-D) or Stage 2C-Pro (25-D dual-residual) checkpoint.",
)
parser.add_argument(
    "--stage2b_base_checkpoint",
    default=None,
    help="Explicit Stage 2B-Pro base checkpoint when Stage 2C infos path differs.",
)
parser.add_argument("--v_reach", type=float, default=None, help="Override L0 v_reach (auto-read from Stage 2B infos).")
parser.add_argument("--t_react", type=float, default=None, help="Override L0 t_react (auto-read from Stage 2B infos).")
parser.add_argument("--leg_residual_scale", type=float, default=None)
parser.add_argument("--log_dir", default=None)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_iterations", type=int, default=300)
parser.add_argument("--phase", choices=("auto", "warmup", "selfplay"), default="auto")
parser.add_argument("--promote_win_rate", type=float, default=0.65)
parser.add_argument("--min_warmup_rallies", type=int, default=15000)
parser.add_argument("--archive_interval", type=int, default=20)
parser.add_argument("--archive_min_interval", type=int, default=6)
parser.add_argument("--archive_win_rate", type=float, default=0.65)
parser.add_argument("--jitter_start_iter", type=int, default=0)
parser.add_argument("--fine50hz_start_iter", type=int, default=0)
parser.add_argument("--init_weights", default=None)
parser.add_argument("--keep_checkpoints", type=int, default=8)
parser.add_argument("--num_threads", type=int, default=16)
parser.add_argument(
    "--coach_fraction",
    type=float,
    default=0.0,
    help="Fraction of courts routed to AdaptiveWeaknessCoach (e.g. 0.20 alongside 10%% RuleBase, 30%% Hist, 40%% Self).",
)
parser.add_argument(
    "--coach_assist_alpha",
    type=float,
    default=0.70,
    help="Post-contact ballistic precision blend for Coach shots only (0=off, 0.70=realizable precision sparring).",
)
parser.add_argument(
    "--coach_max_assist_speed",
    type=float,
    default=28.0,
    help="Strict upper speed clamp (m/s) on assisted Coach returns so shots stay inside real T1 physics.",
)
parser.add_argument(
    "--serve_fault_penalty",
    type=float,
    default=0.0,
    help="Extra negative penalty (in win_reward=1.0 units, e.g. 0.35) strictly on own illegal serve faults.",
)
parser.add_argument(
    "--extra_opponents",
    nargs="*",
    default=[],
    help="Optional frozen Stage 4 / AlphaStar Exploiter checkpoints to inject into the PFSP pool at startup.",
)
parser.add_argument(
    "--init_pool_from",
    default=None,
    help="Optional prior model_XX.pt (with sibling pfsp_pool_XX.pt) to seed the PFSP pool when warm-starting Phase-2.",
)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

os.environ.setdefault("OMP_NUM_THREADS", str(args_cli.num_threads))
os.environ.setdefault("MKL_NUM_THREADS", str(args_cli.num_threads))

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import omni.kit.app  # noqa: E402

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)

# Compat shim for IsaacLab 0.54.2 + IsaacSim urdf importer 2.4.30 (lacks set_merge_fixed_ignore_inertia)
import isaaclab.sim.converters.urdf_converter as _uc  # noqa: E402
import omni.kit.commands as _okc  # noqa: E402


def _safe_get_urdf_import_config(self):
    _, cfg = _okc.execute("URDFCreateImportConfig")
    cfg.set_distance_scale(1.0)
    cfg.set_make_default_prim(True)
    cfg.set_create_physics_scene(False)
    cfg.set_density(self.cfg.link_density)
    cfg.set_convex_decomp(self.cfg.collider_type == "convex_decomposition")
    cfg.set_collision_from_visuals(self.cfg.collision_from_visuals)
    cfg.set_merge_fixed_joints(self.cfg.merge_fixed_joints)
    if hasattr(cfg, "set_merge_fixed_ignore_inertia"):
        cfg.set_merge_fixed_ignore_inertia(self.cfg.merge_fixed_joints)
    cfg.set_fix_base(self.cfg.fix_base)
    cfg.set_self_collision(self.cfg.self_collision)
    cfg.set_parse_mimic(self.cfg.convert_mimic_joints_to_normal_joints)
    cfg.set_replace_cylinders_with_capsules(self.cfg.replace_cylinders_with_capsules)
    return cfg


_uc.UrdfConverter._get_urdf_import_config = _safe_get_urdf_import_config

import badmintonlab_game.tasks  # noqa: E402, F401
import carb  # noqa: E402
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e.network import build_ln_mlp, infer_ln_mlp_hidden_dims  # noqa: E402
from badmintonlab_game.be2e.ppo import install_be2e_ppo_classes  # noqa: E402
from badmintonlab_game.be2e.stage3_checkpoint import (  # noqa: E402
    TRAINING_STATE_KEY,
    load_stage3_pool,
    save_stage3_checkpoint,
)
from badmintonlab_game.be2e.stage3_schedule import (  # noqa: E402
    Stage3UpdateClock,
    capture_training_state,
    prepare_first_rollout,
    scheduled_macro_steps,
)
from badmintonlab_game.be2e.tactical import HL_INIT_STD, HL_MAX_STD, HL_MIN_STD  # noqa: E402
from badmintonlab_game.be2e_v2.obs_2b import (  # noqa: E402
    DEFAULT_LEG_RESIDUAL_SCALE,
    STAGE2B_ACTION_DIM,
    STAGE2C_ACTION_DIM,
)
from badmintonlab_game.be2e_v2.obs_v2 import STAGE2A_ACTOR_DIM  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import NUM_LEG_JOINTS  # noqa: E402
from badmintonlab_game.be2e_v2pro.networks import V2ProStage2BFlatActor  # noqa: E402
from badmintonlab_game.be2e_v2pro.selfplay_v2pro_env import V2ProSelfPlayHierarchicalVecEnv  # noqa: E402
from console_runner import ConsoleOnPolicyRunner  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

torch.set_num_threads(max(1, int(args_cli.num_threads)))
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
install_be2e_ppo_classes()


def _load_frozen_2a(ckpt_path: str, device: str) -> torch.nn.Module:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = payload["model_state_dict"] if "model_state_dict" in payload else payload
    actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
    hdims = infer_ln_mlp_hidden_dims(actor_sd, prefix="")
    actor = build_ln_mlp(STAGE2A_ACTOR_DIM, NUM_LEG_JOINTS, hdims, activation="elu").to(device)
    actor.load_state_dict(actor_sd, strict=True)
    actor.eval()
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor


def _load_frozen_2b_pro(ckpt_path: str, device: str) -> tuple[V2ProStage2BFlatActor, int, dict]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = payload["model_state_dict"] if "model_state_dict" in payload else payload
    infos = payload.get("infos") if isinstance(payload, dict) and isinstance(payload.get("infos"), dict) else {}
    actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
    out_dim = int(actor_sd["core.trunk.9.weight"].shape[0])
    actor = V2ProStage2BFlatActor(action_dim=out_dim).to(device)
    actor.load_state_dict(actor_sd, strict=True)
    actor.eval()
    for p in actor.parameters():
        p.requires_grad_(False)
    return actor, out_dim, infos


def _prune_old_checkpoints(log_dir: str, keep: int) -> None:
    if keep <= 0:
        return
    numbered = []
    for path in glob.glob(os.path.join(log_dir, "model_*.pt")):
        m = re.search(r"model_(\d+)\.pt$", os.path.basename(path))
        if m:
            numbered.append((int(m.group(1)), path, os.path.join(log_dir, f"pfsp_pool_{m.group(1)}.pt")))
    numbered.sort()
    for _, path, pool_path in numbered[:-keep]:
        for artifact in (path, pool_path):
            try:
                os.remove(artifact)
            except OSError:
                pass


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    t0 = time.perf_counter()
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    if env_cfg.scene.num_envs >= 8192:
        env_cfg.sim.physx.gpu_max_rigid_patch_count = max(env_cfg.sim.physx.gpu_max_rigid_patch_count, 2**24)
        env_cfg.sim.physx.gpu_max_rigid_contact_count = max(env_cfg.sim.physx.gpu_max_rigid_contact_count, 2**25)
    elif env_cfg.scene.num_envs >= 2048:
        env_cfg.sim.physx.gpu_max_rigid_patch_count = max(env_cfg.sim.physx.gpu_max_rigid_patch_count, 2**23)
        env_cfg.sim.physx.gpu_max_rigid_contact_count = max(env_cfg.sim.physx.gpu_max_rigid_contact_count, 2**24)
    elif env_cfg.scene.num_envs < 512:
        env_cfg.sim.physx.gpu_max_rigid_patch_count = min(env_cfg.sim.physx.gpu_max_rigid_patch_count, 2**19)
        env_cfg.sim.physx.gpu_max_rigid_contact_count = min(env_cfg.sim.physx.gpu_max_rigid_contact_count, 2**20)
        env_cfg.sim.physx.gpu_found_lost_pairs_capacity = min(env_cfg.sim.physx.gpu_found_lost_pairs_capacity, 2**20)
        env_cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity = min(env_cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity, 2**20)
        env_cfg.sim.physx.gpu_total_aggregate_pairs_capacity = min(env_cfg.sim.physx.gpu_total_aggregate_pairs_capacity, 2**20)
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.device is not None:
        env_cfg.sim.device = agent_cfg.device = args_cli.device
    env_cfg.seed = agent_cfg.seed

    env_cfg.selfplay.initial_phase = args_cli.phase
    env_cfg.selfplay.promote_win_rate = args_cli.promote_win_rate
    env_cfg.selfplay.min_warmup_rallies = args_cli.min_warmup_rallies
    env_cfg.selfplay.archive_interval = args_cli.archive_interval
    env_cfg.selfplay.latch_time_s = 0.35
    # Enable role-aware robust spawns covering 100% of official eval-play serve box + full-court receives!
    env_cfg.selfplay.role_aware_spawn = True
    env_cfg.selfplay.role_aware_spawn_probability = 1.0
    env_cfg.selfplay.serve_spawn_x = (-3.70, -2.55)
    env_cfg.selfplay.serve_spawn_y = (-0.65, 0.65)
    env_cfg.selfplay.serve_spawn_yaw = (-0.30, 0.30)
    env_cfg.selfplay.receive_spawn_x = (-5.20, -1.60)
    env_cfg.selfplay.receive_spawn_y = (-1.80, 1.80)
    env_cfg.selfplay.receive_spawn_yaw = (-0.35, 0.35)
    if args_cli.serve_fault_penalty > 0.0:
        env_cfg.selfplay.serve_fault_extra_penalty = float(args_cli.serve_fault_penalty)
    if args_cli.coach_fraction > 0.0:
        c_frac = float(max(0.0, min(0.40, args_cli.coach_fraction)))
        base_total = round(c_frac + 0.10, 4)
        hist_frac = 0.30
        self_frac = round(max(0.10, 1.0 - base_total - hist_frac), 4)
        env_cfg.selfplay.frac_self = self_frac
        env_cfg.selfplay.frac_hist = hist_frac
        env_cfg.selfplay.frac_base = round(1.0 - self_frac - hist_frac, 4)

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", "v2pro_s4_l2_pro"))
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{agent_cfg.run_name}" if agent_cfg.run_name else "")
    log_dir = os.path.abspath(args_cli.log_dir) if args_cli.log_dir else os.path.join(log_root, run_name)
    env_cfg.log_dir = log_dir
    os.makedirs(log_dir, exist_ok=True)

    stage2a_actor = _load_frozen_2a(args_cli.stage2a_checkpoint, agent_cfg.device)
    loaded_2b, s2b_out_dim, s2b_infos = _load_frozen_2b_pro(args_cli.stage2b_checkpoint, agent_cfg.device)
    if s2b_out_dim not in (STAGE2B_ACTION_DIM, STAGE2C_ACTION_DIM):
        raise ValueError(f"Unsupported Stage 2B/2C actor out_dim={s2b_out_dim} in {args_cli.stage2b_checkpoint}")

    residual_actor = None
    base_2b_ckpt = args_cli.stage2b_base_checkpoint or str(s2b_infos.get("stage2b_base_checkpoint", ""))
    base_infos: dict = {}
    if base_2b_ckpt:
        if not os.path.isfile(base_2b_ckpt):
            raise FileNotFoundError(f"Stage 2C dual_frozen base checkpoint missing: {base_2b_ckpt!r}")
        stage2b_actor, _, base_infos = _load_frozen_2b_pro(base_2b_ckpt, agent_cfg.device)
        residual_actor = loaded_2b
        env_cfg.selfplay.upper_residual_scale = float(s2b_infos.get("upper_residual_scale", 0.25))
        env_cfg.selfplay.offset_residual_scale = float(s2b_infos.get("offset_residual_scale", 0.25))
        env_cfg.selfplay.leg_residual_scale = float(
            args_cli.leg_residual_scale
            if args_cli.leg_residual_scale is not None
            else s2b_infos.get("leg_residual_scale", DEFAULT_LEG_RESIDUAL_SCALE)
        )
    else:
        stage2b_actor = loaded_2b
        env_cfg.selfplay.leg_residual_scale = float(
            args_cli.leg_residual_scale
            if args_cli.leg_residual_scale is not None
            else s2b_infos.get("leg_residual_scale", DEFAULT_LEG_RESIDUAL_SCALE if s2b_out_dim >= STAGE2C_ACTION_DIM else 0.0)
        )

    v_reach = float(args_cli.v_reach if args_cli.v_reach is not None else s2b_infos.get("v_reach", base_infos.get("v_reach", 2.25)))
    t_react = float(args_cli.t_react if args_cli.t_react is not None else s2b_infos.get("t_react", base_infos.get("t_react", 0.08)))
    print(
        f"[Stage4-V2Pro] courts={env_cfg.scene.num_envs} phase={args_cli.phase} v_reach={v_reach:.2f} t_react={t_react:.2f} "
        f"dual_res={residual_actor is not None} coach_frac={args_cli.coach_fraction:.2f} "
        f"coach_alpha={args_cli.coach_assist_alpha:.2f} -> {log_dir}",
        flush=True,
    )

    kit_log = Path(carb.settings.get_settings().get("/log/file"))
    log_reader = kit_log.open(encoding="utf-8", errors="replace")

    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        vec_env = V2ProSelfPlayHierarchicalVecEnv(
            raw_env,
            stage2a_actor,
            stage2b_actor,
            residual_actor=residual_actor,
            selfplay_cfg=env_cfg.selfplay,
            v_reach=v_reach,
            t_react=t_react,
            coach_fraction=args_cli.coach_fraction,
            coach_assist_alpha=args_cli.coach_assist_alpha,
            coach_max_assist_speed=args_cli.coach_max_assist_speed,
        )
        runner = ConsoleOnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
        runner.alg.policy.set_std_bounds(
            list(HL_INIT_STD), list(HL_MIN_STD), list(HL_MAX_STD), reset_log_std=not agent_cfg.resume
        )
        vec_env.set_live_policy(runner.alg.policy)

        resume_training_state = None
        if args_cli.init_weights and not agent_cfg.resume:
            payload = torch.load(args_cli.init_weights, map_location=agent_cfg.device, weights_only=False)
            sd = payload["model_state_dict"] if "model_state_dict" in payload else payload
            actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
            critic_sd = {k[len("critic.") :]: v for k, v in sd.items() if k.startswith("critic.")}
            runner.alg.policy.actor.load_state_dict(actor_sd, strict=True)
            runner.alg.policy.critic.load_state_dict(critic_sd, strict=True)
            runner.alg.policy.set_std_bounds(
                [0.32, 0.32, 0.32, 0.25, 0.25, 0.45], list(HL_MIN_STD), list(HL_MAX_STD), reset_log_std=True
            )
            print(f"[Stage4-V2Pro] Warm-started from {args_cli.init_weights}", flush=True)
            if args_cli.init_pool_from:
                pool_payload = torch.load(args_cli.init_pool_from, map_location="cpu", weights_only=False)
                pool_state, pool_source, _ = load_stage3_pool(args_cli.init_pool_from, pool_payload)
                vec_env.pool.load_state_dict(pool_state)
                # Fresh Phase-2 iteration counter starts at 0, so reset archive cursor & re-assign courts cleanly.
                vec_env.pool.last_archive_iter = 0
                vec_env.pool.assign_on_reset(torch.arange(vec_env.pool.num_courts, device=vec_env.pool.device))
                print(
                    f"[Stage4-V2Pro] Seeded PFSP pool ({vec_env.pool.num_active_snapshots} snapshots) from {pool_source}",
                    flush=True,
                )
        elif agent_cfg.resume and args_cli.checkpoint:
            runner.load(args_cli.checkpoint)
            model_payload = torch.load(args_cli.checkpoint, map_location="cpu", weights_only=False)
            pool_state, pool_source, _ = load_stage3_pool(args_cli.checkpoint, model_payload)
            vec_env.pool.load_state_dict(pool_state)
            resume_training_state = model_payload.get(TRAINING_STATE_KEY)
            runner.current_learning_iteration += 1
            vec_env.pool.assign_on_reset(torch.arange(vec_env.pool.num_courts, device=vec_env.pool.device))

        if args_cli.extra_opponents:
            for idx_op, opp_path in enumerate(args_cli.extra_opponents):
                opp_payload = torch.load(opp_path, map_location=agent_cfg.device, weights_only=False)
                opp_sd = opp_payload.get("model_state_dict", opp_payload)
                opp_actor_sd = {k[len("actor.") :]: v for k, v in opp_sd.items() if k.startswith("actor.")}
                if not opp_actor_sd:
                    opp_actor_sd = opp_sd
                hdims = infer_ln_mlp_hidden_dims(opp_actor_sd, prefix="")
                in_d = int(opp_actor_sd["0.weight"].shape[1])
                last_k = max(int(k.split(".")[0]) for k in opp_actor_sd if k.endswith(".weight"))
                out_d = int(opp_actor_sd[f"{last_k}.weight"].shape[0])
                opp_actor = build_ln_mlp(in_d, out_d, hdims).to(agent_cfg.device).eval()
                opp_actor.load_state_dict(opp_actor_sd, strict=True)
                tag = f"extra_{idx_op}_{Path(opp_path).stem}"
                vec_env.pool.add_snapshot(opp_actor, iteration=0, tag=tag)
                print(f"[Stage4-V2Pro] Injected frozen opponent '{tag}' into PFSP pool (size={vec_env.pool.num_active_snapshots})", flush=True)
            vec_env.pool.assign_on_reset(torch.arange(vec_env.pool.num_courts, device=vec_env.pool.device))
            print(f"[Stage4-V2Pro] Active PFSP pool size after extra_opponents: {vec_env.pool.num_active_snapshots}", flush=True)

        prepare_first_rollout(
            vec_env,
            next_iteration=int(runner.current_learning_iteration),
            training_state=resume_training_state,
            jitter_start_iter=args_cli.jitter_start_iter,
            fine50hz_start_iter=args_cli.fine50hz_start_iter,
            base_macro_steps=env_cfg.selfplay.macro_steps,
        )

        orig_update = runner.alg.update
        update_clock = Stage3UpdateClock(int(runner.current_learning_iteration))

        def hooked_update():
            res = orig_update()
            it = update_clock.complete_update()
            vec_env.on_iteration_end(
                it,
                runner.alg.policy,
                archive_interval=args_cli.archive_interval,
                archive_min_interval=args_cli.archive_min_interval,
                archive_win_rate=args_cli.archive_win_rate,
            )
            next_it = it + 1
            vec_env.current_iteration = next_it
            vec_env.set_macro_steps_range(
                *scheduled_macro_steps(
                    next_it,
                    jitter_start_iter=args_cli.jitter_start_iter,
                    fine50hz_start_iter=args_cli.fine50hz_start_iter,
                    base_macro_steps=env_cfg.selfplay.macro_steps,
                )
            )
            return res

        runner.alg.update = hooked_update
        orig_save = runner.save

        def save_with_pool(path, infos=None):
            merged = dict(infos) if isinstance(infos, dict) else {}
            merged.update(
                {
                    "stage2a_checkpoint": os.path.abspath(args_cli.stage2a_checkpoint),
                    "stage2b_checkpoint": os.path.abspath(args_cli.stage2b_checkpoint),
                    "stage2b_base_checkpoint": os.path.abspath(base_2b_ckpt) if base_2b_ckpt else "",
                    "v_reach": v_reach,
                    "t_react": t_react,
                }
            )
            save_stage3_checkpoint(
                path,
                lambda temporary: orig_save(temporary, infos=merged),
                vec_env.pool.state_dict(),
                capture_training_state(vec_env, int(runner.current_learning_iteration)),
            )
            _prune_old_checkpoints(log_dir, args_cli.keep_checkpoints)

        runner.save = save_with_pool
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=False)

        physx_errs = []
        for line in log_reader:
            low = line.lower()
            if ("[error]" in low and ("[omni.physx" in low or "cuda" in low)) or "buffer overflow" in low or "out of memory" in low:
                physx_errs.append(line.strip())
        summary = {
            "stage": "Stage4-V2Pro",
            "num_envs": int(args_cli.num_envs),
            "max_iterations": int(agent_cfg.max_iterations),
            "wall_seconds": round(time.perf_counter() - t0, 1),
            "physx_errors": len(physx_errs),
        }
        Path(log_dir, "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[Stage4-V2Pro DONE in {summary['wall_seconds']}s | physx_errors={len(physx_errs)}]", flush=True)
    finally:
        raw_env.close()
        log_reader.close()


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
    os._exit(rc)
