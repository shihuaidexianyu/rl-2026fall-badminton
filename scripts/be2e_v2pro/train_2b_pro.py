"""Production V2-Pro L1 Stage 2 (2B-Pro) & Stage 3 (2C-Pro Whole-Body Synergy) Trainer.

Strictly 1 ms x 20 eval-play physics with:
  - Continuous 0.35-2.00 m optimal intercept & 5-frame local trajectory strip (35-D) + 5-D opt_feat
  - Dual-Stream 1D-Conv V2ProStage2BFlatActor plugged into 3-Head Multi-Critic PPO
  - Widened +-0.90 m / +-95 deg 4D lower-body offset + height-linked lunge (0.54-0.70 m)
  - Active Head-1 Foot Capture-Point safety belt preventing stability regression during swings

Usage (single process, 16,384 envs):
  Stage 2 (2B-Pro striking, frozen 2A-Pro):
    python -u scripts/be2e_v2pro/train_2b_pro.py \
      --stage2a_checkpoint logs/v2pro/s1b_2a_pro_1ms/model_599.pt \
      --num_envs 16384 --max_iterations 2000 --seed 20261211 \
      --log_dir logs/v2pro/s2_2b_pro_1ms

  Stage 3 (2C-Pro whole-body synergy, dual-frozen base 2A-Pro + 2B-Pro with zero-init bounded 25-D adapter):
    python -u scripts/be2e_v2pro/train_2b_pro.py \
      --stage2a_checkpoint logs/v2pro/s1b_2a_pro_1ms/model_599.pt \
      --stage2b_base_checkpoint logs/v2pro/s2_2b_pro_1ms/model_1999.pt \
      --upper_residual_scale 0.25 --offset_residual_scale 0.25 --leg_residual_scale 0.25 \
      --num_envs 16384 --max_iterations 800 --seed 20261212 \
      --log_dir logs/v2pro/s3_2c_pro_1ms
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "source/badmintonlab_game"))
sys.path.insert(0, str(REPO / "scripts/be2e"))
sys.path.insert(0, str(REPO / "scripts/rsl_rl"))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--stage2a_checkpoint", required=True, help="Frozen verified Stage 2A-Pro checkpoint (.pt)")
parser.add_argument("--reward_mode", choices=("minimal", "legacy"), default="minimal", help="minimal = M2-Strike 6-term 4-pillar verified reward; legacy = 21-term wrapper")
parser.add_argument("--stage2b_base_checkpoint", default="", help="Optional frozen Stage 2B-Pro base for Stage 2C-Pro")
parser.add_argument("--upper_residual_scale", type=float, default=0.0)
parser.add_argument("--offset_residual_scale", type=float, default=0.0)
parser.add_argument("--leg_residual_scale", type=float, default=0.0)
parser.add_argument("--num_envs", type=int, default=16384)
parser.add_argument("--max_iterations", type=int, default=2000)
parser.add_argument("--save_interval", type=int, default=100)
parser.add_argument("--keep_checkpoints", type=int, default=6)
parser.add_argument("--seed", type=int, default=20261211)
parser.add_argument("--num_threads", type=int, default=16)
parser.add_argument("--log_dir", required=True)
parser.add_argument("--init_checkpoint", default=None)
parser.add_argument("--resume", default=None)
parser.add_argument(
    "--std_profile",
    choices=("default", "polish", "explore", "residual", "residual_polish", "dual_residual", "joint_whole_body"),
    default=None,
)
parser.add_argument(
    "--joint_whole_body",
    action="store_true",
    help="True whole-body Stage 2C: unfreeze BOTH Stage 2A (12-D legs) + Stage 2B (13-D upper+offset) end-to-end with zero residual adapter!",
)
parser.add_argument(
    "--stage2a_lr_mult",
    type=float,
    default=0.20,
    help="Differential Adam LR multiplier for unfrozen Stage 2A leg actor relative to Stage 2B in --joint_whole_body mode.",
)
parser.add_argument(
    "--stretch_profile",
    action="store_true",
    help="Enable match-realistic stretch feeder (25%% over-limit lunges, 50%% center spawn, opposite-quadrant 2-shot rallies).",
)
parser.add_argument(
    "--v_reach_l0",
    type=float,
    default=None,
    help="Optional decoupled L0 continuous intercept v_reach (m/s) saved in checkpoint infos (default: feeder_cruise_speed).",
)
parser.add_argument("--lr", type=float, default=None)
parser.add_argument("--entropy_coef", type=float, default=None)
parser.add_argument(
    "--init_receive_dist",
    type=float,
    default=None,
    help="Optional override for initial receive distance curriculum (e.g. 5.80 when warm-starting from full-court 2B).",
)
parser.add_argument(
    "--feeder_cruise_speed",
    type=float,
    default=1.75,
    help="Calibrated frozen-Stage-2A average chase speed (m/s) for R_reach(t_f) envelope; measure after Stage 1 finishes!",
)
parser.add_argument(
    "--feeder_react_s",
    type=float,
    default=0.32,
    help="Calibrated launch+swing reaction margin (s) for R_reach(t_f) envelope.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args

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
import carb.settings  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from badmintonlab_game.be2e.network import build_ln_mlp, infer_ln_mlp_hidden_dims  # noqa: E402
from badmintonlab_game.be2e.pipeline import interrupt_on_termination  # noqa: E402
from badmintonlab_game.be2e.ppo import Be2eVecEnv  # noqa: E402
from badmintonlab_game.be2e_v2.multi_critic_ppo import install_v2_ppo_classes  # noqa: E402
from badmintonlab_game.be2e_v2.obs_2b import (  # noqa: E402
    STAGE2B_ACTION_DIM,
    STAGE2C_ACTION_DIM,
    per_stage2b_std_bounds,
)
from badmintonlab_game.be2e_v2.obs_v2 import STAGE2A_ACTOR_DIM  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import NUM_LEG_JOINTS  # noqa: E402
from badmintonlab_game.be2e_v2pro.stage2b_pro_env import (  # noqa: E402
    T1V2ProStage2BEnv,
    V2ProStage2BFlatActor,
    V2ProWholeBodyJointActor,
    make_stage2b_pro_env_cfg,
)
from badmintonlab_game.tasks.direct.t1_be2e_v2.agents import (  # noqa: E402
    V2Stage2BPPORunnerCfg,
    V2Stage2CPPORunnerCfg,
)
from console_runner import ConsoleOnPolicyRunner  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402

torch.set_num_threads(max(1, int(args_cli.num_threads)))
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
install_v2_ppo_classes()


class V2ProOnPolicyRunner(ConsoleOnPolicyRunner):
    def log(self, locs: dict, width: int = 80, pad: int = 35) -> None:
        ep_infos = locs.get("ep_infos") or []
        if ep_infos:
            groups: dict[str, list[torch.Tensor]] = {}
            for info in ep_infos:
                for key, value in info.items():
                    t = torch.as_tensor(value, device=self.device).reshape(-1)
                    if t.numel() > 0:
                        groups.setdefault(key, []).append(t.float())
            merged = {k: torch.cat(vals).mean() for k, vals in groups.items()}
            locs = {**locs, "ep_infos": [merged]}
        super().log(locs, width=width, pad=pad)


def _prune_old_checkpoints(log_dir: str, keep: int) -> None:
    if keep <= 0:
        return
    numbered = []
    for path in glob.glob(os.path.join(log_dir, "model_*.pt")):
        m = re.search(r"model_(\d+)\.pt$", os.path.basename(path))
        if m:
            numbered.append((int(m.group(1)), path))
    numbered.sort()
    for it_num, path in numbered[:-keep]:
        for target in (
            path,
            os.path.join(log_dir, f"model_{it_num}_2a.pt"),
            os.path.join(log_dir, f"model_{it_num}_2b.pt"),
        ):
            try:
                if os.path.exists(target):
                    os.remove(target)
            except OSError:
                pass


def _load_trainable_stage2a_actor(ckpt_path: str, device: torch.device) -> nn.Module:
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"]
    actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
    hdims = infer_ln_mlp_hidden_dims(actor_sd, prefix="")
    actor = build_ln_mlp(STAGE2A_ACTOR_DIM, NUM_LEG_JOINTS, hdims, activation="elu").to(device)
    actor.load_state_dict(actor_sd, strict=True)
    return actor


def _joint_whole_body_std_bounds() -> tuple[list[float], list[float], list[float]]:
    # 9 upper + 4 offset + 12 legs: tight leg exploration keeps 2A locomotion crisp while enabling agile lunges!
    init_s = [0.16] * 9 + [0.12] * 4 + [0.08] * 12
    min_s = [0.04] * 9 + [0.03] * 4 + [0.025] * 12
    max_s = [0.30] * 9 + [0.22] * 4 + [0.14] * 12
    return init_s, min_s, max_s


def main() -> None:
    t0 = time.perf_counter()
    log_dir = Path(args_cli.log_dir).expanduser().resolve()
    log_dir.mkdir(parents=True, exist_ok=True)

    use_joint_wb = bool(args_cli.joint_whole_body)
    if use_joint_wb and not args_cli.resume and not args_cli.stage2b_base_checkpoint:
        raise ValueError("--joint_whole_body requires --stage2b_base_checkpoint (or --resume)")
    use_dual_res = (not use_joint_wb) and bool(args_cli.stage2b_base_checkpoint)
    use_leg_res = use_joint_wb or use_dual_res or (args_cli.leg_residual_scale > 0.0)
    action_dim = STAGE2C_ACTION_DIM if use_leg_res else STAGE2B_ACTION_DIM
    stage_tag = (
        "V2Pro-2C-WholeBodyJoint"
        if use_joint_wb
        else ("V2Pro-2C-DualRes" if use_dual_res else ("V2Pro-2C" if use_leg_res else "V2Pro-2B"))
    )

    env_cfg = make_stage2b_pro_env_cfg(
        stage2a_checkpoint=os.path.abspath(args_cli.stage2a_checkpoint),
        num_envs=int(args_cli.num_envs),
        reward_mode=args_cli.reward_mode,
        stage2b_base_checkpoint=os.path.abspath(args_cli.stage2b_base_checkpoint) if args_cli.stage2b_base_checkpoint else "",
        leg_residual_scale=0.0 if use_joint_wb else float(args_cli.leg_residual_scale),
        upper_residual_scale=0.0 if use_joint_wb else float(args_cli.upper_residual_scale),
        offset_residual_scale=0.0 if use_joint_wb else float(args_cli.offset_residual_scale),
        feeder_cruise_speed=float(args_cli.feeder_cruise_speed),
        feeder_react_s=float(args_cli.feeder_react_s),
        joint_whole_body=use_joint_wb,
        stretch_profile=bool(args_cli.stretch_profile),
        v_reach_l0=args_cli.v_reach_l0,
    )
    env_cfg.seed = int(args_cli.seed)
    env_cfg.log_dir = str(log_dir)
    if args_cli.init_receive_dist is not None:
        env_cfg.task.receive_dist_init = float(args_cli.init_receive_dist)

    agent_cfg = V2Stage2CPPORunnerCfg() if use_leg_res else V2Stage2BPPORunnerCfg()
    agent_cfg.seed = int(args_cli.seed)
    agent_cfg.max_iterations = int(args_cli.max_iterations)
    agent_cfg.save_interval = int(args_cli.save_interval)
    agent_cfg.experiment_name = "v2pro_s2_2b_pro" if not use_leg_res else "v2pro_s3_2c_pro"
    if use_joint_wb:
        agent_cfg.algorithm.head_adv_weights = (1.0, 0.30, 0.05)
        agent_cfg.algorithm.learning_rate = float(args_cli.lr) if args_cli.lr is not None else 1.8e-4
        agent_cfg.algorithm.max_actor_lr = 2.5e-4
        agent_cfg.algorithm.desired_kl = 0.012
        agent_cfg.algorithm.max_kl = 0.030
    elif use_leg_res:
        agent_cfg.algorithm.head_adv_weights = (1.0, 0.25, 0.04)
    if args_cli.lr is not None:
        agent_cfg.algorithm.learning_rate = float(args_cli.lr)
    if args_cli.entropy_coef is not None:
        agent_cfg.algorithm.entropy_coef = float(args_cli.entropy_coef)
    agent_cfg.algorithm.num_mini_batches = max(4, min(16, int(args_cli.num_envs) // 2048))
    if use_joint_wb:
        pass
    elif not use_leg_res and args_cli.init_checkpoint:
        agent_cfg.algorithm.max_actor_lr = 3.5e-4
        agent_cfg.algorithm.desired_kl = 0.015
        agent_cfg.algorithm.max_kl = 0.040
    elif not use_leg_res and int(args_cli.num_envs) >= 24576:
        agent_cfg.algorithm.max_actor_lr = 4.5e-4
        agent_cfg.algorithm.desired_kl = 0.025
        agent_cfg.algorithm.max_kl = 0.060
    elif use_leg_res:
        agent_cfg.algorithm.max_actor_lr = 4.5e-4
        agent_cfg.algorithm.desired_kl = 0.015
        agent_cfg.algorithm.max_kl = 0.040
    else:
        agent_cfg.algorithm.max_actor_lr = 3.5e-4
        agent_cfg.algorithm.desired_kl = 0.020
        agent_cfg.algorithm.max_kl = 0.050

    print(
        f"[{stage_tag}] reward={args_cli.reward_mode} envs={args_cli.num_envs} dt={env_cfg.sim.dt}x{env_cfg.decimation} "
        f"act_dim={action_dim} obs_dim={env_cfg.observation_space} iters={agent_cfg.max_iterations} log_dir={log_dir}",
        flush=True,
    )

    kit_log = Path(carb.settings.get_settings().get("/log/file"))
    log_reader = kit_log.open(encoding="utf-8", errors="replace")

    raw_env = T1V2ProStage2BEnv(cfg=env_cfg)
    try:
        vec_env = Be2eVecEnv(raw_env)
        runner = V2ProOnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=str(log_dir), device=str(raw_env.device))

        if use_joint_wb:
            # True Whole-Body Joint Stage 2C: unfreeze BOTH Stage 2A (legs) and Stage 2B (upper+offset) end-to-end!
            actor_2a = _load_trainable_stage2a_actor(env_cfg.stage2a_checkpoint, raw_env.device)
            actor_2b = V2ProStage2BFlatActor(action_dim=STAGE2B_ACTION_DIM).to(raw_env.device)
            if not args_cli.resume:
                base_sd = torch.load(env_cfg.stage2b_base_checkpoint, map_location=raw_env.device, weights_only=False)[
                    "model_state_dict"
                ]
                b_sd = {k[len("actor.") :]: v for k, v in base_sd.items() if k.startswith("actor.")}
                actor_2b.load_state_dict(b_sd, strict=True)
            joint_actor = V2ProWholeBodyJointActor(actor_2a, actor_2b).to(raw_env.device)
            runner.alg.policy.actor = joint_actor
            runner.alg.actor_params = runner.alg.policy.actor_parameters()
            lr_mult_2a = float(args_cli.stage2a_lr_mult)
            base_lr = float(runner.alg.actor_target_lr)
            p_2a = list(joint_actor.stage2a_actor.parameters())
            p_2a_ids = {id(p) for p in p_2a}
            p_2b_and_std = [p for p in runner.alg.actor_params if id(p) not in p_2a_ids]
            runner.alg.actor_optimizer = torch.optim.Adam(
                [
                    {"params": p_2b_and_std, "lr": base_lr, "lr_mult": 1.0},
                    {"params": p_2a, "lr": base_lr * lr_mult_2a, "lr_mult": lr_mult_2a},
                ]
            )
            runner.alg.optimizer.actor_opt = runner.alg.actor_optimizer
            print(
                f"[{stage_tag}] Unfroze BOTH Stage 2B ({sum(p.numel() for p in p_2b_and_std):,} params, lr={base_lr:.2e}) "
                f"and Stage 2A ({sum(p.numel() for p in p_2a):,} params, lr={base_lr * lr_mult_2a:.2e}, mult={lr_mult_2a:.2f}) "
                f"| stretch={args_cli.stretch_profile} cruise={args_cli.feeder_cruise_speed} v_reach_l0={raw_env.v_reach_l0}",
                flush=True,
            )
        else:
            # Swap default flat MLP actor for Dual-Stream 1D-Conv Trajectory Encoder Actor & rebuild actor optimizer!
            dual_actor = V2ProStage2BFlatActor(action_dim=action_dim).to(raw_env.device)
            if use_dual_res and not args_cli.resume and not args_cli.init_checkpoint:
                # Warm-start 1D-Conv trajectory encoder + trunk.0..8 features from frozen Stage 2B base,
                # and zero-init ONLY the final 128->25 linear head so Iter-0 has EXACT parity while learning 5-10x faster!
                base_sd = torch.load(env_cfg.stage2b_base_checkpoint, map_location=raw_env.device, weights_only=False)[
                    "model_state_dict"
                ]
                enc_sd = {
                    k[len("actor.") :]: v
                    for k, v in base_sd.items()
                    if k.startswith("actor.") and not k.startswith("actor.core.trunk.9.")
                }
                missing, unexpected = dual_actor.load_state_dict(enc_sd, strict=False)
                assert not unexpected, f"Unexpected keys warming Stage 2C encoder: {unexpected}"
                last_lin = dual_actor.core.trunk[-1]
                assert isinstance(last_lin, nn.Linear)
                nn.init.zeros_(last_lin.weight)
                nn.init.zeros_(last_lin.bias)
                print(
                    f"[{stage_tag}] Warm-started Dual-Stream encoder from Stage 2B base ({len(enc_sd)} tensors) "
                    f"+ zero-initialized 128->25 residual head (missing={missing})",
                    flush=True,
                )

            runner.alg.policy.actor = dual_actor
            runner.alg.actor_params = runner.alg.policy.actor_parameters()
            runner.alg.actor_optimizer = torch.optim.Adam(runner.alg.actor_params, lr=runner.alg.actor_target_lr)
            runner.alg.optimizer.actor_opt = runner.alg.actor_optimizer

        default_prof = (
            "joint_whole_body"
            if use_joint_wb
            else ("dual_residual" if use_dual_res else ("residual" if use_leg_res else ("polish" if args_cli.init_checkpoint else "default")))
        )
        std_profile = args_cli.std_profile or default_prof
        if std_profile == "joint_whole_body":
            init_s, min_s, max_s = _joint_whole_body_std_bounds()
        else:
            init_s, min_s, max_s = per_stage2b_std_bounds(std_profile, include_leg_residual=use_leg_res)
        if not args_cli.resume:
            runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=True)

        if args_cli.resume:
            print(f"[{stage_tag}] Resuming full state from {args_cli.resume}", flush=True)
            runner.load(args_cli.resume)
            if args_cli.lr is not None:
                lr_ov = float(args_cli.lr)
                runner.alg.learning_rate = lr_ov
                runner.alg.actor_target_lr = lr_ov
                runner.alg.optimizer.meta["actor_lr"] = lr_ov
                runner.alg.optimizer.meta["actor_target_lr"] = lr_ov
                for pg in runner.alg.actor_optimizer.param_groups:
                    pg["lr"] = lr_ov * float(pg.get("lr_mult", 1.0))
                print(f"[{stage_tag}] Overrode resumed actor LR -> {lr_ov:.5g}", flush=True)
            if args_cli.std_profile is not None:
                runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=False)
        elif args_cli.init_checkpoint:
            sd = torch.load(args_cli.init_checkpoint, map_location=raw_env.device, weights_only=False)["model_state_dict"]
            actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
            runner.alg.policy.actor.load_state_dict(actor_sd, strict=True)
            runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=True)
            runner.current_learning_iteration = 0
            print(f"[{stage_tag}] Warm-started Dual-Stream actor from {args_cli.init_checkpoint}", flush=True)

        orig_save = runner.save

        def save_and_prune(path: str, infos=None):
            merged = dict(infos) if isinstance(infos, dict) else {}
            merged.update(
                {
                    "arch": "v2pro_whole_body_joint_2c" if use_joint_wb else "v2pro_dual_stream_conv1d",
                    "residual_mode": (
                        "whole_body_joint"
                        if use_joint_wb
                        else ("dual_frozen" if use_dual_res else ("leg_only" if use_leg_res else "none"))
                    ),
                    "stage2a_checkpoint": env_cfg.stage2a_checkpoint,
                    "stage2b_base_checkpoint": "" if use_joint_wb else env_cfg.stage2b_base_checkpoint,
                    "init_stage2b_checkpoint": env_cfg.stage2b_base_checkpoint,
                    "upper_residual_scale": float(env_cfg.upper_residual_scale),
                    "offset_residual_scale": float(env_cfg.offset_residual_scale),
                    "leg_residual_scale": float(env_cfg.leg_residual_scale),
                    "v_reach": float(raw_env.v_reach_l0),
                    "t_react": float(raw_env.t_react_l0),
                    "feeder_cruise_speed": float(args_cli.feeder_cruise_speed),
                    "feeder_react_s": float(args_cli.feeder_react_s),
                    "stretch_profile": bool(args_cli.stretch_profile),
                    "stage2a_lr_mult": float(args_cli.stage2a_lr_mult) if use_joint_wb else 0.0,
                }
            )
            orig_save(path, infos=merged)
            if use_joint_wb and isinstance(runner.alg.policy.actor, V2ProWholeBodyJointActor):
                stem = path[:-3] if path.endswith(".pt") else path
                it_cur = int(getattr(runner, "current_learning_iteration", 0))
                sd_2a = {f"actor.{k}": v.detach().cpu() for k, v in runner.alg.policy.actor.stage2a_actor.state_dict().items()}
                sd_2b = {f"actor.{k}": v.detach().cpu() for k, v in runner.alg.policy.actor.stage2b_actor.state_dict().items()}
                torch.save(
                    {
                        "model_state_dict": sd_2a,
                        "iter": it_cur,
                        "infos": {
                            "arch": "v2pro_stage2a_joint_2c",
                            "init_stage2a_checkpoint": env_cfg.stage2a_checkpoint,
                            "joint_checkpoint": path,
                        },
                    },
                    f"{stem}_2a.pt",
                )
                torch.save(
                    {
                        "model_state_dict": sd_2b,
                        "iter": it_cur,
                        "infos": {
                            "arch": "v2pro_dual_stream_conv1d",
                            "residual_mode": "whole_body_joint",
                            "init_stage2b_checkpoint": env_cfg.stage2b_base_checkpoint,
                            "joint_checkpoint": path,
                            "v_reach": float(raw_env.v_reach_l0),
                            "t_react": float(raw_env.t_react_l0),
                            "feeder_cruise_speed": float(args_cli.feeder_cruise_speed),
                            "feeder_react_s": float(args_cli.feeder_react_s),
                        },
                    },
                    f"{stem}_2b.pt",
                )
            _prune_old_checkpoints(str(log_dir), args_cli.keep_checkpoints)

        runner.save = save_and_prune
        (log_dir / "params").mkdir(parents=True, exist_ok=True)
        dump_yaml(str(log_dir / "params/env.yaml"), env_cfg)
        dump_yaml(str(log_dir / "params/agent.yaml"), agent_cfg)

        interrupt_on_termination()
        runner.learn(num_learning_iterations=int(agent_cfg.max_iterations), init_at_random_ep_len=True)

        physx_errs = []
        for line in log_reader:
            low = line.lower()
            if ("[error]" in low and ("[omni.physx" in low or "cuda" in low)) or "buffer overflow" in low or "out of memory" in low:
                physx_errs.append(line.strip())
        summary = {
            "stage": stage_tag,
            "num_envs": int(args_cli.num_envs),
            "max_iterations": int(agent_cfg.max_iterations),
            "wall_seconds": round(time.perf_counter() - t0, 1),
            "physx_errors": len(physx_errs),
        }
        (log_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[{stage_tag} DONE in {summary['wall_seconds']}s | physx_errors={len(physx_errs)}]", flush=True)
        assert not physx_errs, f"PhysX errors detected: {physx_errs[:3]}"
    finally:
        raw_env.close()
        log_reader.close()


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        exit_code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
    os._exit(exit_code)
