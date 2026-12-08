"""Collect complete first rallies, optionally branching at selected physical events.

A branch cold-starts with the source seed. Both policies always observe and act.
Only the selected receiver's Gaussian samples change at and after its fork.
"""

import argparse
import gzip
import runpy
import shutil
from pathlib import Path

import numpy as np
import torch
from outcome_training import active_joints, load_core, save_arrays


def collect(args):
    import badmintonlab_game.tasks  # noqa: F401 - register task
    import carb
    import gymnasium as gym
    from badmintonlab_game.be2e_v3.e2e_gru_policy import ACTION_CLIP_ABS, preprocess_raw_115_to_140
    from badmintonlab_game.be2e_v3.v2_teacher_gpu import CourtRawObsExtractor
    from isaaclab.managers import SceneEntityCfg
    from isaaclab_tasks.utils import parse_env_cfg

    task = "T1-Be2eV2-SelfPlay-v0"
    n = args.courts
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=n)
    if n < 128:
        # Same small-scene buffer allocation as the validated V8 league recorder.
        physx = cfg.sim.physx
        physx.gpu_max_rigid_patch_count = 131072
        physx.gpu_max_rigid_contact_count = 2097152
        physx.gpu_found_lost_pairs_capacity = 131072
        physx.gpu_found_lost_aggregate_pairs_capacity = 2097152
        physx.gpu_total_aggregate_pairs_capacity = 131072
        physx.gpu_collision_stack_size = 8388608
        physx.gpu_heap_capacity = 8388608
    cfg.seed = args.seed
    cfg.episode_length_s = 120.0
    for side in range(2):
        spawn = runpy.run_path(str(args.spawn_dir / f"player{side}_cfg.py"))
        if spawn["SIDE"] != side:
            raise ValueError("Wrong side in submitted spawn file")
        event = getattr(cfg.events, f"reset_robot_{side}_root")
        event.func = spawn["reset_own_robot_ready_pose"]
        event.params = dict(asset_cfg=SceneEntityCfg(f"robot_{side}"))
    kit = Path(carb.settings.get_settings().get("/log/file"))
    env = gym.make(task, cfg=cfg)
    try:
        base = env.unwrapped
        if not np.isclose(base.physics_dt, 0.001) or not np.isclose(base.step_dt, 0.02):
            raise ValueError("Expected 1 ms physics and 50 Hz control")
        base.defer_reset = True
        base.skip_manager_obs_rew = True
        extractor = CourtRawObsExtractor(base)
        core = load_core(args.policy)
        opponent = load_core(args.opponent)
        # Every fourth court has a frozen opponent. Alternate its physical side.
        frozen_side = np.where(np.arange(n) % 4 == 3, (np.arange(n) // 4) % 2, -1)
        if args.eval_leg is not None:
            frozen_side = (np.arange(n) + args.eval_leg) % 2
        hist = torch.from_numpy(frozen_side[:, None] == np.arange(2)[None, :]).flatten()
        h = torch.zeros(n * 2, core.hidden_dim)
        opp_h = h[hist].clone()
        prev = torch.zeros(n * 2, 23)
        joints = active_joints()
        std = core.action_std().detach()
        generator = torch.Generator().manual_seed(args.seed + 1000003)
        alternate = torch.Generator().manual_seed(args.seed + 7919 * (args.branch + 2))
        forks = torch.full((n, 2), 2**30)
        if args.cases:
            import json

            for case in json.loads(args.cases.read_text()):
                c, s = case["court"], case["side"]
                if hist[2 * c + s]:
                    raise ValueError("Cannot train the frozen opponent")
                forks[c, s] = case["start"]
        data = {k: [] for k in ("raw", "latent", "mean", "hit", "flags", "fell", "loser", "timeout", "done")}
        torch.manual_seed(args.seed)
        env.reset(seed=args.seed)
        reset = torch.ones(n, device=base.device, dtype=torch.bool)
        finished = np.zeros(n, dtype=bool)
        required = (forks < 2**30).any(1).numpy() if args.target_only else np.ones(n, dtype=bool)
        if not required.any():
            raise ValueError("No target court")
        with kit.open(errors="replace") as log, torch.inference_mode():

            def check_physics():
                for line in log:
                    if "[Error]" in line and ("physx" in line.lower() or "cuda" in line.lower()):
                        raise RuntimeError(line.strip())

            for t in range(int(base.max_episode_length) + 1):
                check_physics()
                raw = torch.stack([extractor.build_raw_115(s, reset) for s in range(2)], 1).cpu()
                obs = raw.reshape(n * 2, -1)
                prev = prev.masked_fill((obs[:, 114] > 0.5)[:, None], 0.0)
                if not torch.isfinite(obs).all():
                    raise FloatingPointError("Non-finite physical observation")
                x, rst = preprocess_raw_115_to_140(obs, prev)
                mean, h, _ = core.step_features(x, h, rst)
                if hist.any():
                    opp_mean, opp_h, _ = opponent.step_features(x[hist], opp_h, rst[hist])
                    mean[hist] = opp_mean
                noise = torch.randn(n * 2, 23, generator=generator)
                if args.cases:
                    change = (t >= forks).flatten()
                    alt = torch.randn(n * 2, 23, generator=alternate)
                    noise[change] = 0.0 if args.branch == -1 else alt[change]
                if args.eval_leg is not None:
                    noise.zero_()
                noise[hist] = 0.0  # Fixed, unassisted opponent; still closed loop.
                latent = mean.clone()
                latent[:, joints] += noise[:, joints] * std[joints]
                prev = latent.clamp(-ACTION_CLIP_ABS, ACTION_CLIP_ABS)
                _, _, term, trunc, _ = env.step(prev.reshape(n, 46).to(base.device))
                terminal = term | base.rally_resolved
                timeout = trunc & ~terminal
                reset = terminal | timeout
                fell = torch.stack(
                    [
                        ((robot.data.root_pos_w[:, 2] - base.scene.env_origins[:, 2]) < 0.45)
                        | (-robot.data.projected_gravity_b[:, 2] < np.cos(1.25))
                        for robot in (base._robots[0], base._robots[1])
                    ],
                    1,
                )
                flags = torch.stack(
                    [
                        base.shuttle_landed,
                        base.net_fault,
                        base.out_fault,
                        base.serve_height_fault,
                        base.double_hit_fault,
                        base.initial_hitter,
                    ],
                    1,
                )
                for key, value in (
                    ("raw", raw),
                    ("latent", latent.reshape(n, 2, 23)),
                    ("mean", mean.reshape(n, 2, 23)),
                    ("hit", base.just_hit),
                    ("flags", flags),
                    ("fell", fell),
                    ("loser", base.rally_loser),
                    ("timeout", timeout),
                    ("done", reset),
                ):
                    data[key].append(value.cpu().numpy().copy())
                finished |= reset.cpu().numpy()
                if finished[required].all():
                    break
                # Each court contributes only its first rally. Resetting finished courts
                # would add a batch-wide zero-time scene write on branch-dependent ticks.
                reset.zero_()
            if not finished[required].all():
                raise RuntimeError("Incomplete first rally")
            check_physics()
        archive = args.out.with_suffix(".kit.log.gz")
        with kit.open("rb") as engine, gzip.open(archive, "wb", compresslevel=3) as copy:
            shutil.copyfileobj(engine, copy)
        save_arrays(
            args.out,
            **{k: np.stack(v) for k, v in data.items()},
            frozen_side=frozen_side,
            seed=np.array(args.seed),
            kit=np.array(str(kit)),
        )
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "opponent", "spawn-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--kit-log", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--cases", type=Path)
    parser.add_argument(
        "--target-only", action="store_true", help="Stop when every selected rally has a referee result."
    )
    parser.add_argument("--eval-leg", type=int, choices=(0, 1))
    parser.add_argument("--branch", type=int, default=0)
    parser.add_argument("--courts", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    from isaaclab.app import AppLauncher

    kit_options = f"--/log/file={args.kit_log}" if args.kit_log else ""
    app = AppLauncher(headless=True, kit_args=kit_options).app
    try:
        torch.set_num_threads(2)
        collect(args)
    finally:
        app.close()
