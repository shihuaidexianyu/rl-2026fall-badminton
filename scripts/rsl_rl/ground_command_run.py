"""训练结束/存档时主动落盘；不依赖常驻模型轮询。"""

import hashlib
import json
import math
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


def engine_errors(text):
    """底层物理错误不能被Python exit=0或有限张量掩盖。"""
    return [line for line in text.splitlines() if re.search(
        r"PhysX error:|(?:patch|contact|pair|collision).*buffer.*overflow|"
        r"\[Error\].*\[omni\.physx|CUDA error:|CUDA.*illegal memory|device-side assert|Traceback \(most recent call last\)",
        line, re.IGNORECASE)]


class EngineLogGuard:
    def __init__(self, path):
        if not path:
            raise RuntimeError("缺少本进程Kit日志路径，不能验证物理引擎状态")
        self.path = Path(path)
        self.offset = 0

    def check(self):
        with self.path.open(errors="replace") as file:
            file.seek(self.offset)
            errors = engine_errors(file.read())
            self.offset = file.tell()
        if errors:
            raise RuntimeError("物理引擎错误，拒绝验收/接续：" + " | ".join(errors[:3]))


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def source_hashes():
    root = Path(__file__).resolve().parents[2]
    # 新训练记录完整源依赖，不能漏掉球拍/奖励/碰撞/执行器等间接导入。
    paths = list(root.glob("source/**/*.py")) + list((root / "scripts/rsl_rl").glob("*.py"))
    paths += [p for p in (root / 'robots').rglob('*') if p.is_file()]
    # 外部bl-train真实入口单独签名，队列启动时再次比对。
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}


def legacy_source_hashes():
    """历史口径仅供追溯；新队列不使用不完整依赖表。"""
    root = Path(__file__).resolve().parents[2]
    paths = list(root.glob("source/**/ground_command*.py"))
    paths += list((root / "scripts/rsl_rl").glob("*ground_command*.py"))
    paths += [root / "scripts/rsl_rl/queue_ground_learning.py"]
    paths += [root / "scripts/rsl_rl/queue_ground_reward_ab.py"]
    paths += list((root / "scripts/rsl_rl").glob("*ground_persistent*.py"))
    paths += [root / "scripts/rsl_rl/start_ground_revised_queue.py"]
    paths += [root / "scripts/rsl_rl/train.py"]
    task = root / "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game"
    paths += [task / name for name in ("__init__.py", "player_cfg.py", "agents/rsl_rl_ground_cfg.py", "badminton_scene_cfg.py",
                                      "dual_agent_env_cfg.py", "footwork_env_cfg.py")]
    paths += [root / "source/badmintonlab_game/badmintonlab_game/assets/robots/booster.py"]
    paths += [root / "robots/T1/T1_23dof.urdf"]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def runtime_provenance(expected_root=None):
    """记录并可选强制实际导入路径，防止worktree脚本混入主仓库editable包。"""
    import sys
    import badmintonlab_game
    from badmintonlab_game.tasks.manager_based.badmintonlab_game import (
        pipeline_cfg, pipeline_env, pipeline_spec, pipeline_terms, ground_command_policy)
    modules = {'badmintonlab_game': badmintonlab_game, 'pipeline_cfg': pipeline_cfg,
               'pipeline_env': pipeline_env, 'pipeline_spec': pipeline_spec,
               'pipeline_terms': pipeline_terms, 'ground_command_policy': ground_command_policy,
               'train_or_check_entry': sys.modules.get('__main__')}
    if any('recovery_' in name for name in sys.modules):
        for short in ('recovery_cfg', 'recovery_env', 'recovery_spec', 'recovery_state', 'recovery_terms'):
            name = 'badmintonlab_game.tasks.manager_based.badmintonlab_game.' + short
            if name in sys.modules:
                modules[short] = sys.modules[name]
    for short in ('strict_hold_cfg', 'strict_hold_env', 'strict_hold_state'):
        name = 'badmintonlab_game.tasks.manager_based.badmintonlab_game.' + short
        if name in sys.modules:
            modules[short] = sys.modules[name]
    paths = {name: str(Path(module.__file__).resolve()) for name, module in modules.items()
             if module is not None and getattr(module, '__file__', None)}
    if expected_root is not None:
        root = Path(expected_root).resolve()
        for name, path in paths.items():
            if not Path(path).is_relative_to(root):
                raise RuntimeError(f'运行源码越出获批工作树: {name}={path}')
    return {'root': str(Path(expected_root).resolve()) if expected_root else None,
            'python': sys.executable, 'modules': paths}


def physics_signature(env):
    """检查真实仿真步长与已实例化执行器，防止单机课程覆盖官方配置。"""
    dt = float(env.sim.get_physics_dt())
    control = float(env.step_dt)
    if not (math.isclose(dt, .001, abs_tol=1e-9) and env.cfg.decimation == 20
            and math.isclose(control, .02, abs_tol=1e-9)):
        raise RuntimeError(f"训练物理未对齐官方1ms/50Hz：{dt=}, {control=}, decimation={env.cfg.decimation}")
    delays = {name: [act.cfg.min_delay, act.cfg.max_delay] for name, act in env.robot.actuators.items()}
    if set(delays) != {"arms", "waist", "legs", "feet", "head"} or any(v != [10, 40] for v in delays.values()):
        raise RuntimeError(f"执行器延迟未保持10–40ms：{delays}")
    return {"physics_dt_s": dt, "control_dt_s": control, "decimation": env.cfg.decimation,
            "actuator_delay_steps": delays, "actuator_delay_s": [.01, .04], "upstream_commit": "a5e0780"}


def attach_progress(runner, env, log_dir, resume_path=None, completion_file=None, operation_id=None):
    start = time.monotonic()
    prior_steps = 0
    prior_updates = 0
    if resume_path:
        previous = torch.load(resume_path, map_location="cpu", weights_only=False).get("infos") or {}
        previous = previous.get("ground_progress", {})
        prior_steps = previous.get("cumulative_environment_steps", 0)
        prior_updates = previous.get("completed_updates", 0)
        # 保存RNG用于审计；恢复为新回合，绝不声称物理状态精确续接。
    completed_updates = 0
    local_checkpoints = {"0": str(resume_path)} if hasattr(env, "recovery_report") else {}
    def tensor_hashes():
        state = runner.alg.policy.state_dict()
        result = {}
        for prefix in ("actor", "critic", "log_std"):
            digest = hashlib.sha256()
            for name, value in sorted(state.items()):
                if name == prefix or name.startswith(prefix + "."):
                    digest.update(name.encode())
                    digest.update(value.detach().cpu().contiguous().numpy().tobytes())
            result[prefix] = digest.hexdigest()
        return result
    initial_hashes = tensor_hashes()
    update = runner.alg.update

    def counted_update():
        nonlocal completed_updates
        env.ground_engine_guard.check()
        result = update()
        completed_updates += 1
        return result

    runner.alg.update = counted_update
    hashes = source_hashes()
    runtime = runtime_provenance(Path(__file__).resolve().parents[2] if operation_id else None)
    physics = physics_signature(env)
    checkpoint_path = None

    def report(state, error=None):
        elapsed = time.monotonic() - start
        steps = int(env.control_steps_executed * env.num_envs)
        current_hashes = tensor_hashes()
        data = {
            "time_cst": datetime.now().astimezone().isoformat(), "state": state,
            "operation_id": operation_id,
            "scope": env.cfg.implementation_scope, "formal_training_ready": False,
            "stage": env.cfg.ground_stage, "num_envs": env.num_envs,
            "recovery_report": env.recovery_report() if hasattr(env, "recovery_report") else None,
            "local_checkpoints": dict(local_checkpoints),
            "learning_rate_restore": getattr(env, "learning_rate_restore", None),
            "algorithm_learning_rate": float(runner.alg.learning_rate),
            "optimizer_learning_rates": [float(g['lr']) for g in runner.alg.optimizer.param_groups],
            "pipeline_lesson": getattr(env.cfg, "pipeline_lesson", None),
            "pipeline_replay": getattr(env.cfg, "pipeline_replay", False),
            "pipeline_replay_report": (env.pipeline_replay_report() if hasattr(env, "pipeline_replay_report") else None),
            "critic_interface_version": env.cfg.critic_interface_version,
            "hold_reward_version": env.cfg.hold_reward_version,
            "physics": physics,
            "initial_pose_scale": env.cfg.initial_pose_scale,
            "initial_yaw_range": env.cfg.initial_yaw_range,
            "hold_time_range": list(env.cfg.hold_time_range),
            "policy_interface": getattr(env.cfg, "critic_interface_version", None),
            "hold_windows": getattr(env.cfg, "hold_windows", None),
            "hold_window_weights": getattr(env.cfg, "hold_window_weights", None),
            "lineage_origin": "random_initialization" if not resume_path else "checkpoint_continuation",
            "hold_revision": getattr(env, "hold_revision_report", None),
            "environment_steps_this_process": steps,
            "cumulative_environment_steps": prior_steps + steps,
            "completed_updates": prior_updates + completed_updates,
            "completed_updates_this_process": completed_updates,
            "elapsed_seconds": elapsed, "environment_steps_per_second": steps / max(elapsed, 1e-6),
            "outcomes_total_success_fall": env.outcome_counts.tolist(),
            "source_sha256": hashes, "runtime_provenance": runtime,
            "normalization": "fixed_per_channel_identity_after_physical_scale",
            "tensor_hashes": current_hashes, "initial_tensor_hashes": initial_hashes,
            "actor_changed_since_start": current_hashes["actor"] != initial_hashes["actor"],
            "checkpoint": checkpoint_path, "resume_source": resume_path,
            "resume_semantics": "new_episodes_optimizer_restored_rng_logged_not_bitwise_sim_resume",
            "error": error,
            "training_pid": os.getpid(),
            "process_start_ticks": Path(f"/proc/{os.getpid()}/stat").read_text().split()[21],
            "engine_log_path": str(env.ground_engine_guard.path),
            "run_name": Path(log_dir).name[20:],
        }
        atomic_json(Path(log_dir) / "ground_progress.json", data)
        if completion_file and state in ("completed", "failed"):
            atomic_json(completion_file, data)
        return data

    save = runner.save

    def save_with_progress(path, infos=None):
        nonlocal checkpoint_path
        env.ground_engine_guard.check()
        checkpoint_path = str(path)
        data = report("checkpoint")
        info = dict(infos or {})
        info["ground_progress"] = data
        info["rng"] = {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                       "numpy": np.random.get_state(), "python": random.getstate()}
        save(path, info)

    runner.save = save_with_progress
    if hasattr(env, 'recovery_report'):
        original_log = runner.log
        def log_with_local_milestone(locs, *args, **kwargs):
            original_log(locs, *args, **kwargs)
            if completed_updates in (24, 48, 72, 95, 300) and str(completed_updates) not in local_checkpoints:
                path = str(Path(log_dir) / f'model_{runner.current_learning_iteration}.pt')
                local_checkpoints[str(completed_updates)] = path
                runner.save(path)
        runner.log = log_with_local_milestone
    report("started")
    return report
