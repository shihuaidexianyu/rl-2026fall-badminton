"""相同checkpoint/任务/物理的底层A/B；保存完整PPO计时和固定动作轨迹。"""
import argparse
import cProfile
import hashlib
import importlib.util
import json
import pstats
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'source/badmintonlab_game'))
from isaaclab.app import AppLauncher
from performance import add_performance_args, configure_actuators, configure_launcher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--task', default='BadmintonLab-Pipeline-v4',
                    help='通过任务注册表加载环境和PPO配置；可显式选择已注册的恢复/保持课。')
parser.add_argument('--num_envs', type=int, default=16384)
parser.add_argument('--mode', choices=('baseline', 'buffer', 'fused', 'optimized'), required=True)
parser.add_argument('--iterations', type=int, default=5)
parser.add_argument('--trajectory_steps', type=int, default=0)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--legacy_terms', type=Path, required=True)
parser.add_argument('--checkpoint', type=Path, required=True)
parser.add_argument('--profile', action='store_true')
add_performance_args(parser)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
process_started = time.perf_counter()
settings = configure_launcher(args)
app = AppLauncher(args).app
sys.path.insert(0, str(ROOT/'source/badmintonlab_game'))

import gymnasium as gym
import numpy as np
import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from rsl_rl.runners import OnPolicyRunner
from common import prepare_agent_cfg
import badmintonlab_game.tasks
from badmintonlab_game.tasks.manager_based.badmintonlab_game.ground_command_policy import register_runner_classes
from badmintonlab_game.tasks.manager_based.badmintonlab_game import pipeline_terms
from ground_command_run import source_hashes


def sync():
    torch.cuda.synchronize()


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = load_cfg_from_registry(args.task, 'env_cfg_entry_point')
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = 'cuda:0'
    cfg.seed = 45997
    backend = 'warp' if args.mode in ('fused','optimized') else 'torch'
    configure_actuators(cfg, backend)
    for actuator in cfg.scene.robot_0.actuators.values():
        actuator.use_fast_delay_buffer = args.mode != 'baseline'
    if args.mode != 'optimized':
        cfg.scene.feet_contact.history_length=3
        cfg.scene.feet_contact.track_air_time=True
    if args.mode in ('baseline','buffer'):
        spec = importlib.util.spec_from_file_location(pipeline_terms.__package__+'._perf_legacy_terms', args.legacy_terms)
        legacy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(legacy)
        pipeline_terms.actor_observation = legacy.actor_observation
        pipeline_terms.critic_observation = legacy.critic_observation
        cfg.observations.policy.observation.func = legacy.actor_observation
        cfg.observations.critic.observation.func = legacy.critic_observation
    agent = prepare_agent_cfg(load_cfg_from_registry(args.task, 'rsl_rl_cfg_entry_point'))
    agent.device = 'cuda:0'
    agent.num_steps_per_env = 24
    agent.algorithm.num_mini_batches = 32
    register_runner_classes()
    hashes = source_hashes()
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg))
    base = env.unwrapped
    report = dict(task=args.task, mode=args.mode, num_envs=args.num_envs, settings=settings,
        startup_build_s=time.perf_counter()-process_started, source_sha256=hashes,
        checkpoint=str(args.checkpoint), checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        imported_package=badmintonlab_game.__file__,
        physics=dict(dt=cfg.sim.dt, decimation=cfg.decimation, use_fabric=cfg.sim.use_fabric,
                     scene_query=cfg.sim.enable_scene_query_support,
                     feet_history=cfg.scene.feet_contact.history_length,
                     feet_track_air_time=cfg.scene.feet_contact.track_air_time,
                     actuators={k:dict(backend=a.cfg.compute_backend,fast_delay=a.cfg.use_fast_delay_buffer,
                         min_delay=a.cfg.min_delay,max_delay=a.cfg.max_delay) for k,a in base.robot.actuators.items()}),
        iterations=[], diagnostic_only=True, epochs=5, minibatches=32, rollout=24)
    monitor_file = (args.out/'gpu.csv').open('w')
    monitor = subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm',
        '--format=csv,noheader,nounits','-lms','500'],stdout=monitor_file,stderr=subprocess.DEVNULL)
    try:
        runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device='cuda:0')
        runner.disable_logs = True
        runner.alg.policy.ground_std_bounds = (cfg.action_std_min,cfg.action_std_max)
        runner.load(str(args.checkpoint))
        runner.alg.learning_rate=runner.alg.optimizer.param_groups[0]['lr']
        torch.manual_seed(45997)
        base.reset(seed=45997)
        obs = env.get_observations()
        if args.trajectory_steps:
            trajectories=[]
            with torch.inference_mode():
                for step in range(args.trajectory_steps):
                    action = runner.alg.policy.act_inference(obs)
                    obs,rewards,dones,extras=env.step(action)
                    trajectories.append(torch.cat((obs['policy'],obs['critic'],rewards[:,None],
                        dones[:,None].float(),base.robot.data.root_state_w,base.robot.data.joint_pos,
                        base.robot.data.applied_torque,base.scene.sensors['feet_contact'].data.net_forces_w.flatten(1)),dim=-1).clone())
                sync()
                trajectory=torch.stack(trajectories).cpu().numpy()
            np.save(args.out/'trajectory.npy',trajectory)
            report['trajectory']=dict(steps=args.trajectory_steps,shape=list(trajectory.shape),
                sha256=hashlib.sha256(trajectory.tobytes()).hexdigest(),finite=bool(np.isfinite(trajectory).all()))
        else:
            runner.train_mode()
            for iteration in range(args.iterations):
                sync();begin=time.perf_counter()
                with torch.inference_mode():
                    for _ in range(24):
                        action=runner.alg.act(obs)
                        obs,rewards,dones,extras=env.step(action)
                        runner.alg.process_env_step(obs,rewards,dones,extras)
                    sync();collection_end=time.perf_counter()
                    runner.alg.compute_returns(obs)
                losses=runner.alg.update()
                sync();end=time.perf_counter()
                row=dict(iteration=iteration,warmup=iteration==0,collection_s=collection_end-begin,
                    learning_s=end-collection_end,wall_s=end-begin,steps_s=24*args.num_envs/(end-begin),losses=losses)
                report['iterations'].append(row)
                print(json.dumps(dict(mode=args.mode,**row)),flush=True)
                (args.out/'measurements.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
            if args.profile:
                with torch.inference_mode():
                    action=runner.alg.policy.act_inference(obs)
                    cp=cProfile.Profile();cp.enable()
                    for _ in range(4):obs,*_=env.step(action)
                    sync();cp.disable()
                    with (args.out/'cpu_profile.txt').open('w') as output:
                        pstats.Stats(cp,stream=output).strip_dirs().sort_stats('cumtime').print_stats(70)
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA]) as tp:
                        obs,*_=env.step(action);sync()
                    averages=tp.key_averages()
                    (args.out/'torch_profile.txt').write_text(averages.table(sort_by='self_cpu_time_total',row_limit=65)
                        +'\n'+averages.table(sort_by='self_cuda_time_total',row_limit=45))
                    report['profile_counts']=[dict(key=e.key,count=e.count,self_cpu_us=e.self_cpu_time_total,
                        device_us=e.device_time_total) for e in averages if any(k in e.key for k in
                        ('item','local_scalar','nonzero','Synchronize','LaunchKernel'))]
        report['peak_torch_allocated_gb']=torch.cuda.max_memory_allocated()/1e9
        report['peak_torch_reserved_gb']=torch.cuda.max_memory_reserved()/1e9
        report['source_stable']=hashes==source_hashes()
        report['elapsed_s']=time.perf_counter()-process_started
        (args.out/'measurements.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print('BENCHMARK_COMPLETE',json.dumps({k:v for k,v in report.items() if k not in ('source_sha256',)}),flush=True)
    finally:
        monitor.terminate();monitor.wait(timeout=10);monitor_file.close()
        env.close()


if __name__=='__main__':
    try:
        main()
    finally:
        app.close()
