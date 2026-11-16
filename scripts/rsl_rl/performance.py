"""公共运行调优：按容器CPU配额限制Kit线程，保留显式用户设置。"""
import os
from pathlib import Path


def available_cpu_cores():
    count = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    quota = Path('/sys/fs/cgroup/cpu.max')
    if quota.exists():
        maximum, period = quota.read_text().split()
        if maximum != 'max':
            count = min(count, max(1, int(maximum)//int(period)))
    return count


def add_performance_args(parser):
    cores = available_cpu_cores()
    parser.add_argument('--sim_threads', type=int, default=min(16, cores),
                        help='Kit/TBB工作线程数；默认按容器配额取至多16。显式kit_args设置优先。')
    parser.add_argument('--physics_threads', type=int, default=min(4, max(0, cores-1)),
                        help='PhysX CPU工作线程数；默认按容器配额取至多4。显式kit_args设置优先。')
    parser.add_argument('--actuator_backend', choices=('torch', 'warp'), default=None,
                        help='执行器数学后端；warp融合PD及速度限矩，物理与延迟保持相同。')


def configure_launcher(args):
    additions = []
    settings = {}
    if args.sim_threads is not None:
        if args.sim_threads < 1:
            raise ValueError('--sim_threads必须为正整数')
        settings['/plugins/carb.tasking.plugin/threadCount'] = args.sim_threads
        settings['/plugins/omni.tbb.globalcontrol/maxThreadCount'] = args.sim_threads
    if args.physics_threads is not None:
        if args.physics_threads < 0:
            raise ValueError('--physics_threads不能为负')
        settings['/persistent/physics/numThreads'] = args.physics_threads
    existing = getattr(args, 'kit_args', '') or ''
    effective = {}
    import shlex
    tokens = shlex.split(existing)
    for key, value in settings.items():
        explicit = next((token.split('=', 1)[1] for token in reversed(tokens)
                         if token.startswith(f'--{key}=')), None)
        if explicit is None:
            additions.append(f'--{key}={value}')
        effective[key] = value if explicit is None else explicit
    args.kit_args = ' '.join([existing, *additions]).strip()
    return dict(cpu_quota_cores=available_cpu_cores(), sim_threads=args.sim_threads,
                physics_threads=args.physics_threads, actuator_backend=args.actuator_backend,
                kit_args=args.kit_args, effective_kit_settings=effective)


def configure_actuators(env_cfg, backend):
    settings = {}
    # 单机和双机共用Booster配置；仅修改支持该接口的执行器。
    for name, asset in vars(env_cfg.scene).items():
        for group, actuator in getattr(asset, 'actuators', {}).items():
            if hasattr(actuator, 'compute_backend'):
                if backend is not None:
                    actuator.compute_backend = backend
                settings[f'{name}.{group}'] = dict(backend=actuator.compute_backend,
                    fast_delay=actuator.use_fast_delay_buffer)
    return settings
