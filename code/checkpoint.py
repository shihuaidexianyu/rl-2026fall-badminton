"""Saved configuration defaults for continuation and deterministic replay."""

from pathlib import Path

import yaml


class ConfigLoader(yaml.SafeLoader):
    """Isaac's YAML adds tuples and slices; no arbitrary Python constructors."""


ConfigLoader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node)))
ConfigLoader.add_constructor("tag:yaml.org,2002:python/object/apply:builtins.slice",
                             lambda loader, node: slice(*loader.construct_sequence(node)))


def saved_configs(checkpoint):
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"存档不存在：{checkpoint}")
    configs = []
    for name in ("env", "agent"):
        path = checkpoint.parent / "params" / f"{name}.yaml"
        if not path.is_file():
            raise FileNotFoundError(f"缺少续训/回放配置：{path}；请找回该存档对应的 params")
        with path.open() as stream:
            config = yaml.load(stream, Loader=ConfigLoader)
        if not isinstance(config, dict):
            raise ValueError(f"配置不是映射：{path}")
        configs.append(config)
    return configs


def initialize_optional_fields(config, data):
    """Populate saved optional leaves before Isaac's strict from_dict merge."""
    for key, value in data.items():
        if isinstance(config, dict):
            if key not in config:
                continue  # from_dict reports the unknown field below
            current = config[key]
        else:
            if not hasattr(config, key):
                continue
            current = getattr(config, key)
        if current is None and value is not None:
            if isinstance(value, dict):
                raise ValueError(f"无法恢复新增配置对象 {key}；请核对存档与当前配置结构")
            if isinstance(config, dict):
                config[key] = value
            else:
                setattr(config, key, value)
        elif isinstance(value, dict):
            initialize_optional_fields(current, value)


def install_saved_config(task, checkpoint):
    """Install defaults before Hydra composes this command's explicit overrides."""
    import gymnasium as gym

    env_data, agent_data = saved_configs(checkpoint)
    if task == "BadmintonLab-GaitTracking-v0":
        from .gait_tracking import GaitTrackingCfg, GaitTrackingRunnerCfg

        env, agent = GaitTrackingCfg(), GaitTrackingRunnerCfg()
    elif task == "BadmintonLab-GaitGoal-v0":
        from .gait_goal import GaitGoalCfg, GaitGoalRunnerCfg

        env, agent = GaitGoalCfg(), GaitGoalRunnerCfg()
    else:
        from .config import PipelineCfg, PipelinePPORunnerCfg

        env, agent = PipelineCfg(), PipelinePPORunnerCfg()
    initialize_optional_fields(env, env_data)
    initialize_optional_fields(agent, agent_data)
    # Manager resolution may have expanded these ids for a different env count;
    # asset paths and all physical/reward/course settings otherwise remain saved.
    env.from_dict(env_data)
    agent.from_dict(agent_data)
    spec = gym.spec(task)
    spec.kwargs["env_cfg_entry_point"] = env
    spec.kwargs["rsl_rl_cfg_entry_point"] = agent
    print(f"[INFO] 继承存档配置：{Path(checkpoint).resolve().parent / 'params'}；本次显式覆盖仍优先")
