"""注册当前训练任务；物理目录为 code，导入名为 badmintonlab_game。"""

import gymnasium as gym

gym.register(
    id="BadmintonLab-Pipeline-v4",
    entry_point="badmintonlab_game.env:PipelineEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "badmintonlab_game.config:PipelineCfg",
        "rsl_rl_cfg_entry_point": "badmintonlab_game.config:PipelinePPORunnerCfg",
    },
)

from . import legacy  # noqa: E402, F401
