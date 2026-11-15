"""注册训练任务；train.py / play.py 导入本模块后即可 gym.make。"""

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

gym.register(
    id="BadmintonLab-GaitTracking-v0",
    entry_point="badmintonlab_game.gait_tracking:GaitTrackingEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "badmintonlab_game.gait_tracking:GaitTrackingCfg",
        "rsl_rl_cfg_entry_point": "badmintonlab_game.gait_tracking:GaitTrackingRunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-GaitGoal-v0",
    entry_point="badmintonlab_game.gait_goal:GaitGoalEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "badmintonlab_game.gait_goal:GaitGoalCfg",
        "rsl_rl_cfg_entry_point": "badmintonlab_game.gait_goal:GaitGoalRunnerCfg",
    },
)
