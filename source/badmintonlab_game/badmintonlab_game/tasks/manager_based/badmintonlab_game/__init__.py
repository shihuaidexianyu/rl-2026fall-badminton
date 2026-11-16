# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gymnasium registration for two-player badminton self-play."""

import gymnasium as gym

gym.register(
    id="BadmintonLab-Pipeline-v4-StrictHold",
    entry_point=f"{__name__}.strict_hold_env:StrictHoldEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.strict_hold_cfg:StrictHoldCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ground_cfg:PipelinePPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Pipeline-v4-S0c-Recovery",
    entry_point=f"{__name__}.recovery_env:RecoveryEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.recovery_cfg:RecoveryCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ground_cfg:PipelinePPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Pipeline-v4",
    entry_point=f"{__name__}.pipeline_env:PipelineEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.pipeline_cfg:PipelineCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ground_cfg:PipelinePPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Ground-Persistent-v3",
    entry_point=f"{__name__}.ground_command_persistent:PersistentGroundEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ground_command_persistent_cfg:PersistentGroundCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ground_cfg:PersistentGroundPPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Ground-Command-v2",
    entry_point=f"{__name__}.ground_command_env:GroundCommandEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ground_command_env_cfg:GroundCommandEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ground_cfg:GroundPPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Strike-Command",
    entry_point=f"{__name__}.strike_env:StrikeEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.strike_env_cfg:StrikeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkPPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Game",
    entry_point=f"{__name__}.dual_agent_env:DualAgentBadmintonEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_agent_env_cfg:DualAgentBadmintonEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 单机步法训练：发球机喂球，只要求按时到位（设计见 doc/10-步法训练设计.md）
gym.register(
    id="BadmintonLab-Footwork",
    entry_point=f"{__name__}.footwork_env:FootworkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.footwork_env_cfg:FootworkEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkPPORunnerCfg",
    },
)

# 对照组：策略观测不带历史、策略网络与上游基线相同
gym.register(
    id="BadmintonLab-Footwork-Small",
    entry_point=f"{__name__}.footwork_env:FootworkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.footwork_env_cfg:FootworkSmallEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkSmallPPORunnerCfg",
    },
)

# 修正线：建议的网络结构，加速度跟踪奖励、双足迈步奖励，课程改滑动平均并加细第 0、1 级之间（doc/10 §6.10）
gym.register(
    id="BadmintonLab-Footwork-Fix",
    entry_point=f"{__name__}.footwork_env:FootworkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.footwork_env_cfg:FootworkFixEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkPPORunnerCfg",
    },
)

# 建议的网络结构加 AMP 风格奖励（参考动作：站立、八方向步法）
gym.register(
    id="BadmintonLab-Footwork-AMP",
    entry_point=f"{__name__}.footwork_env:FootworkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.footwork_env_cfg:FootworkAmpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkAmpPPORunnerCfg",
    },
)
gym.register(
    id="BadmintonLab-Footwork-P1",
    entry_point=f"{__name__}.footwork_env:FootworkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.footwork_env_cfg:FootworkP1EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkPPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Footwork-P12",
    entry_point=f"{__name__}.footwork_env:FootworkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.footwork_env_cfg:FootworkP12EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkPPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Footwork-P123",
    entry_point=f"{__name__}.footwork_env:FootworkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.footwork_env_cfg:FootworkP123EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkPPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Footwork-L3",
    entry_point=f"{__name__}.footwork_env:FootworkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.footwork_env_cfg:FootworkL3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkPPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Footwork-L2",
    entry_point=f"{__name__}.footwork_env:FootworkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.footwork_env_cfg:FootworkL2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkPPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Footwork-P123-LCP",
    entry_point=f"{__name__}.footwork_env:FootworkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.footwork_env_cfg:FootworkP123EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkLcpPPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Footwork-M1a",
    entry_point=f"{__name__}.footwork_env:FootworkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.footwork_env_cfg:FootworkM1aEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkPPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Footwork-M1b",
    entry_point=f"{__name__}.footwork_env:FootworkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.footwork_env_cfg:FootworkM1bEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkPPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Footwork-M1c",
    entry_point=f"{__name__}.footwork_env:FootworkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.footwork_env_cfg:FootworkM1cEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkPPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Footwork-M1d",
    entry_point=f"{__name__}.footwork_env:FootworkEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.footwork_env_cfg:FootworkM1dEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkPPORunnerCfg",
    },
)

# M1-b 后续：相同功率基线、提前就绪、连续两次到位。
gym.register(
    id="BadmintonLab-Footwork-M1b-Control",
    entry_point=f"{__name__}.continuation_env:FootworkContinuationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.continuation_env_cfg:ContinuationControlCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkPPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Footwork-M1b-Time",
    entry_point=f"{__name__}.continuation_env:FootworkContinuationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.continuation_env_cfg:ContinuationTimeCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkPPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Footwork-M1b-Sequence",
    entry_point=f"{__name__}.continuation_env:FootworkContinuationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.continuation_env_cfg:ContinuationSequenceCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkPPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Footwork-M1b-Sequence-L4-Control",
    entry_point=f"{__name__}.continuation_env:FootworkContinuationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.continuation_env_cfg:SequenceL4ControlCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkPPORunnerCfg",
    },
)

gym.register(
    id="BadmintonLab-Footwork-M1b-Sequence-L4-Target",
    entry_point=f"{__name__}.continuation_env:FootworkContinuationEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.continuation_env_cfg:SequenceL4TargetCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_footwork_cfg:FootworkPPORunnerCfg",
    },
)
