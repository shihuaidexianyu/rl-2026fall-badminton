# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gymnasium registration: ``BadmintonLab-Game-Play`` (evaluation, two players) and ``BadmintonLab-Game-Play-Train``
(one learner, the opponent stands still)."""

import gymnasium as gym

gym.register(
    id="BadmintonLab-Game-Play",
    entry_point=f"{__name__}.dual_agent_env:DualAgentBadmintonEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_agent_env_cfg:DualAgentBadmintonEnvCfg",
    },
)

gym.register(
    id="BadmintonLab-Game-Play-Train",
    entry_point=f"{__name__}.training_env:DualAgentBadmintonTrainEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.training_env:DualAgentBadmintonTrainEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)
