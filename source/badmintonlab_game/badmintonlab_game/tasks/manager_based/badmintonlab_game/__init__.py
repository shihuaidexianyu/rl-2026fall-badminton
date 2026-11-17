# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gymnasium registration: ``BadmintonLab-Game-Play`` (evaluation, two players) and ``BadmintonLab-Game-Play-Train``
(one learner, the opponent stands still)."""

from pathlib import Path

import gymnasium as gym

# Training implementation lives in the repository's flat code/ directory.
# Keep the registered task/import names while the existing evaluation assets stay here.
__path__.insert(0, str(Path(__file__).resolve().parents[6] / "code"))

gym.register(
    id="BadmintonLab-Game-Play",
    entry_point=f"{__name__}.dual_agent_env:DualAgentBadmintonEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_agent_env_cfg:DualAgentBadmintonEnvCfg",
    },
)

gym.register(
    id="BadmintonLab-Game-Command-Train",
    entry_point=f"{__name__}.command_env:CommandTrainEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.command_env:CommandTrainEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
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
