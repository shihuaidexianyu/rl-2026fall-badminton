"""Gym registration for ``be2e_v2`` tasks (lazy strings; zero Isaac imports at package import)."""

import gymnasium as gym

_PKG = __name__

_TASKS = (
    (
        "T1-Be2eV2-Stage2AFast-v0",
        "stage2a_env:T1Be2eV2Stage2AEnv",
        "stage2a_cfg:T1Be2eV2Stage2AFastEnvCfg",
        "agents:V2Stage2AFastPPORunnerCfg",
    ),
    (
        "T1-Be2eV2-Stage2A-v0",
        "stage2a_env:T1Be2eV2Stage2AEnv",
        "stage2a_cfg:T1Be2eV2Stage2AEnvCfg",
        "agents:V2Stage2APolishPPORunnerCfg",
    ),
    (
        "T1-Be2eV2-Stage2B-v0",
        "stage2b_env:T1Be2eV2Stage2BEnv",
        "stage2b_cfg:T1Be2eV2Stage2BEnvCfg",
        "agents:V2Stage2BPPORunnerCfg",
    ),
    (
        "T1-Be2eV2-Stage2C-v0",
        "stage2b_env:T1Be2eV2Stage2BEnv",
        "stage2b_cfg:T1Be2eV2Stage2CEnvCfg",
        "agents:V2Stage2CPPORunnerCfg",
    ),
    (
        "T1-Be2eV2-SelfPlay-v0",
        "badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env:DualAgentBadmintonEnv",
        "selfplay_v2_cfg:T1Be2eV2SelfPlayEnvCfg",
        "selfplay_v2_cfg:V2Stage3PPORunnerCfg",
    ),
)

for _task_id, _entry, _env_cfg, _agent_cfg in _TASKS:
    _ep = _entry if "." in _entry.split(":")[0] else f"{_PKG}.{_entry}"
    gym.register(
        id=_task_id,
        entry_point=_ep,
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{_PKG}.{_env_cfg}",
            "rsl_rl_cfg_entry_point": f"{_PKG}.{_agent_cfg}",
        },
    )
