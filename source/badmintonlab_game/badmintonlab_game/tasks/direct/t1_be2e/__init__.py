"""Gym registration for clean-sheet T1 be2e Stage 1 & Stage 2 tasks (lazy strings; Isaac-free import)."""

import gymnasium as gym

_PKG = __name__

_TASKS = (
    ("T1-Be2e-Loco-v0", "be2e_env:T1Be2eEnv", "be2e_env_cfg:T1Be2eLocoEnvCfg", "agents:Be2eLocoPPORunnerCfg"),
    ("T1-Be2e-LocoFast-v0", "be2e_env:T1Be2eEnv", "be2e_env_cfg:T1Be2eLocoFastEnvCfg", "agents:Be2eLocoPPORunnerCfg"),
    ("T1-Be2e-LocoSpeed-v0", "be2e_env:T1Be2eEnv", "be2e_env_cfg:T1Be2eLocoSpeedEnvCfg", "agents:Be2eLocoPPORunnerCfg"),
    (
        "T1-Be2e-LocoReady-v0",
        "be2e_env:T1Be2eEnv",
        "be2e_env_cfg:T1Be2eLocoReadyEnvCfg",
        "agents:Be2eLocoReadyPPORunnerCfg",
    ),
    (
        "T1-Be2e-LocoSpeedFast-v0",
        "be2e_env:T1Be2eEnv",
        "be2e_env_cfg:T1Be2eLocoSpeedFastEnvCfg",
        "agents:Be2eLocoPPORunnerCfg",
    ),
    (
        "T1-Be2e-LocoSprintFast-v0",
        "be2e_env:T1Be2eEnv",
        "be2e_env_cfg:T1Be2eLocoSprintFastEnvCfg",
        "agents:Be2eSprintPPORunnerCfg",
    ),
    ("T1-Be2e-S1bEval-v0", "be2e_env:T1Be2eEnv", "be2e_env_cfg:T1Be2eS1bEvalEnvCfg", "agents:Be2eLocoPPORunnerCfg"),
    ("T1-Be2e-Hit2A-v0", "be2e_hit_env:T1Be2eHitEnv", "be2e_env_cfg:T1Be2eHit2AEnvCfg", "agents:Be2eHitPPORunnerCfg"),
    (
        "T1-Be2e-Hit2AFast-v0",
        "be2e_hit_env:T1Be2eHitEnv",
        "be2e_env_cfg:T1Be2eHit2AFastEnvCfg",
        "agents:Be2eHitPPORunnerCfg",
    ),
    ("T1-Be2e-Hit2B-v0", "be2e_hit_env:T1Be2eHitEnv", "be2e_env_cfg:T1Be2eHit2BEnvCfg", "agents:Be2eHitPPORunnerCfg"),
    (
        "T1-Be2e-Hit2BFast-v0",
        "be2e_hit_env:T1Be2eHitEnv",
        "be2e_env_cfg:T1Be2eHit2BFastEnvCfg",
        "agents:Be2eHitPPORunnerCfg",
    ),
    (
        "T1-Be2e-Hit2BPolish-v0",
        "be2e_hit_env:T1Be2eHitEnv",
        "be2e_env_cfg:T1Be2eHit2BPolishEnvCfg",
        "agents:Be2eHitPolishPPORunnerCfg",
    ),
    ("T1-Be2e-Hit2C-v0", "be2e_hit_env:T1Be2eHitEnv", "be2e_env_cfg:T1Be2eHit2CEnvCfg", "agents:Be2eHit2CPPORunnerCfg"),
    (
        "T1-Be2e-Hit2CFast-v0",
        "be2e_hit_env:T1Be2eHitEnv",
        "be2e_env_cfg:T1Be2eHit2CFastEnvCfg",
        "agents:Be2eHit2CPPORunnerCfg",
    ),
    (
        "T1-Be2e-SelfPlay-v0",
        "badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env:DualAgentBadmintonEnv",
        "selfplay_cfg:T1Be2eSelfPlayEnvCfg",
        "selfplay_cfg:Be2eTacticalPPORunnerCfg",
    ),
)

for _task_id, _entry, _env_cfg, _agent_cfg in _TASKS:
    gym.register(
        id=_task_id,
        entry_point=_entry if "." in _entry else f"{_PKG}.{_entry}",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{_PKG}.{_env_cfg}",
            "rsl_rl_cfg_entry_point": f"{_PKG}.{_agent_cfg}",
        },
    )
