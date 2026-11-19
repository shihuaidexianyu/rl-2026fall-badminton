"""Gymnasium registration of the single-robot T1 skill tasks (TODO Stage 0-1A)."""

import gymnasium as gym

_ENV = f"{__name__}.skill_env:T1SkillEnv"
_PPO = f"{__name__}.agents:SkillPPORunnerCfg"

for task_id, cfg_name in (
    ("T1-Skill-Move-v0", "T1SkillEnvCfg"),
    ("T1-Skill-MoveStop-v0", "T1MoveStopEnvCfg"),
    ("T1-Skill-SpeedProbe-v0", "T1SpeedProbeEnvCfg"),
    ("T1-Skill-S1b-v0", "T1S1bEvalEnvCfg"),
    ("T1-Skill-Serve-v0", "T1ServeEnvCfg"),
    ("T1-Skill-ServeP2-v0", "T1ServePhase2EnvCfg"),
    ("T1-Skill-Mixed-v0", "T1MixedEnvCfg"),
    ("T1-Skill-ReceiveEval-v0", "T1ReceiveEvalEnvCfg"),
    ("T1-Skill-StaticReturn-v0", "T1StaticReturnEnvCfg"),
    ("T1-Skill-StaticReturnEval-v0", "T1StaticReturnEvalEnvCfg"),
    ("T1-Skill-Debug-v0", "T1SkillEnvCfg_PLAY"),
):
    gym.register(
        id=task_id,
        entry_point=_ENV,
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.skill_env_cfg:{cfg_name}", "rsl_rl_cfg_entry_point": _PPO},
    )
