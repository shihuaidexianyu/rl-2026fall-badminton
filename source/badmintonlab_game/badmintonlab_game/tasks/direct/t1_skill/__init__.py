"""Gymnasium registration of the single-robot T1 skill tasks (TODO Stage 0-1A)."""

import gymnasium as gym

_ENV = f"{__name__}.skill_env:T1SkillEnv"
_PPO = f"{__name__}.agents:SkillPPORunnerCfg"

_PPO_JOINT = f"{__name__}.agents:SkillJointPPORunnerCfg"

for task_id, cfg_name, ppo in (
    ("T1-Skill-Move-v0", "T1SkillEnvCfg", _PPO),
    ("T1-Skill-MoveStop-v0", "T1MoveStopEnvCfg", _PPO),
    ("T1-Skill-SpeedProbe-v0", "T1SpeedProbeEnvCfg", _PPO),
    ("T1-Skill-S1b-v0", "T1S1bEvalEnvCfg", _PPO),
    ("T1-Skill-Serve-v0", "T1ServeEnvCfg", _PPO),
    ("T1-Skill-ServeP2-v0", "T1ServePhase2EnvCfg", _PPO),
    ("T1-Skill-Mixed-v0", "T1MixedEnvCfg", _PPO),
    ("T1-Skill-ServeReceive-v0", "T1ServeReceiveEnvCfg", _PPO),
    ("T1-Skill-ReceiveEval-v0", "T1ReceiveEvalEnvCfg", _PPO),
    ("T1-Skill-StaticReturn-v0", "T1StaticReturnEnvCfg", _PPO),
    ("T1-Skill-StaticReturnEval-v0", "T1StaticReturnEvalEnvCfg", _PPO),
    ("T1-Skill-Debug-v0", "T1SkillEnvCfg_PLAY", _PPO),
    ("T1-Skill-Joint-v0", "T1JointEnvCfg", _PPO_JOINT),
    ("T1-Skill-JointBallFree-v0", "T1JointBallFreeEnvCfg", _PPO_JOINT),
    ("T1-Skill-JointEval-v0", "T1JointEvalEnvCfg", _PPO_JOINT),
):
    gym.register(
        id=task_id,
        entry_point=_ENV,
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.skill_env_cfg:{cfg_name}", "rsl_rl_cfg_entry_point": ppo},
    )
