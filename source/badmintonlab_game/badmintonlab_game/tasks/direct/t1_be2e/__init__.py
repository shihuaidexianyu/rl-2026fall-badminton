"""Gymnasium registration of the clean-sheet T1 be2e tasks (plan_ac.md)."""

import gymnasium as gym

_ENV = f"{__name__}.be2e_env:T1Be2eEnv"
_PPO_LOCO = f"{__name__}.agents:Be2eLocoPPORunnerCfg"

for task_id, cfg_name, ppo in (
    ("T1-Be2e-Loco-v0", "T1Be2eLocoEnvCfg", _PPO_LOCO),
    ("T1-Be2e-S1bEval-v0", "T1Be2eS1bEvalEnvCfg", _PPO_LOCO),
):
    gym.register(
        id=task_id,
        entry_point=_ENV,
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.be2e_env_cfg:{cfg_name}", "rsl_rl_cfg_entry_point": ppo},
    )
