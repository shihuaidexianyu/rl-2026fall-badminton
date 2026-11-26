"""Roll a checkpoint in the frozen S1b scene and report per-joint right-arm mean action / position vs the
racket-ready pose (deterministic mean, samples with clock >= 0.5 s on non-fallen robots)."""

import argparse
import json

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--overshoot", type=float, default=1.5)
parser.add_argument("--steps", type=int, default=400)
parser.add_argument("--output", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e.action_contract import per_joint_std_bounds  # noqa: E402
from badmintonlab_game.be2e.ppo import Be2eVecEnv, install_be2e_ppo_classes  # noqa: E402
from badmintonlab_game.be2e.rewards import RACKET_READY_RIGHT_ARM  # noqa: E402
from badmintonlab_game.skill import s1b  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.agents import Be2eLocoPPORunnerCfg  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.be2e_env_cfg import T1Be2eS1bEvalEnvCfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

install_be2e_ppo_classes()
env_cfg = T1Be2eS1bEvalEnvCfg()
env_cfg.scene.num_envs = s1b.EVAL_NUM_ENVS
env_cfg.seed = s1b.EVAL_SEED
env_cfg.episode_length_s = s1b.EPISODE_LENGTH_S
env_cfg.action_target_overshoot_scale = args.overshoot
agent_cfg = Be2eLocoPPORunnerCfg()
env = Be2eVecEnv(gym.make("T1-Be2e-S1bEval-v0", cfg=env_cfg))
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=env.device)
init_s, min_s, max_s = per_joint_std_bounds(env.unwrapped.joint_names)
runner.alg.policy.set_std_bounds(init_s, min_s, max_s, reset_log_std=False)
runner.load(args.checkpoint, load_optimizer=False)
actor = runner.alg.policy.eval()
base = env.unwrapped
names = sorted(RACKET_READY_RIGHT_ARM)
ids = [base.joint_names.index(k) for k in names]
ready = torch.tensor([RACKET_READY_RIGHT_ARM[k] for k in names], device=base.device)
a_sum = torch.zeros(len(ids), device=base.device)
q_sum = torch.zeros(len(ids), device=base.device)
qt_sum = torch.zeros(len(ids), device=base.device)
cnt = torch.zeros((), device=base.device)
obs_sum = None
obs = env.get_observations()
for _ in range(args.steps):
    with torch.inference_mode():
        a = actor.act_inference(obs)
        obs, _, _, _ = env.step(a)
        m = ((~base.fallen) & (base.clock >= 0.5)).float().unsqueeze(-1)
        a_sum += (a[:, ids] * m).sum(0)
        q_sum += (base.robot.data.joint_pos[:, ids] * m).sum(0)
        qt_sum += (base.q_target[:, ids] * m).sum(0)
        cnt += m.sum()
        o = obs["policy"] if not torch.is_tensor(obs) else obs
        obs_sum = (o * m).sum(0) if obs_sum is None else obs_sum + (o * m).sum(0)
out = {
    "checkpoint": args.checkpoint,
    "joint_names": list(base.joint_names),
    "arm_names": names,
    "arm_action_index": ids,
    "mean_action": (a_sum / cnt).tolist(),
    "mean_q": (q_sum / cnt).tolist(),
    "mean_q_target": (qt_sum / cnt).tolist(),
    "ready_q": ready.tolist(),
    "default_q": base.contract.default_q[ids].tolist(),
    "mean_obs": (obs_sum / cnt).tolist(),
}
json.dump(out, open(args.output, "w"), indent=1)
for i, k in enumerate(names):
    print(
        f"{k:22s} a {out['mean_action'][i]:+.3f}  q_target {out['mean_q_target'][i]:+.3f}  q {out['mean_q'][i]:+.3f}  ready {out['ready_q'][i]:+.3f}  default {out['default_q'][i]:+.3f}"
    )
env.close()
app.close()
