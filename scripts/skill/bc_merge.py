"""Stage 2 Step 1: merge M_move_pass and M_serve_pass into one actor by behaviour cloning.

Three invocations (Isaac Lab cannot host two task envs in one process):

    python scripts/skill/bc_merge.py collect --headless --teacher move  --checkpoint <M_move_pass.pt>
    python scripts/skill/bc_merge.py collect --headless --teacher serve --checkpoint <M_serve_pass.pt>
    python scripts/skill/bc_merge.py fit                                 # pure torch, no simulator

``collect`` rolls out the frozen teacher (deterministic mean) in its own task: footwork/stop for
``move`` (ball fields are zero there) and the official serve for ``serve`` (move fields zeroed),
saving (obs, a_sent_mean).  ``fit`` trains a fresh 203-dim actor on the 1:1 mixture with MSE
(Adam 3e-4, 10-20 epochs) and writes M_unified_init as a normal checkpoint.
"""

import argparse
import os
import sys

DATA_DIR = "logs/rsl_rl/t1_skill/unified_init"
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("mode", choices=("collect", "fit"))
parser.add_argument("--teacher", choices=("move", "serve"))
parser.add_argument("--checkpoint")
parser.add_argument("--samples", type=int, default=100_000, help="Samples per teacher (TODO: 5-10e4).")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--epochs", type=int, default=15)
parser.add_argument("--batch", type=int, default=4096)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--data_dir", default=DATA_DIR)
parser.add_argument("--output", default=None, help="Default: <data_dir>/model_0.pt")

if len(sys.argv) > 1 and sys.argv[1] == "collect":
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
else:
    args = parser.parse_args()
    app = None

import torch  # noqa: E402

from badmintonlab_game.skill.obs_layout import ACTOR_DIM, CRITIC_DIM  # noqa: E402


def collect():
    import gymnasium as gym
    from rsl_rl.runners import OnPolicyRunner

    import badmintonlab_game.tasks  # noqa: F401
    from badmintonlab_game.skill.ppo import SkillVecEnv, install_ppo_classes
    from badmintonlab_game.tasks.direct.t1_skill.agents import SkillPPORunnerCfg
    from badmintonlab_game.tasks.direct.t1_skill.skill_env_cfg import T1MoveStopEnvCfg, T1ServePhase2EnvCfg

    install_ppo_classes()
    if args.teacher == "move":
        task, cfg = "T1-Skill-MoveStop-v0", T1MoveStopEnvCfg()
    else:
        task, cfg = "T1-Skill-ServeP2-v0", T1ServePhase2EnvCfg()
    cfg.scene.num_envs = args.num_envs
    env = SkillVecEnv(gym.make(task, cfg=cfg))
    runner = OnPolicyRunner(env, SkillPPORunnerCfg().to_dict(), log_dir=None, device=env.device)
    runner.load(args.checkpoint, load_optimizer=False)
    teacher = runner.alg.policy.eval()
    contract = env.unwrapped.contract
    xs, ys = [], []
    obs = env.get_observations()
    while sum(x.shape[0] for x in xs) < args.samples:
        with torch.inference_mode():
            mean = teacher.act_inference(obs)
            _, a_sent = contract(mean)
            xs.append(obs["policy"].cpu())
            ys.append(a_sent.cpu())
            obs, _, _, _ = env.step(mean)
    os.makedirs(args.data_dir, exist_ok=True)
    path = os.path.join(args.data_dir, f"dataset_{args.teacher}.pt")
    torch.save(
        {"obs": torch.cat(xs)[: args.samples], "a_sent": torch.cat(ys)[: args.samples], "teacher": args.checkpoint},
        path,
    )
    print(f"[merge] saved {path}")
    env.close()


def fit():
    from badmintonlab_game.skill.ppo import ClippedActorCritic
    from tensordict import TensorDict

    from badmintonlab_game.skill.network import POLICY_KWARGS

    move = torch.load(os.path.join(args.data_dir, "dataset_move.pt"))
    serve = torch.load(os.path.join(args.data_dir, "dataset_serve.pt"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X = torch.cat((move["obs"], serve["obs"])).to(device)
    Y = torch.cat((move["a_sent"], serve["a_sent"])).to(device)
    print(f"[merge] dataset move={len(move['obs'])} serve={len(serve['obs'])}")
    policy_cfg = dict(POLICY_KWARGS)
    sample = TensorDict({"policy": X[:2], "critic": torch.zeros(2, CRITIC_DIM, device=device)}, batch_size=[2])
    student = ClippedActorCritic(sample, {"policy": ["policy"], "critic": ["critic"]}, 23, **policy_cfg).to(device)
    assert X.shape[1] == ACTOR_DIM
    student.actor_obs_normalizer.update(X)  # fixed normaliser from the merged data
    opt = torch.optim.Adam(student.actor.parameters(), lr=args.lr)
    steps = args.epochs * (len(X) // args.batch)
    xm, ym = move["obs"][:8192].to(device), move["a_sent"][:8192].to(device)
    xs, ys = serve["obs"][:8192].to(device), serve["a_sent"][:8192].to(device)
    for step in range(steps):
        idx = torch.randint(0, len(X), (args.batch,), device=device)
        loss = (student.actor(student.actor_obs_normalizer(X[idx]).clamp(-5.0, 5.0)) - Y[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 0 or step == steps - 1:
            with torch.no_grad():
                lm = (student.actor(student.actor_obs_normalizer(xm).clamp(-5.0, 5.0)) - ym).square().mean()
                ls = (student.actor(student.actor_obs_normalizer(xs).clamp(-5.0, 5.0)) - ys).square().mean()
            print(f"[merge] step {step:5d} mse {loss.item():.5f} (move {lm:.5f}, serve {ls:.5f})", flush=True)
    output = args.output or os.path.join(args.data_dir, "model_0.pt")
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    torch.save(
        {
            "model_state_dict": student.state_dict(),
            "optimizer_state_dict": None,
            "iter": 0,
            "infos": {"bc_merge": {"move": move["teacher"], "serve": serve["teacher"]}},
        },
        output,
    )
    print(f"[merge] saved M_unified_init: {output}")


if __name__ == "__main__":
    try:
        collect() if args.mode == "collect" else fit()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)  # SimulationApp.close() can hang after an exception
    if app is not None:
        app.close()
