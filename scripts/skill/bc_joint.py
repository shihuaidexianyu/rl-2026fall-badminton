"""Merge the footwork policy and the swing policy into one student by behaviour cloning (ball-free joint task).

    python scripts/skill/bc_joint.py collect --headless --footwork F.pt --swing S.pt --out data1.pt
    python scripts/skill/bc_joint.py collect --headless --footwork F.pt --swing S.pt --student M.pt --beta 0.5 --out data2.pt
    python scripts/skill/bc_joint.py fit --data data1.pt data2.pt --out logs/init/bc_joint.pt

``collect`` rolls the joint task (``T1-Skill-JointBallFree-v0``) with a task-routed teacher: the footwork teacher drives
the footwork tasks and a planned receive before its footwork deadline, the swing teacher drives a planned receive from
the deadline on and the stationary return (``skill.teacher_routing``).  Each teacher is fed only the observation fields
it was trained on.  The sample is (real observation, routed teacher's clipped action).  With ``--student`` a share
``--beta`` of the envs is driven by that student instead (DAgger): the labels still come from the routed teacher, so the
student is corrected on the states it actually visits.

``fit`` regresses a fresh student on the merged data with a per-group balanced MSE, a normaliser fitted to the data, zero
weights on the ball inputs, and the mean of the two teachers' action noise.
"""

import argparse
import os
import sys

DATA_DIR = "logs/init"
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("mode", choices=("collect", "fit"))
parser.add_argument("--footwork", help="footwork teacher checkpoint")
parser.add_argument(
    "--swing", help="swing teacher checkpoint (``init_swing_joint.py`` output: same function on swing inputs)"
)
parser.add_argument("--student", default=None, help="collect: student that drives a share of the envs")
parser.add_argument("--beta", type=float, default=0.5, help="share of envs driven by the student")
parser.add_argument("--noise", type=float, default=0.15, help="action noise std added to the driving action")
parser.add_argument(
    "--post_hit", type=float, default=2.5, help="seconds a ball-free receive lasts after the contact time"
)
parser.add_argument("--drop", nargs="*", default=[], help="fit: 'file_index:group' pairs to leave out, e.g. 0:2")
parser.add_argument("--samples", type=int, default=600_000, help="samples kept (random subset of what was rolled out)")
parser.add_argument("--rollout", type=int, default=1_800_000, help="samples rolled out before subsampling")
parser.add_argument("--num_envs", type=int, default=8192)
parser.add_argument("--seed", type=int, default=11)
parser.add_argument("--out", required=True)
parser.add_argument("--data", nargs="*", default=[])
parser.add_argument("--steps", type=int, default=20000)
parser.add_argument("--batch", type=int, default=8192)
parser.add_argument("--lr", type=float, default=5e-4)
parser.add_argument("--val_fraction", type=float, default=0.05)

if len(sys.argv) > 1 and sys.argv[1] == "collect":
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
else:
    args = parser.parse_args()
    app = None

import torch  # noqa: E402
from tensordict import TensorDict  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "source", "badmintonlab_game"))
from badmintonlab_game.skill import obs_layout as L  # noqa: E402
from badmintonlab_game.skill import teacher_routing as T  # noqa: E402
from badmintonlab_game.skill.network import POLICY_KWARGS  # noqa: E402

STRIKE_FIELDS = ("cmd_intercept_h", "cmd_out_dir_h", "cmd_tau_hit")
MOVE_FIELDS = ("cmd_target_pos_h", "cmd_heading_err", "cmd_vel_h", "cmd_time_left")


def cols(names) -> list[int]:
    return [i for n in names for i in range(L.ACTOR_SLICES[n].start, L.ACTOR_SLICES[n].stop)]


def build_policy(path: str, sample: TensorDict, device):
    from badmintonlab_game.skill.ppo import ClippedActorCritic

    policy = ClippedActorCritic(sample, {"policy": ["policy"], "critic": ["critic"]}, 23, **POLICY_KWARGS).to(device)
    state = torch.load(path, map_location=device, weights_only=False)["model_state_dict"]
    policy.load_state_dict(state)
    return policy.eval()


def td(x: torch.Tensor) -> TensorDict:
    return TensorDict(
        {"policy": x, "critic": torch.zeros(x.shape[0], L.CRITIC_DIM, device=x.device)}, batch_size=[x.shape[0]]
    )


def collect():
    import gymnasium as gym

    import badmintonlab_game.tasks  # noqa: F401
    from badmintonlab_game.skill.ppo import SkillVecEnv, install_ppo_classes
    from badmintonlab_game.tasks.direct.t1_skill.skill_env_cfg import (
        TASK_NAMES,
        TASK_RECEIVE,
        TASK_STATIC_RETURN,
        T1JointBallFreeEnvCfg,
    )

    install_ppo_classes()
    cfg = T1JointBallFreeEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.receive_planner.ball_free_post_hit_s = args.post_hit
    env = SkillVecEnv(gym.make("T1-Skill-JointBallFree-v0", cfg=cfg))
    base, dev, n = env.unwrapped, env.device, args.num_envs
    sample = td(torch.zeros(2, L.ACTOR_DIM, device=dev))
    footwork = build_policy(args.footwork, sample, dev)
    swing = build_policy(args.swing, sample, dev)
    student = build_policy(args.student, sample, dev) if args.student else None
    strike, move, mode = cols(STRIKE_FIELDS), cols(MOVE_FIELDS), cols(("cmd_mode",))
    driven_by_student = torch.zeros(n, dtype=torch.bool, device=dev)
    if student is not None:
        driven_by_student[: int(args.beta * n)] = True
    torch.manual_seed(args.seed)

    xs, ys, gs = [], [], []
    steps_by_task = torch.zeros(len(TASK_NAMES), device=dev)
    falls_by_task = torch.zeros(len(TASK_NAMES), device=dev)
    episodes_by_task = torch.zeros(len(TASK_NAMES), device=dev)
    ng = len(T.GROUP_NAMES)
    steps_g = torch.zeros((2, ng), device=dev)  # [driver: 0 teacher / 1 student, group]
    falls_g = torch.zeros((2, ng), device=dev)
    obs = env.get_observations()
    total = 0
    while total < args.rollout:
        with torch.inference_mode():
            x = obs["policy"]
            group, use_swing = T.route_groups(
                base.task, base.clock, base.deadline, base.strike_time, TASK_RECEIVE, TASK_STATIC_RETURN
            )
            teacher = torch.where(
                use_swing.unsqueeze(-1),
                swing.act_inference(td(T.swing_view(x, move, mode))),
                footwork.act_inference(td(T.footwork_view(x, strike, mode))),
            )
            _, label = base.contract(teacher)
            drive = teacher
            if student is not None:
                drive = torch.where(driven_by_student.unsqueeze(-1), student.act_inference(td(x)), teacher)
            drive = drive + args.noise * torch.randn_like(drive)
            xs.append(x.cpu())
            ys.append(label.cpu())
            gs.append(group.cpu())
            total += x.shape[0]
            obs, _, dones, extras = env.step(drive)
            before = extras["task_id"]  # task of the transition just taken
            ended = dones.bool()
            fell = ended & ~extras["time_outs"].bool()  # a done that is not a time-out is a fall
            steps_by_task += torch.bincount(before, minlength=len(TASK_NAMES)).float()
            episodes_by_task += torch.bincount(before[ended], minlength=len(TASK_NAMES)).float()
            falls_by_task += torch.bincount(before[fell], minlength=len(TASK_NAMES)).float()
            for driver in (0, 1):
                mine = driven_by_student == bool(driver)
                steps_g[driver] += torch.bincount(group[mine], minlength=ng).float()
                falls_g[driver] += torch.bincount(group[mine & fell], minlength=ng).float()
    X, Y, G = torch.cat(xs), torch.cat(ys), torch.cat(gs)
    keep = torch.randperm(len(X), generator=torch.Generator().manual_seed(args.seed))[: args.samples]
    X, Y, G = X[keep].contiguous(), Y[keep].contiguous(), G[keep].contiguous()
    stats = {}
    for i, name in enumerate(TASK_NAMES):
        if steps_by_task[i] > 0:
            stats[name] = {
                "env_steps": float(steps_by_task[i]),
                "episodes_ended": float(episodes_by_task[i]),
                "fall_rate": float(falls_by_task[i] / episodes_by_task[i].clamp_min(1)),
                "mean_episode_steps": float(steps_by_task[i] / episodes_by_task[i].clamp_min(1)),
            }
    groups = {T.GROUP_NAMES[g]: int((G == g).sum()) for g in range(ng)}
    print(f"[bc_joint] samples {len(X)} groups {groups}")
    phase = {}
    for driver, name in ((0, "teacher"), (1, "student")):
        if steps_g[driver].sum() == 0:
            continue
        for g in range(ng):
            rate = float(1000 * falls_g[driver, g] / steps_g[driver, g].clamp_min(1))
            phase[f"{name}/{T.GROUP_NAMES[g]}"] = {
                "steps": float(steps_g[driver, g]),
                "falls": float(falls_g[driver, g]),
                "falls_per_1000": rate,
            }
            print(
                f"[bc_joint] driven by {name:7s} phase {T.GROUP_NAMES[g]:16s} steps {steps_g[driver, g]:9.0f} "
                f"falls {falls_g[driver, g]:6.0f}  per 1000 steps {rate:6.2f}"
            )
    for name, s in stats.items():
        print(
            f"[bc_joint] {name:14s} env-steps {s['env_steps']:9.0f} episodes {s['episodes_ended']:7.0f} "
            f"mean length {s['mean_episode_steps']:6.1f} steps  fall rate {s['fall_rate']:.3f}"
        )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(
        {
            "obs": X,
            "label": Y,
            "group": G,
            "stats": stats,
            "phase_falls": phase,
            "footwork": args.footwork,
            "swing": args.swing,
            "student": args.student,
            "beta": args.beta if student else 0.0,
            "noise": args.noise,
        },
        args.out,
    )
    print(f"[bc_joint] saved {args.out}")
    env.close()


def fit():
    from badmintonlab_game.skill.ppo import ClippedActorCritic

    data = [torch.load(p, weights_only=False) for p in args.data]
    drop = {(int(a), int(b)) for a, b in (item.split(":") for item in args.drop)}
    kept = [~torch.isin(d["group"], torch.tensor([g for f, g in drop if f == i])) for i, d in enumerate(data)]
    X = torch.cat([d["obs"][k] for d, k in zip(data, kept)])
    Y = torch.cat([d["label"][k] for d, k in zip(data, kept)])
    G = torch.cat([d["group"][k] for d, k in zip(data, kept)])
    ng = len(T.GROUP_NAMES)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(X), generator=gen)
    n_val = int(args.val_fraction * len(X))
    val, train = perm[:n_val], perm[n_val:]
    X, Y, G = X.to(device), Y.to(device), G.to(device)
    print(
        f"[bc_joint] {len(X)} samples ({len(train)} train / {n_val} val) from {len(data)} files; "
        f"groups {[int((G == g).sum()) for g in range(ng)]}"
    )

    sample = td(torch.zeros(2, L.ACTOR_DIM, device=device))
    student = ClippedActorCritic(sample, {"policy": ["policy"], "critic": ["critic"]}, 23, **POLICY_KWARGS).to(device)
    student.actor_obs_normalizer.update(X)  # statistics of the merged data, in one pass
    student.actor_obs_normalizer.count.fill_(20_000_000)  # slow to move once PPO starts
    ball = cols(L.BALL_FIELDS)
    with torch.no_grad():
        student.actor[0].weight[:, ball] = 0.0  # no shuttle in this data: these inputs are exactly 0 and stay unused
    mask = torch.ones(L.ACTOR_DIM, device=device)
    mask[ball] = 0.0

    # action noise: mean of the two teachers
    def teacher_std(path):
        sd = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
        return (sd["log_std"].exp() if "log_std" in sd else sd["std"]).to(device)

    mean_std = 0.5 * (teacher_std(data[0]["footwork"]) + teacher_std(data[0]["swing"]))
    with torch.no_grad():
        student.log_std.copy_(mean_std.log())

    weight = torch.zeros(ng, device=device)
    for g in range(ng):
        count = (G[train.to(device)] == g).sum()
        weight[g] = 1.0 / count.clamp_min(1) if count > 0 else 0.0
    weight = weight / weight.sum() * (weight > 0).sum()  # each present group counts equally
    opt = torch.optim.Adam(student.actor.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    tr = train.to(device)

    def predict(x):
        return student.actor(student.actor_obs_normalizer(x * 1.0).clamp(-5.0, 5.0))

    def report(tag):
        with torch.no_grad():
            v = val.to(device)
            err = (predict(X[v]) - Y[v]).square().mean(-1)
            by = [float(err[G[v] == g].mean()) if (G[v] == g).any() else float("nan") for g in range(ng)]
        print(
            f"[bc_joint] {tag} val mse " + "  ".join(f"{T.GROUP_NAMES[g]} {by[g]:.5f}" for g in range(ng)), flush=True
        )

    for step in range(args.steps):
        idx = tr[torch.randint(0, len(tr), (args.batch,), device=device)]
        err = (predict(X[idx]) - Y[idx]).square().mean(-1)
        loss = (err * weight[G[idx]]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 2000 == 0 or step == args.steps - 1:
            report(f"step {step:5d} loss {loss.item():.5f}")
    with torch.no_grad():
        student.actor[0].weight[:, ball] = 0.0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(
        {
            "model_state_dict": student.state_dict(),
            "optimizer_state_dict": None,
            "iter": 0,
            "infos": {"bc_joint": {"footwork": data[0]["footwork"], "swing": data[0]["swing"], "files": args.data}},
        },
        args.out,
    )
    print(f"[bc_joint] saved {args.out}")


if __name__ == "__main__":
    try:
        collect() if args.mode == "collect" else fit()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    if app is not None:
        app.close()
