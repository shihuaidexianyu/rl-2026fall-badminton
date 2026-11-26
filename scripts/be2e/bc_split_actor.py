"""DAgger behaviour cloning of a split actor onto a frozen teacher actor, in the Stage 1.5 LocoReady scene.

Every split starts from the same behaviour: the student (``--init``, usually a transplant from
``make_split_actor.py``) learns the teacher's 23 action means on the student's own state distribution. The body
branch only sees its split's body inputs, so it has to recover from them whatever the teacher's legs read off the
hidden joints. Round 0..beta_rounds-1 mix in teacher actions to keep early rollouts on their feet.

    python scripts/be2e/bc_split_actor.py --headless \
        --teacher tmp/diag/split/split_right_arm.pt --init tmp/diag/split/split_upper_body.pt \
        --output tmp/diag/split/bc_upper_body.pt
"""

import argparse
import json
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--teacher", required=True)
parser.add_argument("--init", required=True, help="Split-actor checkpoint the student starts from.")
parser.add_argument("--output", required=True)
parser.add_argument("--num_envs", type=int, default=8192)
parser.add_argument("--rounds", type=int, default=40)
parser.add_argument("--steps_per_round", type=int, default=50)
parser.add_argument("--buffer_size", type=int, default=4_000_000)
parser.add_argument("--epochs", type=float, default=1.0, help="Passes over the aggregated buffer per round.")
parser.add_argument("--batch_size", type=int, default=16384)
parser.add_argument("--lr", type=float, default=3.0e-4)
parser.add_argument("--noise", type=float, default=0.3, help="Rollout noise as a fraction of the teacher std.")
parser.add_argument("--beta_rounds", type=int, default=4, help="Rounds over which teacher mixing decays to 0.")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--save_every", type=int, default=5, help="Write the student every N rounds (and at the end).")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.be2e.network import SplitActor, actor_split_from_state_dict, build_actor_from_state_dict  # noqa: E402
from badmintonlab_game.be2e.ppo import Be2eVecEnv  # noqa: E402
from badmintonlab_game.tasks.direct.t1_be2e.be2e_env_cfg import T1Be2eLocoReadyEnvCfg  # noqa: E402


def load_actor(payload: dict, device: str) -> torch.nn.Module:
    actor_sd = {k[len("actor.") :]: v for k, v in payload["model_state_dict"].items() if k.startswith("actor.")}
    actor = build_actor_from_state_dict(actor_sd).to(device)
    actor.load_state_dict(actor_sd, strict=True)
    return actor


def main():
    torch.manual_seed(args.seed)
    env_cfg = T1Be2eLocoReadyEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env = Be2eVecEnv(gym.make("T1-Be2e-LocoReady-v0", cfg=env_cfg))
    dev = env.device

    teacher_payload = torch.load(args.teacher, map_location="cpu", weights_only=False)
    init_payload = torch.load(args.init, map_location="cpu", weights_only=False)
    split = actor_split_from_state_dict(init_payload["model_state_dict"])
    if split is None:
        raise ValueError(f"{args.init} is not a split-actor checkpoint")
    teacher = load_actor(teacher_payload, dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = load_actor(init_payload, dev)
    assert isinstance(student, SplitActor)
    std = teacher_payload["model_state_dict"]["log_std"].exp().to(dev)
    # Per-joint tolerance = the teacher's own exploration std; legs (small std) weigh the most.
    weight = std.pow(-2)
    weight = weight / weight.mean()
    opt = torch.optim.Adam(student.parameters(), lr=args.lr)

    cap, n, a_dim = args.buffer_size, env.num_envs, env.num_actions
    obs_dim = env.get_observations()["policy"].shape[-1]
    buf_obs = torch.zeros(cap, obs_dim, device=dev)
    buf_tgt = torch.zeros(cap, a_dim, device=dev)
    buf_mask = torch.zeros(cap, a_dim, device=dev)
    filled, head = 0, 0
    body_act = student.body_act_idx

    def loss_fn(pred, tgt, mask):
        return ((pred - tgt).square() * weight * mask).sum() / (mask * weight).sum().clamp_min(1e-6)

    history = []
    obs = env.get_observations()
    t_start = time.time()
    for rnd in range(args.rounds):
        beta = max(0.0, 1.0 - rnd / args.beta_rounds) if args.beta_rounds > 0 else 0.0
        student.eval()
        falls = episodes = 0
        onpol_err = torch.zeros((), device=dev)
        leg_err = torch.zeros((), device=dev)
        for _ in range(args.steps_per_round):
            with torch.no_grad():
                x = obs["policy"]
                mask = obs["action_mask"] if "action_mask" in obs.keys() else torch.ones(n, a_dim, device=dev)
                tgt = teacher(x)
                pred = student(x)
                onpol_err += loss_fn(pred, tgt, mask)
                leg_err += (pred[:, body_act] - tgt[:, body_act]).abs().mean()
                idx = (torch.arange(n, device=dev) + head) % cap
                buf_obs[idx] = x
                buf_tgt[idx] = tgt
                buf_mask[idx] = mask
                head = (head + n) % cap
                filled = min(cap, filled + n)
                use_teacher = (torch.rand(n, 1, device=dev) < beta).float()
                act = use_teacher * tgt + (1.0 - use_teacher) * pred
                act = act + args.noise * std * torch.randn_like(act)
                obs, _, dones, extras = env.step(act)
                done = dones.bool()
                episodes += int(done.sum())
                falls += int((done & extras["fallen"]).sum())
        steps = args.steps_per_round
        student.train()
        n_batches = max(1, int(args.epochs * filled / args.batch_size))
        train_loss = 0.0
        for _ in range(n_batches):
            b = torch.randint(0, filled, (args.batch_size,), device=dev)
            loss = loss_fn(student(buf_obs[b]), buf_tgt[b], buf_mask[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            train_loss += float(loss)
        row = {
            "round": rnd,
            "beta": beta,
            "onpolicy_loss": float(onpol_err) / steps,
            "onpolicy_body_mae": float(leg_err) / steps,
            "train_loss": train_loss / n_batches,
            "episodes": episodes,
            "fall_frac": falls / max(1, episodes),
            "buffer": filled,
            "elapsed_s": time.time() - t_start,
        }
        history.append(row)
        print(
            f"[BC {split}] round {rnd:02d} beta={beta:.2f} on-policy loss={row['onpolicy_loss']:.4f} "
            f"body MAE={row['onpolicy_body_mae']:.4f} train loss={row['train_loss']:.4f} "
            f"episodes={episodes} falls={row['fall_frac']:.1%} buffer={filled} t={row['elapsed_s']:.0f}s",
            flush=True,
        )

        if (rnd + 1) % args.save_every == 0 or rnd + 1 == args.rounds:
            save(init_payload, student, split, history)
            print(f"[BC {split}] saved {args.output} after round {rnd:02d}", flush=True)
    print(f"[BC {split}] done", flush=True)
    env.close()


def save(init_payload: dict, student: torch.nn.Module, split: str, history: list[dict]) -> None:
    """Atomically write the student (rest of the payload from ``--init``) and the round history."""
    payload = dict(init_payload)
    model_sd = {k: v for k, v in init_payload["model_state_dict"].items() if not k.startswith("actor.")}
    model_sd.update({f"actor.{k}": v.detach().cpu().clone() for k, v in student.state_dict().items()})
    payload["model_state_dict"] = model_sd
    payload["bc"] = {
        "split": split,
        "teacher": os.path.abspath(args.teacher),
        "init": os.path.abspath(args.init),
        "args": {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool, type(None)))},
        "history": history,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    tmp = args.output + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, args.output)
    with open(os.path.splitext(args.output)[0] + "_history.json", "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
