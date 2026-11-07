"""连续到位专项评测，输出原始记录和按方向/间隔的统计。"""

# ruff: noqa: E402,I001
import argparse
import datetime
import json
import time
import traceback
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("specs", nargs="+")
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--repeats", type=int, default=4)
parser.add_argument("--compact", action="store_true")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
import torch
from tensordict import TensorDict
from export import load_policy
from footwork_runs import find_run_dir, split_run_spec
from badmintonlab_game.tasks.manager_based.badmintonlab_game.continuation_env_cfg import ContinuationControlCfg
from badmintonlab_game.tasks.manager_based.badmintonlab_game.continuation_eval import (
    build_continuation_plan,
    ContinuationEvalEnv,
)
from badmintonlab_game.tasks.manager_based.badmintonlab_game.continuation_metrics import summarize_continuation
from badmintonlab_game.tasks.manager_based.badmintonlab_game.footwork_eval import prepare_ready_cfg


def main():
    plan = build_continuation_plan(args.repeats, args.compact)
    cfg = prepare_ready_cfg(ContinuationControlCfg(), len(plan["rows"]), episode_length_s=12.0)
    cfg.sim.device = args.device
    cfg.seed = args.seed
    cfg.feeder_start = {"x": (3.0, 3.0), "y": (0.0, 0.0), "z": (2.0, 2.0)}
    torch.set_num_threads(4)
    for actuator in cfg.scene.robot_0.actuators.values():
        actuator.min_delay = 5
        actuator.max_delay = 5
    env = ContinuationEvalEnv(cfg, plan)
    results = {}
    try:
        for spec in args.specs:
            name, it = split_run_spec(spec)
            checkpoint = find_run_dir(name) / f"model_{it}.pt"
            policy = load_policy(checkpoint)[0].to(env.device)
            start = time.perf_counter()
            torch.manual_seed(args.seed)
            with torch.inference_mode():
                env._exam_running = False
                obs, _ = env.reset()
                env.begin_exam()
                for step in range(450):
                    actions = policy.act_inference(TensorDict({"policy": obs["policy"]}, batch_size=[env.num_envs]))
                    obs, *_ = env.step(actions)
                    if step % 100 == 99:
                        print(spec, "step", step + 1, flush=True)
                records = env.result_rows()
            summary = summarize_continuation(records, plan)
            summary.update(
                {
                    "checkpoint": str(checkpoint),
                    "seed": args.seed,
                    "repeats": args.repeats,
                    "compact": args.compact,
                    "wall_s": time.perf_counter() - start,
                    "time": datetime.datetime.now().isoformat(timespec="seconds"),
                }
            )
            results[spec] = summary
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"records": records, "plan": plan},
                args.out.with_name(args.out.stem + "_" + name + "_" + str(it) + ".pt"),
            )
            args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))
            print(spec, json.dumps(summary["overall"], ensure_ascii=False), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()
