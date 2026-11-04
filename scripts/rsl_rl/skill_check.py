"""技能体检：在固定考题上测步法存档会不会站、会不会按时走到位（设计见 doc/10 §7.1）。

用法（推荐用 ``bl-skill`` 包装命令；在仓库根目录下运行）::

    bl-skill fw_big                        # 该训练每 500 轮的存档（已测过的跳过）
    bl-skill fw_big@1000                   # 只测第 1000 轮
    bl-skill fw_big --every 250            # 每 250 轮一个
    bl-skill fw_fix --every 250 --watch    # 测完已有的，再等新存档；适合放进 tmux

考题（footwork_eval.py）：站立 128 个球场，看 20 s 里摔不摔；到位 4 种距离（0.5、1、2、3 m）× 8 个方向 ×
每种 24 个球场，球来回往返，20 s 里每个球场答 5–6 球。种子固定，所有存档的考题完全相同。
策略取确定性输出（与导出的 TorchScript 模型相同）。

结果写到 ``logs/skill/<训练目录名>/model_<轮数>.json`` 和 ``.txt``，并在 ``logs/skill/summary.csv`` 追加一行；
同时写进训练目录的 ``skill/`` 子目录，TensorBoard 里与训练曲线放在一起（标签 ``Skill/*``）。
"""

import argparse
import csv
import datetime
import json
import sys
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="步法存档的技能体检")
parser.add_argument("run", help="训练名（如 fw_big）、训练目录，或 <训练名>@<轮数>")
parser.add_argument("--every", type=int, default=500, help="测哪些存档：轮数是它的整数倍的")
parser.add_argument("--watch", action="store_true", help="测完已有的存档后继续等新存档")
parser.add_argument("--poll", type=int, default=120, help="--watch 时多久查一次新存档（秒）")
parser.add_argument("--per_condition", type=int, default=24, help="每种距离、方向的球场数")
parser.add_argument("--stand_courts", type=int, default=128, help="站立考题的球场数")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--force", action="store_true", help="已经测过的存档也重测")
parser.add_argument("--no_save", action="store_true", help="只打印结果，不写文件（试跑脚本用）")
parser.add_argument(
    "--steps", type=int, default=None, help="试跑用：每个存档只跑这么多步（默认跑满 20 s）；要和 --no_save 一起用"
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch
from tensordict import TensorDict
from torch.utils.tensorboard import SummaryWriter

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.tasks.manager_based.badmintonlab_game import footwork_eval as fe
from badmintonlab_game.tasks.manager_based.badmintonlab_game.footwork_env_cfg import (
    FootworkEnvCfg,
    FootworkSmallEnvCfg,
)

from export import list_checkpoints, load_policy
from footwork_runs import find_run_dir, short_name, split_run_spec

REPO = Path(__file__).resolve().parents[2]
SKILL_ROOT = REPO / "logs" / "skill"
# 存档写出后至少等这么久再读，免得读到还没写完的文件
_MIN_CHECKPOINT_AGE_S = 30


def log(message: str) -> None:
    print(f"[skill] {message}", flush=True)


def fail(message: str) -> None:
    raise SystemExit(f"[skill] {message}")


def ready_checkpoints(run_dir: Path) -> dict[int, Path]:
    now = time.time()
    return {it: p for it, p in list_checkpoints(run_dir).items() if now - p.stat().st_mtime >= _MIN_CHECKPOINT_AGE_S}


def pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def num(x, unit: str = "", digits: int = 2) -> str:
    return "—" if x is None else f"{x:.{digits}f}{unit}"


def format_table(summary: dict) -> str:
    stand = summary["stand"]
    lines = [
        f"技能体检  {summary['run']}  第 {summary['iteration']} 轮"
        f"（种子 {summary['seed']}，每种距离和方向 {summary['per_condition']} 个球场 × 20 s）",
        f"站立 20 s：{stand['fell_within_20s']}/{stand['courts']} 个球场摔倒（{pct(stand['fall_rate_20s'])}）",
        "",
        "距离    按时到位  到位距离 中位/90%  停稳速度  没动    每球摔倒  两球之间摔倒  球数",
    ]
    for d, s in summary["by_distance"].items():
        lines.append(
            f"{d:>4} m  {pct(s.get('arrive_rate')):>7}  "
            f"{num(s.get('distance_median'))}/{num(s.get('distance_p90'))} m  "
            f"{num(s.get('settle_speed_mean'), ' m/s')}  {pct(s.get('still_rate')):>6}  "
            f"{pct(s.get('fall_per_ball')):>7}  {pct(s.get('fall_between_balls_per_ball')):>10}  {s['balls']:>5}"
        )
    lines += ["", "各方向按时到位率（方向相对出生时的朝向，前 = 朝网）："]
    lines.append("距离    " + "  ".join(f"{name:>4}" for name in fe.DIRECTION_NAMES))
    for d in fe.REACH_DISTANCES:
        row = [c for c in summary["conditions"] if c["distance"] == d]
        lines.append(f"{d:>4g} m  " + "  ".join(f"{pct(c.get('arrive_rate')):>6}" for c in row))
    return "\n".join(lines)


def evaluate(env, plan: dict, checkpoint: Path, steps: int) -> dict:
    policy, iteration, num_obs, _ = load_policy(checkpoint)
    policy = policy.to(env.device)
    torch.manual_seed(args.seed)
    start = time.time()
    # reset 也要放在 inference_mode 里：上一个存档步进时，Isaac Lab 在 inference_mode 下重建了机器人状态等缓存，
    # 在 inference_mode 外原地改写它们会报 "Inplace update to inference tensor outside InferenceMode"
    with torch.inference_mode():
        obs, _ = env.reset()
        env.begin_round()
        for _ in range(steps):
            actions = policy.act_inference(TensorDict({"policy": obs["policy"]}, batch_size=[env.num_envs]))
            obs, _, _, _, _ = env.step(actions)
    records = env.end_round()
    summary = fe.summarize(records, plan["conditions"])
    summary.update(
        {
            "iteration": iteration,
            "checkpoint": str(checkpoint),
            "obs_dim": num_obs,
            "seed": args.seed,
            "steps": steps,
            "per_condition": args.per_condition,
            "stand_courts": args.stand_courts,
            "wall_time_s": round(time.time() - start, 1),
            "time": datetime.datetime.now().isoformat(timespec="seconds"),
        }
    )
    return summary


def save(summary: dict, run_dir: Path, writer: SummaryWriter) -> None:
    out_dir = SKILL_ROOT / run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"model_{summary['iteration']}"
    (out_dir / f"{stem}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    table = format_table(summary)
    (out_dir / f"{stem}.txt").write_text(table + "\n")
    print(table, flush=True)

    it = summary["iteration"]
    row = {
        "time": summary["time"],
        "run": summary["run"],
        "run_dir": run_dir.name,
        "iteration": it,
        "stand_fall_20s": summary["stand"]["fall_rate_20s"],
    }
    writer.add_scalar("Skill/stand_fall_20s", summary["stand"]["fall_rate_20s"], it)
    for d, s in summary["by_distance"].items():
        for key, tag in (
            ("arrive_rate", "arrive"),
            ("fall_per_ball", "fall_per_ball"),
            ("fall_between_balls_per_ball", "fall_between_balls"),
            ("still_rate", "still"),
            ("distance_median", "distance_median"),
            ("settle_speed_mean", "settle_speed"),
        ):
            value = s.get(key)
            row[f"{tag}_{d}m"] = value
            if value is not None:
                writer.add_scalar(f"Skill/{tag}_{d}m", value, it)
    writer.flush()
    summary_csv = SKILL_ROOT / "summary.csv"
    new = not summary_csv.exists()
    with summary_csv.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    if args.steps is not None and not args.no_save:
        fail("--steps 只用于试跑，要和 --no_save 一起用：没跑满 20 s 的结果不能和别的存档比")
    spec, only = split_run_spec(args.run)
    run_dir = find_run_dir(spec)
    checkpoints = ready_checkpoints(run_dir)
    if not checkpoints and not args.watch:
        fail(f"{run_dir} 里还没有可用的存档")
    if only is not None and only not in checkpoints:
        fail(f"{run_dir.name} 没有第 {only} 轮的存档；现有：{', '.join(map(str, sorted(checkpoints)))}")

    # 环境按策略的观测维数选：189 维为提交配置（fw_big、fw_amp、fw_fix 的策略观测都是它），97 维为 fw_small
    while not checkpoints:
        time.sleep(args.poll)
        checkpoints = ready_checkpoints(run_dir)
    _, _, num_obs, _ = load_policy(checkpoints[min(checkpoints)])
    if num_obs == 189:
        env_cfg = FootworkEnvCfg()
    elif num_obs == 97:
        env_cfg = FootworkSmallEnvCfg()
    else:
        fail(f"策略观测是 {num_obs} 维，不认识（步法任务应为 189 或 97 维）")
    plan = fe.build_plan(args.per_condition, args.stand_courts)
    env_cfg = fe.prepare_eval_cfg(env_cfg, len(plan["condition"]))
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device
    env = fe.FootworkEvalEnv(env_cfg, plan)
    steps = args.steps if args.steps is not None else int(env.max_episode_length)
    writer = None if args.no_save else SummaryWriter(log_dir=str(run_dir / "skill"))
    out_dir = SKILL_ROOT / run_dir.name
    log(f"训练 {run_dir.name}：{num_obs} 维观测，{env.num_envs} 个球场，每个存档 {steps} 步")
    try:
        while True:
            done = set()
            if not args.force:
                done = {int(p.stem.split("_")[1]) for p in out_dir.glob("model_*.json")}
            todo = sorted(
                it
                for it in checkpoints
                if (it == only if only is not None else it % args.every == 0) and (it not in done or args.force)
            )
            for it in todo:
                log(f"测第 {it} 轮：{checkpoints[it]}")
                summary = evaluate(env, plan, checkpoints[it], steps)
                summary["run"] = short_name(run_dir)
                if writer is None:
                    print(format_table(summary), flush=True)
                else:
                    save(summary, run_dir, writer)
                log(f"第 {it} 轮测完，用时 {summary['wall_time_s']} s")
            if only is not None or not args.watch:
                break
            args.force = False
            time.sleep(args.poll)
            checkpoints = ready_checkpoints(run_dir)
    finally:
        if writer is not None:
            writer.close()
        env.close()


if __name__ == "__main__":
    # simulation_app.close() 默认立即结束进程（Isaac Sim 的 fast_shutdown），出错时 Python 来不及打印报错，
    # 进程就悄无声息地退出了，所以先自己打印
    try:
        main()
    except SystemExit as e:
        if e.code not in (None, 0):
            print(e.code, file=sys.stderr, flush=True)
        raise
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        sys.stdout.flush()
        simulation_app.close()
