"""技能体检：在固定考题上测步法存档会不会站、会不会按时走到位（设计见 doc/10 §7.1）。

用法（推荐用 ``bl-skill`` 包装命令；在仓库根目录下运行）::

    bl-skill fw_big                        # 该训练每 500 轮的存档（已测过的跳过）
    bl-skill fw_big@1000                   # 只测第 1000 轮
    bl-skill fw_big --every 250            # 每 250 轮一个
    bl-skill fw_fix --every 250 --watch    # 测完已有的，再等新存档；适合放进 tmux
    bl-skill fw_big@6000 --exam grid       # 网格考题（距离 × 时间预算，限时步法用）

考题（footwork_eval.py）：站立 128 个球场，看 20 s 里摔不摔；到位 4 种距离（0.5、1、2、3 m）× 8 个方向 ×
每种 24 个球场，球来回往返，20 s 里每个球场答 5–6 球。种子固定，所有存档的考题完全相同。
策略取确定性输出（与导出的 TorchScript 模型相同）。

结果写到 ``logs/skill/<训练目录名>/model_<轮数>.json`` 和 ``.txt``，并在 ``logs/skill/summary.csv`` 追加一行；
同时写进训练目录的 ``skill/`` 子目录，TensorBoard 里与训练曲线放在一起（标签 ``Skill/*``）。

网格考题（``--exam grid``，footwork_eval.build_grid_plan）：距离 0.5–3.5 m × 预算 0.6–2.5 s × 8 个方向，
每种 ``--per_cell`` 个球场。到位按捕获点判定并要求保持 0.3 s，同时记旧判定。结果写到 ``model_<轮数>_grid.json``
和 ``.txt``、``logs/skill/summary_grid.csv``，TensorBoard 标签 ``SkillGrid/*``。

准备窗口考题（``--exam ready``，doc/12 L3）：题目同网格考题，到位按“击球前 0.25 s 起一直准备好”判定（躯干和捕获点在圈内、
水平速度 < 0.3 m/s、脚着地、倾斜 < 20°），另记提前量。结果写到 ``model_<轮数>_ready.*``、``logs/skill/summary_ready.csv``，
TensorBoard 标签 ``SkillReady/*``。
"""

import argparse
import csv
import datetime
import json
import re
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
parser.add_argument("--delay", type=int, default=None, help="诊断用：执行器延迟固定为这么多个物理步（评测是 2–8 随机）")
parser.add_argument("--stochastic", action="store_true", help="诊断用：按训练时的分布采样动作，而不是取确定性输出")
parser.add_argument("--min_iter", type=int, default=0, help="只测轮数不小于它的存档（续训的线跳过起点那一轮）")
parser.add_argument(
    "--exam",
    choices=("basic", "grid", "ready"),
    default="basic",
    help="basic：原来的考题；grid：距离 × 时间预算（捕获点 + 保持）；ready：同样的题目，按击球前准备窗口判定",
)
parser.add_argument("--per_cell", type=int, default=4, help="网格考题每种距离、预算、方向的球场数")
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


def diag_suffix() -> str:
    return (f"_d{args.delay}" if args.delay is not None else "") + ("_stoch" if args.stochastic else "")


def format_jitter(jit: dict) -> list[str]:
    """抖动（doc/12 L2）：分阶段的指标。"""
    if not jit:
        return []
    lines = [
        "",
        "抖动（分阶段；关节速度单位 rad/s，角速度 rad/s，速度 m/s）",
        "阶段    步数占比  关节速度 腿腰/左臂/右臂   动作翻转率  动作二阶差分  每脚每秒落地  角速度  水平速度",
    ]
    total = sum(e["steps"] for k, e in jit.items() if isinstance(e, dict))
    for key in fe.JITTER_PHASES:
        name = fe.JITTER_PHASE_NAMES[key]
        e = jit.get(key)
        if not e:
            continue
        jv = "/".join(num(e.get(f"joint_vel_rms_{g}"), digits=2) for g in ("legs", "left_arm", "right_arm"))
        lines.append(
            f"{name:4}  {pct(e['steps'] / max(total, 1)):>7}  {jv:>20}  {pct(e.get('action_flip_rate')):>9}  "
            f"{num(e.get('action_d2_rms'), digits=3):>11}  {num(e.get('landings_per_foot_s')):>11}  "
            f"{num(e.get('angvel_rms')):>6}  {num(e.get('speed_mean')):>7}"
        )
    lines.append(f"关节超速的控制步数（非开局 0.5 s）：{jit.get('overspeed_steps')}")
    if "stand_hf_frac_median" in jit:
        lines.append(f"站立考题：躯干角速度 2 Hz 以上的能量占比（中位数）{pct(jit['stand_hf_frac_median'])}")
    return lines


def write_jitter_scalars(writer: SummaryWriter, prefix: str, jit: dict, it: int) -> None:
    for name, e in jit.items():
        if not isinstance(e, dict):
            continue
        for key, value in e.items():
            if key != "steps" and value is not None:
                writer.add_scalar(f"{prefix}/jitter/{name}/{key}", value, it)
    if "stand_hf_frac_median" in jit:
        writer.add_scalar(f"{prefix}/jitter/stand_hf_frac_median", jit["stand_hf_frac_median"], it)
    writer.add_scalar(f"{prefix}/jitter/overspeed_steps", jit.get("overspeed_steps", 0), it)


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
    lines += format_jitter(summary.get("jitter", {}))
    return "\n".join(lines)


GRID_EXAMS = {
    "grid": ("_grid", "SkillGrid", "summary_grid.csv"),
    "ready": ("_ready", "SkillReady", "summary_ready.csv"),
}


def format_grid_table(summary: dict) -> str:
    budgets = sorted({c["budget"] for c in summary["cells"]})
    distances = sorted({c["distance"] for c in summary["cells"]})
    cell = {(c["distance"], c["budget"]): c for c in summary["cells"]}
    lines = [
        f"网格考题  {summary['run']}  第 {summary['iteration']} 轮"
        f"（种子 {summary['seed']}，每种距离、预算、方向 {summary['per_cell']} 个球场 × 20 s）",
        (
            "到位（新）：击球前 0.25 s 起一直满足躯干和捕获点在圈内、速度 < 0.3 m/s、脚着地、倾斜 < 20°；"
            if summary.get("exam") == "ready"
            else "到位（新）：结算时捕获点离目标 < 0.3 m，且 0.3 s 后仍在圈内、脚着地、速度 < 0.3 m/s；"
        )
        + "到位（旧）：结算时躯干离目标 < 0.3 m",
    ]

    def block(title: str, key: str, fmt) -> None:
        lines.extend(["", title, "距离\\预算 " + "".join(f"{b:>8g}s" for b in budgets)])
        for d in distances:
            vals = [cell.get((d, b), {}).get(key) for b in budgets]
            lines.append(f"{d:>6g} m  " + "".join(f"{fmt(v):>9}" for v in vals))

    block("到位率（新判定）", "success", pct)
    block("到位率（旧判定）", "success_torso", pct)
    if summary.get("exam") == "ready":
        block("提前量中位数（s，站稳到击球还剩多久）", "lead_median", lambda v: num(v))
    block("旧判定算到位、新判定不算的比例", "old_not_new", pct)
    block("  其中冲过头：躯干在圈内，但结算时捕获点已出圈", "overshoot", pct)
    block("没停住：结算时捕获点在圈内，0.3 s 后出圈、还在动或没着地（不论旧判定）", "hold_fail", pct)
    block("途中峰值速度（m/s，平均）", "peak_speed_mean", lambda v: num(v))
    block("每球摔倒（含保持期间）", "fall_per_ball", pct)
    lines.extend(["", "距离    T50新  T80新  T50旧  T80旧  峰值速度最大"])
    for d, e in summary["by_distance"].items():
        t = [e.get(k) for k in ("T50_new", "T80_new", "T50_torso", "T80_torso")]
        lines.append(
            f"{d:>4} m  "
            + "  ".join(f"{('—' if v is None else f'{v:g}s'):>5}" for v in t)
            + f"  {num(e.get('peak_speed_max'), ' m/s')}"
        )
    if "peak_speed_p95" in summary:
        lines.append(
            f"\n全部球的峰值速度 95% 分位 {summary['peak_speed_p95']:.2f} m/s，"
            f"峰值加速度 95% 分位 {summary['peak_accel_p95']:.2f} m/s²"
        )
    lines += format_jitter(summary.get("jitter", {}))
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
            act = policy.act if args.stochastic else policy.act_inference
            actions = act(TensorDict({"policy": obs["policy"]}, batch_size=[env.num_envs]))
            obs, _, _, _, _ = env.step(actions)
    records = env.end_round()
    if args.exam in GRID_EXAMS:
        summary = fe.summarize_grid(records, plan["conditions"])
    else:
        summary = fe.summarize(records, plan["conditions"])
    summary.update(
        {
            "iteration": iteration,
            "checkpoint": str(checkpoint),
            "obs_dim": num_obs,
            "seed": args.seed,
            "steps": steps,
            "exam": args.exam,
            "per_condition": args.per_condition,
            "per_cell": args.per_cell,
            "stand_courts": args.stand_courts,
            "wall_time_s": round(time.time() - start, 1),
            "time": datetime.datetime.now().isoformat(timespec="seconds"),
        }
    )
    return summary


def save_grid(summary: dict, run_dir: Path, writer: SummaryWriter) -> None:
    out_dir = SKILL_ROOT / run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix, tag, csv_name = GRID_EXAMS[args.exam]
    stem = f"model_{summary['iteration']}{suffix}{diag_suffix()}"
    (out_dir / f"{stem}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    table = format_grid_table(summary)
    (out_dir / f"{stem}.txt").write_text(table + "\n")
    print(table, flush=True)
    if diag_suffix():
        return
    if summary.get("jitter"):
        write_jitter_scalars(writer, tag, summary["jitter"], summary["iteration"])

    it = summary["iteration"]
    row = {"time": summary["time"], "run": summary["run"], "run_dir": run_dir.name, "iteration": it}
    for d, e in summary["by_distance"].items():
        for key in ("T50_new", "T80_new", "T50_torso", "T80_torso", "peak_speed_max"):
            row[f"{key}_{d}m"] = e.get(key)
            if e.get(key) is not None:
                writer.add_scalar(f"{tag}/{key}_{d}m", e[key], it)
    for c in summary["cells"]:
        if c.get("success") is not None:
            writer.add_scalar(f"{tag}/success/d{c['distance']:g}_T{c['budget']:g}", c["success"], it)
    for key in ("peak_speed_p95", "peak_accel_p95"):
        if key in summary:
            row[key] = summary[key]
            writer.add_scalar(f"{tag}/{key}", summary[key], it)
    writer.flush()
    summary_csv = SKILL_ROOT / csv_name
    new = not summary_csv.exists()
    with summary_csv.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def save(summary: dict, run_dir: Path, writer: SummaryWriter) -> None:
    out_dir = SKILL_ROOT / run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"model_{summary['iteration']}{diag_suffix()}"
    (out_dir / f"{stem}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    table = format_table(summary)
    (out_dir / f"{stem}.txt").write_text(table + "\n")
    print(table, flush=True)
    if diag_suffix():
        return
    if summary.get("jitter"):
        write_jitter_scalars(writer, "Skill", summary["jitter"], summary["iteration"])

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
    while True:
        try:
            run_dir = find_run_dir(spec)
            break
        except SystemExit:
            # --watch 常和 bl-train 一起启动，训练目录要过几秒才建好；不 --watch 时照旧直接报错
            if not args.watch:
                raise
            time.sleep(min(args.poll, 30))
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
    if args.exam in GRID_EXAMS:
        plan = fe.build_grid_plan(args.per_cell)
        prepare = fe.prepare_ready_cfg if args.exam == "ready" else fe.prepare_grid_cfg
        env_cfg = prepare(env_cfg, len(plan["condition"]))
    else:
        plan = fe.build_plan(args.per_condition, args.stand_courts)
        env_cfg = fe.prepare_eval_cfg(env_cfg, len(plan["condition"]))
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device
    if args.delay is not None:
        # 诊断：所有执行器的指令延迟固定为 args.delay 个物理步
        for actuator in env_cfg.scene.robot_0.actuators.values():
            actuator.min_delay = args.delay
            actuator.max_delay = args.delay
    env = fe.FootworkEvalEnv(env_cfg, plan)
    steps = args.steps if args.steps is not None else int(env.max_episode_length)
    writer = None if args.no_save else SummaryWriter(log_dir=str(run_dir / "skill"))
    out_dir = SKILL_ROOT / run_dir.name
    log(f"训练 {run_dir.name}：{num_obs} 维观测，{args.exam} 考题，{env.num_envs} 个球场，每个存档 {steps} 步")
    # 已经测过的存档：原来的考题是 model_<轮数>.json，网格考题是 model_<轮数>_grid.json
    suffix = (GRID_EXAMS[args.exam][0] if args.exam in GRID_EXAMS else "") + diag_suffix()
    done_pattern = re.compile(rf"model_(\d+){suffix}\.json")
    try:
        while True:
            done = set()
            if not args.force:
                done = {int(m.group(1)) for p in out_dir.glob("model_*.json") if (m := done_pattern.fullmatch(p.name))}
            todo = sorted(
                it
                for it in checkpoints
                if (it == only if only is not None else (it % args.every == 0 and it >= args.min_iter))
                and (it not in done or args.force)
            )
            for it in todo:
                log(f"测第 {it} 轮：{checkpoints[it]}")
                summary = evaluate(env, plan, checkpoints[it], steps)
                summary["run"] = short_name(run_dir)
                if writer is None:
                    print((format_grid_table if args.exam in GRID_EXAMS else format_table)(summary), flush=True)
                elif args.exam in GRID_EXAMS:
                    save_grid(summary, run_dir, writer)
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
