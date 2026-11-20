"""Watch skill training runs, evaluate every new 200-iteration checkpoint, and push Chinese summaries.

S1b runs use the frozen footwork evaluator; stationary-return runs use their dedicated terminal racket-state
evaluator; joint runs get the held-out planned-receive evaluation plus the S1b judge.  Also push once when a run
crashes or exits.

    python scripts/skill/watch_runs.py --runs p1a2_rf p1a2_rf400 --static_return_runs static_return

State (which checkpoints were evaluated / which exits were reported) lives in ``logs/console/watch_state.json``
so a restarted watcher does not repeat messages.  Evaluations run one at a time.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
from notify import send  # noqa: E402

RUN_ROOT = os.path.join(REPO, "logs", "rsl_rl", "t1_skill")
CONSOLE = os.path.join(REPO, "logs", "console")
STATE = os.path.join(CONSOLE, "watch_state.json")
GATE = {"travel_speed": 0.55, "arrival_rate": 0.60, "deadline_stable_rate": 0.60, "fall_rate": 0.02}


def latest(pattern: str) -> str | None:
    hits = sorted(glob.glob(pattern))
    return hits[-1] if hits else None


def run_dir(name: str) -> str | None:
    dirs = [d for d in glob.glob(os.path.join(RUN_ROOT, "*")) if os.path.basename(d).endswith("_" + name)]
    return sorted(dirs)[-1] if dirs else None


def console_log(name: str) -> str | None:
    return latest(os.path.join(CONSOLE, f"{name}_[0-9]*.log"))


def last_metric(text: str, key: str) -> float | None:
    hits = re.findall(rf"{re.escape(key)}:\s*(-?[0-9.]+)", text)
    return float(hits[-1]) if hits else None


def progress(log: str | None) -> tuple[int | None, str]:
    if not log or not os.path.exists(log):
        return None, ""
    with open(log, errors="replace") as f:
        text = f.read()
    it = re.findall(r"Learning iteration (\d+)/\d+", text)
    return (int(it[-1]) if it else None), text


def fmt_pct(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def summarize(name: str, iteration: int, report: dict, baseline: dict | None, log_text: str) -> tuple[str, str]:
    acc = report["acceptance"]
    fb = report.get("failure_breakdown", {}).get("all", {})
    status = "通过" if acc["passed"] else "未通过"
    title = f"{name} {iteration}轮 S1b {status}"
    rows = [
        ("停稳前速度", f"{report['travel_speed']:.3f} m/s", "≥0.55", acc["travel_speed"]),
        ("到位率", fmt_pct(report["arrival_rate"]), "≥60%", acc["arrival_rate"]),
        ("截止稳定率", fmt_pct(report["deadline_stable_rate"]), "≥60%", acc["deadline_stable_rate"]),
        ("跌倒率", fmt_pct(report["fall_rate"]), "≤2%", acc["fall_rate"]),
    ]
    lines = [f"**{name}，第 {iteration} 轮检查点，固定 S1b 评测：{status}**", ""]
    lines += ["| 指标 | 结果 | 门槛 | 达标 |", "| --- | --- | --- | --- |"]
    lines += [f"| {a} | {b} | {c} | {'是' if ok else '否'} |" for a, b, c, ok in rows]
    if fb:
        blocker = fb.get("unstable_top_blocker") or {}
        names = {"speed": "速度", "ang_vel": "角速度", "tilt": "倾斜", "no_foot": "无脚支撑", "racket": "球拍"}
        top = ", ".join(
            f"{names.get(k, k)} {100 * v:.0f}%" for k, v in sorted(blocker.items(), key=lambda kv: -kv[1]) if v
        )
        lines += [
            "",
            f"- 失败拆分：到位 {fmt_pct(fb.get('arrived'))}，跌倒 {fmt_pct(fb.get('fell'))}，"
            f"没进 0.2 m {fmt_pct(fb.get('never_near'))}，进了但不稳 {fmt_pct(fb.get('near_unstable'))}",
            f"- 进了但不稳的主因：{top or '—'}",
            f"- 命令期间球拍碰地：{fmt_pct(fb.get('racket_touch'))}",
        ]
    if baseline:
        lines.append(
            f"- 对照 D200（p1a2_feet，无触地失败规则）：到位 {fmt_pct(baseline['arrival_rate'])}，"
            f"截止稳定 {fmt_pct(baseline['deadline_stable_rate'])}，跌倒 {fmt_pct(baseline['fall_rate'])}，"
            f"速度 {baseline['travel_speed']:.3f}"
        )
    rf = last_metric(log_text, "Task/goto/racket_fail_rate")
    std = last_metric(log_text, "Mean action noise std")
    lines.append(f"- 训练日志：球拍失败率 {fmt_pct(rf)}，动作噪声 std {std if std is not None else '—'}")
    lines.append("- 只是评测结果，未冻结模型；每个 200 轮检查点推送一次。")
    return title, "\n".join(lines)


def summarize_static_return(name: str, iteration: int, report: dict, log_text: str) -> tuple[str, str]:
    title = f"{name} {iteration}轮 拍面轨迹 {fmt_pct(report['state_success_rate'])}"
    pos = report.get("position_error_m") or {}
    vel = report.get("velocity_error_mps") or {}
    face = report.get("face_error_deg") or {}
    path_pos = report.get("trajectory_position_error_m") or {}
    path_vel = report.get("trajectory_velocity_error_mps") or {}
    path_face = report.get("trajectory_face_error_deg") or {}
    lines = [
        f"**{name}，第 {iteration} 轮：终点拍态成功率 {fmt_pct(report['state_success_rate'])}**",
        "",
        "本任务不启用球或碰撞；只评整条甜区轨迹和 t* 时刻的位置、拍速向量、拍面朝向。",
        "",
        "| 指标 | 结果 |",
        "| --- | --- |",
        f"| 终点拍态成功率 | {fmt_pct(report['state_success_rate'])} |",
        f"| 到达终点结算时刻 | {fmt_pct(report['state_evaluated_rate'])} |",
        f"| 终点位置误差均值 | {pos.get('mean', float('nan')):.3f} m |",
        f"| 终点拍速向量误差均值 | {vel.get('mean', float('nan')):.3f} m/s |",
        f"| 终点拍面夹角误差均值 | {face.get('mean', float('nan')):.1f}° |",
        f"| 整段位置误差均值 | {path_pos.get('mean', float('nan')):.3f} m |",
        f"| 整段拍速误差均值 | {path_vel.get('mean', float('nan')):.3f} m/s |",
        f"| 整段拍面误差均值 | {path_face.get('mean', float('nan')):.1f}° |",
        f"| 跌倒率 | {fmt_pct(report['fall_rate'])} |",
        "",
        f"- 全样本 {report['episodes']} 回合；早摔倒和未到达终点结算时刻都计入分母。",
        "- 这是无球轨迹评测，不设晋级门槛，不代表已具备真实回球能力。",
    ]
    std = last_metric(log_text, "Mean action noise std")
    lines.append(f"- 训练动作噪声 std：{std if std is not None else '—'}")
    return title, "\n".join(lines)


def summarize_joint(name: str, iteration: int, report: dict, log_text: str) -> tuple[str, str]:
    """Joint run: held-out planned receives (``eval_joint.py``) and the frozen S1b judge (``eval_s1b.py``)."""
    joint, s1b = report["joint"], report["s1b"]
    a = joint["all"]
    title = f"{name} {iteration}轮 联合 回球 {fmt_pct(a['legal_return_rate'])} 步法到位 {fmt_pct(s1b['arrival_rate'])}"
    lines = [
        f"**{name}，第 {iteration} 轮：留出集规划接球 合法回球 {fmt_pct(a['legal_return_rate'])}；S1b 到位 {fmt_pct(s1b['arrival_rate'])}**",
        "",
        f"规划接球（{a['episodes']} 回合，留出场景，全样本，跌倒与未触球都计入分母）：",
        "",
        "| 指标 | 结果 |",
        "| --- | --- |",
        f"| 截止时刻到位（0.25 m 内、速度<0.5） | {fmt_pct(a['arrived_rate'])} |",
        f"| 触球 | {fmt_pct(a['contact_rate'])} |",
        f"| 合法触球 | {fmt_pct(a['legal_contact_rate'])} |",
        f"| 甜区触球 | {fmt_pct(a['sweet_spot_rate'])} |",
        f"| 过网 | {fmt_pct(a['net_cross_rate'])} |",
        f"| 合法回球（落入对方场内） | {fmt_pct(a['legal_return_rate'])} |",
        f"| 击球时刻拍态达标 | {fmt_pct(a['swing_state_rate'])} |",
        f"| 跌倒 | {fmt_pct(a['fall_rate'])} |",
        "",
        "按所需接近速度（到站位距离 / 规划留出的时间）分档：",
        "",
        "| 档 (m/s) | 回合 | 到位 | 触球 | 合法回球 | 跌倒 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for key, row in joint["by_required_speed"].items():
        if row["episodes"]:
            lines.append(
                f"| {key} | {row['episodes']} | {fmt_pct(row['arrived_rate'])} | {fmt_pct(row['contact_rate'])} | "
                f"{fmt_pct(row['legal_return_rate'])} | {fmt_pct(row['fall_rate'])} |"
            )
    lines += [
        "",
        "步法回归检查（冻结的 S1b 评测，与原验收同一版）：",
        "",
        f"- 到位 {fmt_pct(s1b['arrival_rate'])}，截止稳定 {fmt_pct(s1b['deadline_stable_rate'])}，"
        f"跌倒 {fmt_pct(s1b['fall_rate'])}，停稳前速度 {s1b['travel_speed']:.3f} m/s",
    ]
    for key in ("Receive/speed_limit", "Receive/arrived_rate_inside"):
        value = last_metric(log_text, key)
        if value is not None:
            lines.append(f"- 训练内 {key}：{value:.3f}")
    std = last_metric(log_text, "Mean action noise std")
    lines.append(f"- 训练动作噪声 std：{std if std is not None else '—'}")
    return title, "\n".join(lines)


def evaluate(ckpt: str, kind: str = "s1b") -> dict | None:
    if kind == "joint":
        joint, s1b = evaluate(ckpt, "joint_receive"), evaluate(ckpt, "s1b")
        return {"joint": joint, "s1b": s1b} if joint and s1b else None
    stem = os.path.splitext(os.path.basename(ckpt))[0]
    prefix = {"static_return": "static_return", "joint_receive": "joint"}.get(kind, "s1b")
    out = os.path.join(os.path.dirname(ckpt), f"{prefix}_{stem}.json")
    tag = os.path.basename(os.path.dirname(ckpt)).split("_", 2)[-1]
    log = os.path.join(CONSOLE, f"eval_{prefix}_{tag}_{stem}.log")
    script = {"static_return": "eval_static_return.py", "joint_receive": "eval_joint.py"}.get(kind, "eval_s1b.py")
    cmd = [sys.executable, f"scripts/skill/{script}", "--headless", "--checkpoint", ckpt]
    with open(log, "w") as f:
        code = subprocess.call(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, timeout=3600)
    if code != 0 or not os.path.exists(out):
        print(f"[watch] eval failed ({code}) for {ckpt}, see {log}", flush=True)
        return None
    with open(out) as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--static_return_runs", nargs="*", default=[])
    p.add_argument("--joint_runs", nargs="*", default=[])
    p.add_argument("--every", type=int, default=200)
    p.add_argument("--poll", type=float, default=60.0)
    p.add_argument("--baseline", default=None)
    a = p.parse_args()
    if not a.runs and not a.static_return_runs and not a.joint_runs:
        p.error("provide at least one S1b, stationary-return or joint run")
    jobs = (
        [(name, "s1b") for name in a.runs]
        + [(name, "static_return") for name in a.static_return_runs]
        + [(name, "joint") for name in a.joint_runs]
    )
    baseline = None
    if a.baseline and os.path.exists(a.baseline):
        with open(a.baseline) as f:
            baseline = json.load(f)
    state = {"evaluated": [], "exited": []}
    if os.path.exists(STATE):
        with open(STATE) as f:
            state.update(json.load(f))

    def save():
        with open(STATE, "w") as f:
            json.dump(state, f, indent=1)

    print(f"[watch] jobs={jobs} every={a.every}", flush=True)
    while True:
        for name, kind in jobs:
            d = run_dir(name)
            log = console_log(name)
            iteration, text = progress(log)
            if d:
                ckpts = []
                for path in glob.glob(os.path.join(d, "model_*.pt")):
                    n = int(re.search(r"model_(\d+)\.pt$", path).group(1))
                    if n > 0 and n % a.every == 0 and path not in state["evaluated"]:
                        ckpts.append((n, path))
                for n, path in sorted(ckpts):
                    if time.time() - os.path.getmtime(path) < 20:
                        continue  # still being written
                    print(f"[watch] evaluating {path}", flush=True)
                    report = evaluate(path, kind)
                    if report is None:
                        send(
                            f"{name} {n}轮 评测失败",
                            f"{name} 第 {n} 轮检查点的 {kind} 评测没有跑完，请查看控制台日志。",
                        )
                    elif kind == "static_return":
                        send(*summarize_static_return(name, n, report, text))
                    elif kind == "joint":
                        send(*summarize_joint(name, n, report, text))
                    else:
                        send(*summarize(name, n, report, baseline, text))
                    state["evaluated"].append(path)
                    save()
            if log and log not in state["exited"]:
                tail = text[-4000:]
                m = re.search(r"\[launcher\] exit code (\d+)", tail)
                crashed = "Traceback" in tail
                if m or crashed:
                    code = m.group(1) if m else "?"
                    kind = "崩溃" if crashed or code != "0" else "结束"
                    send(
                        f"{name} 训练{kind}",
                        f"{name} 训练{kind}（退出码 {code}），停在第 {iteration} 轮。"
                        + ("控制台日志里有 Traceback，需要排查。" if crashed else ""),
                    )
                    state["exited"].append(log)
                    save()
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
