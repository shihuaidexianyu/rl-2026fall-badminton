"""校验 L4 对照评测产物，并幂等更新 doc/16 与 doc/11。"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = Path("/personal_fast_storage/badminton/results/queues/m1_l4_20261106")
SPECS = {
    "Control": "fw_m1b_l4_ctrl@11998",
    "L4 Target": "fw_m1b_l4_target@11998",
}
SEQUENCE_READY = ROOT / "logs/skill/2026-11-05_21-58-59_fw_m1b_seq/model_11499_ready.json"
DOC16 = ROOT / "doc/16-M1b连续行动实验.md"
DOC11 = ROOT / "doc/11-工作交接.md"
DOC17 = ROOT / "doc/17-Codex接手说明.md"
CST = dt.timezone(dt.timedelta(hours=8), "CST")


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def atomic_write(path: Path, text: str):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def replace_marker(text: str, start: str, end: str, body: str) -> str:
    block = f"{start}\n{body.rstrip()}\n{end}"
    if start in text and end in text:
        left = text.index(start)
        right = text.index(end, left) + len(end)
        return text[:left] + block + text[right:]
    return text.rstrip() + "\n\n" + block + "\n"


def is_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_continuation(data, checkpoint: str):
    errors = []
    if not isinstance(data, dict):
        return ["连续考题结果缺失"]
    for key, expected in {"checkpoint": checkpoint, "seed": 0, "repeats": 4, "compact": False}.items():
        if data.get(key) != expected:
            errors.append(f"连续考题 {key} 不匹配")
    overall = data.get("overall", {})
    if overall.get("trials") != 2592:
        errors.append("连续考题未覆盖 2592 试次")
    for key in (
        "pair_success",
        "first_success",
        "second_success",
        "fall_rate",
        "energy_j_mean",
        "racket_std_cm_median_ready_only",
        "racket_target_distance_m_median_all_valid",
        "racket_target_distance_m_p90_all_valid",
    ):
        if not is_number(overall.get(key)):
            errors.append(f"连续考题指标 {key} 缺失")
    if len(data.get("conditions", [])) != 648 or len(data.get("by_turn", {})) != 9:
        errors.append("连续考题分组不完整")
    return errors


def validate_ready(data, checkpoint: str):
    errors = []
    if not isinstance(data, dict):
        return ["原准备考题结果缺失"]
    for key, expected in {
        "iteration": 11998,
        "checkpoint": checkpoint,
        "obs_dim": 189,
        "exam": "ready",
        "seed": 0,
        "steps": 1000,
        "per_cell": 4,
    }.items():
        if data.get(key) != expected:
            errors.append(f"原准备考题 {key} 不匹配")
    cells = data.get("cells", [])
    if len(cells) != 49 or any(int(c.get("balls", 0)) < 1 for c in cells):
        errors.append("原准备考题未覆盖 49 格或存在空格")
    jitter = data.get("jitter")
    if not isinstance(jitter, dict):
        errors.append("原准备考题缺少 L2 抖动记录")
    else:
        for phase in ("move", "arrive", "recover", "wait"):
            values = jitter.get(phase, {})
            for key in (
                "joint_vel_rms_left_arm",
                "joint_vel_rms_right_arm",
                "landings_per_foot_s",
                "angvel_rms",
                "action_flip_rate",
            ):
                if not is_number(values.get(key)):
                    errors.append(f"L2 抖动指标 {phase}.{key} 缺失")
    return errors


def weighted_ready(data):
    cells = data["cells"]
    total = sum(int(cell["balls"]) for cell in cells)
    return {
        "success": sum(float(cell["success"]) * int(cell["balls"]) for cell in cells) / total,
        "fall": sum(float(cell["fall_per_ball"]) * int(cell["balls"]) for cell in cells) / total,
    }


def pct(value):
    return f"{100.0 * value:.2f}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-run-dir", required=True)
    parser.add_argument("--target-run-dir", required=True)
    args = parser.parse_args()
    continuation_path = WORK / "continuation_l4.json"
    continuation = read_json(continuation_path)
    sequence_ready = read_json(SEQUENCE_READY)
    run_dirs = {"Control": args.control_run_dir, "L4 Target": args.target_run_dir}
    results = {}
    errors = []
    for label, spec in SPECS.items():
        run_dir = run_dirs[label]
        checkpoint = str(ROOT / "logs/rsl_rl/badmintonlab_footwork" / run_dir / "model_11998.pt")
        key = spec
        errors.extend(f"{label}: {e}" for e in validate_continuation((continuation or {}).get(key), checkpoint))
        ready_path = ROOT / "logs/skill" / run_dir / "model_11998_ready.json"
        ready = read_json(ready_path)
        errors.extend(f"{label}: {e}" for e in validate_ready(ready, checkpoint))
        if ready:
            results[label] = {
                "continuation": continuation[key]["overall"],
                "ready": weighted_ready(ready),
                "jitter": ready.get("jitter", {}),
                "run_dir": run_dir,
            }

    if not isinstance(sequence_ready, dict) or not isinstance(sequence_ready.get("jitter"), dict):
        errors.append("Sequence@11499 的 L2 抖动基线缺失")

    if errors:
        atomic_write(
            WORK / "m1l4_completion_status.json",
            json.dumps({"complete": False, "errors": errors}, ensure_ascii=False, indent=2) + "\n",
        )
        raise SystemExit("L4 汇总核验失败：" + "；".join(errors))

    control = results["Control"]
    target = results["L4 Target"]
    c = control["continuation"]
    t = target["continuation"]
    cs = control["ready"]
    ts = target["ready"]
    jitter_rows = []
    for label, jitter in (
        ("Sequence@11499", sequence_ready["jitter"]),
        ("L4 Control", control["jitter"]),
        ("L4 Target", target["jitter"]),
    ):
        for phase in ("move", "arrive", "recover", "wait"):
            values = jitter.get(phase, {})
            if not values:
                continue
            jitter_rows.append(
                f"| {label} | {phase} | {values.get('joint_vel_rms_left_arm', float('nan')):.2f} / "
                f"{values.get('joint_vel_rms_right_arm', float('nan')):.2f} rad/s | "
                f"{values.get('landings_per_foot_s', float('nan')):.3f} | "
                f"{values.get('angvel_rms', float('nan')):.3f} | "
                f"{values.get('action_flip_rate', float('nan')):.3f} |"
            )
    timestamp = dt.datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S CST")
    report = f"""### L4 球拍预先到位对照（{timestamp}）

两条线都从 `fw_m1b_seq@11499` 续训 500 轮，16384 场地、4 个 PyTorch 线程、32 个小批次、seed 42，前 100 轮只训练价值网络。Control 保持 Sequence 原任务和奖励；L4 Target 额外加入击球前 0.25 s 的甜区目标势函数差，并在有效击球时刻结算一次 `exp(-距离/σ)`，σ 从 0.3 m 逐步收紧到 0.1 m。两条线只在这项奖励上不同。

| 指标 | Sequence 续训对照 | L4 Target |
|---|---:|---:|
| 连续考题两段均成功 | {pct(c['pair_success'])} | {pct(t['pair_success'])} |
| 连续考题摔倒率 | {pct(c['fall_rate'])} | {pct(t['fall_rate'])} |
| B 准备耗时中位数（成功样本） | {c['second_prepare_s_median_success_only']:.2f} s | {t['second_prepare_s_median_success_only']:.2f} s |
| 击球时甜区到目标距离中位数 | {c['racket_target_distance_m_median_all_valid']:.3f} m | {t['racket_target_distance_m_median_all_valid']:.3f} m |
| 击球时甜区到目标距离 P90 | {c['racket_target_distance_m_p90_all_valid']:.3f} m | {t['racket_target_distance_m_p90_all_valid']:.3f} m |
| 准备窗口球拍位置波动中位数 | {c['racket_std_cm_median_ready_only']:.2f} cm | {t['racket_std_cm_median_ready_only']:.2f} cm |
| 连续考题机械能均值 | {c['energy_j_mean']:.1f} J | {t['energy_j_mean']:.1f} J |
| 原准备考题加权成功率 | {pct(cs['success'])} | {pct(ts['success'])} |
| 原准备考题加权摔倒率 | {pct(cs['fall'])} | {pct(ts['fall'])} |

### L2 抖动代理指标

与共同起点 `fw_m1b_seq@11499` 比较。指标是代理量，仍与任务成功、摔倒和 L4 拍球距离一起判断。

| 策略 | 阶段 | 左/右臂关节速度 RMS | 每脚落地次数/s | 躯干角速度 RMS | 动作翻转率 |
|---|---|---:|---:|---:|---:|
{chr(10).join(jitter_rows)}

评测已完整通过产物和口径核验；这不等于 L4 过关。按 L4 目标重点比较击球时甜区距离，同时要求 L3 原准备考题不退步、摔倒和机械能没有不可接受的代价。结果与原始张量分别保存在 `{continuation_path}` 和相邻 `.pt` 文件；原准备考题结果位于 `logs/skill/` 对应训练目录。表中 L2 项是准备考题上的运动代理量；2–6 Hz 力矩频谱等诊断仍未覆盖，所以不能据此宣布 G1 完成。
"""
    text16 = replace_marker(
        DOC16.read_text(), "<!-- M1L4_START -->", "<!-- M1L4_END -->", report
    )
    atomic_write(DOC16, text16)
    handoff = f"**L4 课程结果（{timestamp}）：** L4 对照和甜区目标线已完成正式训练与考题；结果见 [doc/16](16-M1b连续行动实验.md) 的 L4 部分。Control/L4 Target 的击球时甜区距离分别为 {c['racket_target_distance_m_median_all_valid']:.3f}/{t['racket_target_distance_m_median_all_valid']:.3f} m，连续成功率 {pct(c['pair_success'])}/{pct(t['pair_success'])}；是否晋级按原准备考题不退步、摔倒和 L2 稳定指标综合决定，不能仅凭训练完成宣布 G1 已完成。"
    text11 = replace_marker(
        DOC11.read_text(), "<!-- M1L4_STATUS_START -->", "<!-- M1L4_STATUS_END -->", handoff
    )
    atomic_write(DOC11, text11)
    current = (
        f"**当前接手状态（{timestamp}）：** L4 球拍目标对照训练和自动评测已结束；完整数值及限制见 [doc/16](16-M1b连续行动实验.md) 的 L4 部分。评测完成不自动代表 L4/G1 过关。"
    )
    atomic_write(
        DOC17,
        replace_marker(
            DOC17.read_text(), "<!-- M1L4_CURRENT_START -->", "<!-- M1L4_CURRENT_END -->", current
        ),
    )
    status = {
        "complete": True,
        "time": timestamp,
        "result": results,
        "documents_updated": [str(DOC16), str(DOC11)],
        "report": str(WORK / "m1l4_completion_report.md"),
    }
    atomic_write(WORK / "m1l4_completion_report.md", report)
    atomic_write(WORK / "m1l4_completion_status.json", json.dumps(status, ensure_ascii=False, indent=2) + "\n")
    print(f"L4 评测汇总完成，文档已更新：{status['report']}", flush=True)


if __name__ == "__main__":
    main()
