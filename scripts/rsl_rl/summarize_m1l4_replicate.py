"""汇总 L4 seed43 复核，并把结果追加到实验文档。"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = Path("/personal_fast_storage/badminton/results/queues/m1_l4_20261106")
DOC16 = ROOT / "doc/16-M1b连续行动实验.md"
DOC11 = ROOT / "doc/11-工作交接.md"
DOC17 = ROOT / "doc/17-Codex接手说明.md"
SPECS = {"Control": "fw_m1b_l4_ctrl_s43@11998", "L4 Target": "fw_m1b_l4_target_s43@11998"}
SEQUENCE_READY = ROOT / "logs/skill/2026-11-05_21-58-59_fw_m1b_seq/model_11499_ready.json"
CST = dt.timezone(dt.timedelta(hours=8), "CST")


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def atomic_write(path, text):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text.rstrip() + "\n")
    temporary.replace(path)


def replace_marker(text, start, end, body):
    block = f"{start}\n{body.rstrip()}\n{end}"
    if start in text and end in text:
        left = text.index(start)
        right = text.index(end, left) + len(end)
        return text[:left] + block + text[right:]
    return text.rstrip() + "\n\n" + block + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-run-dir", required=True)
    parser.add_argument("--target-run-dir", required=True)
    args = parser.parse_args()
    continuation = read_json(WORK / "continuation_l4_seed43.json")
    sequence_ready = read_json(SEQUENCE_READY)
    ready_data = {}
    run_dirs = {"Control": args.control_run_dir, "L4 Target": args.target_run_dir}
    errors = []
    for label, spec in SPECS.items():
        run_dir = run_dirs[label]
        checkpoint = str(ROOT / "logs/rsl_rl/badmintonlab_footwork" / run_dir / "model_11998.pt")
        summary = (continuation or {}).get(spec)
        if not isinstance(summary, dict):
            errors.append(f"{label} 连续考题结果缺失")
        else:
            overall = summary.get("overall", {})
            if (summary.get("seed") != 0 or summary.get("repeats") != 4 or summary.get("compact") is not False
                    or overall.get("trials") != 2592 or len(summary.get("conditions", [])) != 648):
                errors.append(f"{label} 连续考题口径或覆盖率错误")
            if summary.get("checkpoint") != checkpoint:
                errors.append(f"{label} 连续考题存档不匹配")
            for key in (
                "pair_success",
                "fall_rate",
                "second_prepare_s_median_success_only",
                "racket_std_cm_median_ready_only",
                "racket_target_distance_m_median_all_valid",
                "racket_target_distance_m_p90_all_valid",
                "energy_j_mean",
            ):
                if type(overall.get(key)) not in (int, float) or not math.isfinite(overall[key]):
                    errors.append(f"{label} 连续指标 {key} 缺失")
        ready_path = ROOT / "logs/skill" / run_dir / "model_11998_ready.json"
        ready = read_json(ready_path)
        if not isinstance(ready, dict):
            errors.append(f"{label} 原准备考题结果缺失")
        elif (
            ready.get("iteration") != 11998
            or ready.get("checkpoint") != checkpoint
            or ready.get("exam") != "ready"
            or ready.get("seed") != 0
            or ready.get("steps") != 1000
            or ready.get("per_cell") != 4
            or len(ready.get("cells", [])) != 49
            or any(int(cell.get("balls", 0)) < 1 for cell in ready.get("cells", []))
        ):
            errors.append(f"{label} 原准备考题口径不匹配")
        else:
            cells = ready["cells"]
            total = sum(int(c["balls"]) for c in cells)
            jitter = ready.get("jitter")
            if not isinstance(jitter, dict):
                errors.append(f"{label} 缺少 L2 抖动记录")
            else:
                for phase in ("move", "arrive", "recover", "wait"):
                    values = jitter.get(phase, {})
                    for metric in (
                        "joint_vel_rms_left_arm",
                        "joint_vel_rms_right_arm",
                        "landings_per_foot_s",
                        "angvel_rms",
                        "action_flip_rate",
                    ):
                        if type(values.get(metric)) not in (int, float) or not math.isfinite(values[metric]):
                            errors.append(f"{label} L2 指标 {phase}.{metric} 缺失")
            ready_data[label] = {
                "success": sum(float(c["success"]) * int(c["balls"]) for c in cells) / total,
                "fall": sum(float(c["fall_per_ball"]) * int(c["balls"]) for c in cells) / total,
                "jitter": jitter if isinstance(jitter, dict) else {},
            }
    if not isinstance(sequence_ready, dict) or not isinstance(sequence_ready.get("jitter"), dict):
        errors.append("Sequence@11499 的 L2 抖动基线缺失")
    if errors:
        raise SystemExit("seed43 结果核验失败：" + "；".join(errors))

    results = {label: continuation[spec]["overall"] for label, spec in SPECS.items()}
    c, t = results["Control"], results["L4 Target"]
    jitter_rows = []
    for label, jitter in (
        ("Sequence@11499", sequence_ready["jitter"]),
        ("L4 Control seed43", ready_data["Control"]["jitter"]),
        ("L4 Target seed43", ready_data["L4 Target"]["jitter"]),
    ):
        for phase in ("arrive", "wait"):
            values = jitter[phase]
            jitter_rows.append(
                f"| {label} | {phase} | {values['joint_vel_rms_left_arm']:.2f} / "
                f"{values['joint_vel_rms_right_arm']:.2f} rad/s | "
                f"{values['landings_per_foot_s']:.3f} | {values['angvel_rms']:.3f} | "
                f"{values['action_flip_rate']:.3f} |"
            )
    stamp = dt.datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S CST")
    report = f"""### L4 第二随机种子复核（{stamp}）

为检查 L4 奖励效果是否只出现在单个训练种子，又以 seed 43 从同一 `fw_m1b_seq@11499` 存档续训 Control 和 L4 Target；环境数、PPO 批量、迭代数和价值网络预热与 seed 42 完全相同。考题种子仍为 0，便于与 seed 42 的固定考题口径对照。

| 指标 | Sequence 续训对照 | L4 Target |
|---|---:|---:|
| 连续考题两段均成功 | {c['pair_success']:.2%} | {t['pair_success']:.2%} |
| 连续考题摔倒率 | {c['fall_rate']:.2%} | {t['fall_rate']:.2%} |
| B 准备耗时中位数（成功样本） | {c['second_prepare_s_median_success_only']:.2f} s | {t['second_prepare_s_median_success_only']:.2f} s |
| 击球时甜区到目标距离中位数 | {c['racket_target_distance_m_median_all_valid']:.3f} m | {t['racket_target_distance_m_median_all_valid']:.3f} m |
| 击球时甜区到目标距离 P90 | {c['racket_target_distance_m_p90_all_valid']:.3f} m | {t['racket_target_distance_m_p90_all_valid']:.3f} m |
| 准备窗口球拍位置波动中位数 | {c['racket_std_cm_median_ready_only']:.2f} cm | {t['racket_std_cm_median_ready_only']:.2f} cm |
| 连续考题机械能均值 | {c['energy_j_mean']:.1f} J | {t['energy_j_mean']:.1f} J |
| 原准备考题加权成功率 | {ready_data['Control']['success']:.2%} | {ready_data['L4 Target']['success']:.2%} |
| 原准备考题加权摔倒率 | {ready_data['Control']['fall']:.2%} | {ready_data['L4 Target']['fall']:.2%} |

| 策略 | 阶段 | 左/右臂关节速度 RMS | 每脚落地次数/s | 躯干角速度 RMS | 动作翻转率 |
|---|---|---:|---:|---:|---:|
{chr(10).join(jitter_rows)}

产物已按 2592 个连续考题试次和 49 格覆盖的原准备考题核验。每格球数由完整 20 s 考题中的实际发球数决定，并非固定等于 4；第二种子用于检查方向是否复现，不应把两种子合并后掩盖单种子差异。L4/G1 是否过关仍按任务成功、摔倒、球拍距离和稳定性指标一起判断。原始结果：`continuation_l4_seed43.json` 及相邻 `.pt` 文件。
"""
    atomic_write(
        DOC16,
        replace_marker(DOC16.read_text(), "<!-- M1L4_REPLICATE_START -->", "<!-- M1L4_REPLICATE_END -->", report),
    )
    handoff = f"**L4 seed43 复核完成（{stamp}）：** 第二训练种子的 Control/L4 Target 击球时甜区距离分别为 {c['racket_target_distance_m_median_all_valid']:.3f}/{t['racket_target_distance_m_median_all_valid']:.3f} m；详细结果见 doc/16 的 L4 第二随机种子部分。该复核不替代 L3 和 L2 验收。"
    atomic_write(
        DOC11,
        replace_marker(DOC11.read_text(), "<!-- M1L4_STATUS_START -->", "<!-- M1L4_STATUS_END -->", handoff),
    )
    current = f"**当前状态（{stamp}）：** L4 主对照及 seed43 复核已完成；两种子的完整数据见 [doc/16](16-M1b连续行动实验.md)。"
    atomic_write(
        DOC17,
        replace_marker(DOC17.read_text(), "<!-- M1L4_CURRENT_START -->", "<!-- M1L4_CURRENT_END -->", current),
    )
    status = {
        "complete": True,
        "time": stamp,
        "run_dirs": run_dirs,
        "result": results,
        "documents_updated": [str(DOC16), str(DOC11), str(DOC17)],
    }
    atomic_write(WORK / "m1l4_replicate_report.md", report)
    atomic_write(WORK / "m1l4_replicate_status.json", json.dumps(status, ensure_ascii=False, indent=2) + "\n")
    print("seed43 L4 复核汇总完成，文档已更新。", flush=True)


if __name__ == "__main__":
    main()
