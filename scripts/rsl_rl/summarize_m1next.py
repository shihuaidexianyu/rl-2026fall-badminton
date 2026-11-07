"""核验 M1-b 三条后续线的最终考题并更新交接文档。"""

import argparse
import datetime as dt
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = Path("/personal_fast_storage/badminton/results/queues/m1_next_20261105")
RUNS = {
    "Control": "2026-11-05_21-52-58_fw_m1b_ctrl",
    "Time": "2026-11-05_21-55-53_fw_m1b_time",
    "Sequence": "2026-11-05_21-58-59_fw_m1b_seq",
}
BASE_READY = ROOT / "logs/skill/2026-11-05_12-40-59_fw_m1b/model_11000_ready.json"
CONTINUATION = WORK / "continuation_final.json"
BASE_CONTINUATION = WORK / "continuation_baseline.json"
QUEUE_STATUS = WORK / "final_m1next_jobs.done.json"
DOC16 = ROOT / "doc/16-M1b连续行动实验.md"
DOC11 = ROOT / "doc/11-工作交接.md"
CST = dt.timezone(dt.timedelta(hours=8), "CST")


def now_cst():
    return dt.datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S CST")


def atomic_write(path: Path, content: str):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content)
    temporary.replace(path)


def read_json(path: Path):
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def pct(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def seconds(value):
    return "—" if value is None else f"{value:.2f} s"


def centimeters(value):
    return "—" if value is None else f"{value:.2f} cm"


def number(value, low=0, high=math.inf):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


def validate_continuation(data, checkpoint):
    if not isinstance(data, dict):
        return ["结果不是对象"]
    errors = []
    for key, expected in {"checkpoint": str(checkpoint), "seed": 0, "repeats": 4, "compact": False}.items():
        if data.get(key) != expected:
            errors.append(f"{key} 与正式考题不符")
    overall = data.get("overall")
    if not isinstance(overall, dict):
        return errors + ["缺少 overall"]
    if overall.get("trials") != 2592:
        errors.append("试次不足 2592")
    for key in ("pair_success", "first_success", "second_success", "fall_rate",
                "uncompleted_trial_rate", "feeder_invalid_trial_rate"):
        if not number(overall.get(key), high=1):
            errors.append(f"{key} 缺失或无效")
    if not number(overall.get("energy_j_mean")):
        errors.append("机械能缺失或无效")
    for key in ("second_prepare_s_median_success_only", "second_prepare_s_p90_success_only",
                "racket_std_cm_median_ready_only"):
        value = overall.get(key)
        if key not in overall or (value is not None and not number(value)):
            errors.append(f"{key} 缺失或无效")
        elif value is None and number(overall.get("second_success")) and overall["second_success"] > 0:
            errors.append(f"成功样本的 {key} 缺失")
    conditions = data.get("conditions")
    if not isinstance(conditions, list) or len(conditions) != 648:
        errors.append("条件不足 648 组")
    else:
        keys = ("approach_deg", "turn_deg", "gap_s", "distance_m", "budget_s")
        signatures = [tuple(c.get(k) for k in keys) for c in conditions if isinstance(c, dict)]
        if (len(signatures) != 648 or any(not all(k in c for k in keys) for c in conditions if isinstance(c, dict))
                or len({repr(s) for s in signatures}) != 648
                or any(c.get("trials") != 4 for c in conditions if isinstance(c, dict))):
            errors.append("条件重复、缺少字段或每组不是 4 试次")
    turns = data.get("by_turn")
    if (not isinstance(turns, dict) or len(turns) != 9
            or not all(isinstance(v, dict) and v.get("trials") == 288 for v in turns.values())):
        errors.append("九方向分组不完整")
    return errors


def validate_ready(data, iteration, checkpoint):
    if not isinstance(data, dict):
        return ["结果不是对象"]
    errors = []
    expected = {"iteration": iteration, "checkpoint": str(checkpoint), "obs_dim": 189,
                "exam": "ready", "seed": 0, "steps": 1000, "per_cell": 4}
    for key, value in expected.items():
        if data.get(key) != value:
            errors.append(f"{key} 与正式考题不符")
    cells = data.get("cells")
    if not isinstance(cells, list) or len(cells) != 49:
        return errors + ["准备窗口考题不足 49 格"]
    expected_keys = {(d, b) for d in (0.5, 1, 1.5, 2, 2.5, 3, 3.5) for b in (0.6, 0.8, 1, 1.2, 1.5, 2, 2.5)}
    actual = set()
    for cell in cells:
        if not isinstance(cell, dict) or not all(number(cell.get(k)) for k in ("distance", "budget")):
            errors.append("格子字段缺失")
            continue
        actual.add((cell["distance"], cell["budget"]))
        if (not number(cell.get("balls"), low=1) or not number(cell.get("success"), high=1)
                or not number(cell.get("fall_per_ball"))):
            errors.append("格子的样本量、成功率或摔倒率无效")
    if actual != expected_keys:
        errors.append("距离与预算网格缺失或重复")
    return list(dict.fromkeys(errors))


def weighted_cell_summary(data):
    cells = data.get("cells", [])
    total = sum(int(c.get("balls", 0)) for c in cells)
    if total == 0:
        return {"balls": 0, "success": None, "fall": None}
    return {
        "balls": total,
        "success": sum(float(c.get("success", 0)) * int(c.get("balls", 0)) for c in cells) / total,
        "fall": sum(float(c.get("fall_per_ball", 0)) * int(c.get("balls", 0)) for c in cells) / total,
    }


def replace_marked(text: str, start: str, end: str, body: str) -> str:
    block = f"{start}\n{body.rstrip()}\n{end}"
    if start in text and end in text:
        left = text.index(start)
        right = text.index(end, left) + len(end)
        return text[:left] + block + text[right:]
    return text.rstrip() + "\n\n" + block + "\n"


def summarize(eval_exit_code=0):
    now = now_cst()
    continuation_doc = read_json(CONTINUATION) or {}
    queue_status = read_json(QUEUE_STATUS) or {"failed": ["评测队列没有完成记录"]}
    failed_jobs = queue_status.get("failed")
    failures = list(failed_jobs) if isinstance(failed_jobs, list) else ["评测队列完成记录无效"]
    if eval_exit_code:
        failures.append(f"评测队列退出码 {eval_exit_code}")

    continuation_name = {
        "Control": "fw_m1b_ctrl@11499",
        "Time": "fw_m1b_time@11499",
        "Sequence": "fw_m1b_seq@11499",
    }
    continuity_results = {}
    ready_results = {}
    for label, run in RUNS.items():
        spec = continuation_name[label]
        checkpoint = ROOT / "logs/rsl_rl/badmintonlab_footwork" / run / "model_11499.pt"
        errors = validate_continuation(continuation_doc.get(spec), checkpoint)
        if errors:
            failures.append(f"{spec} 连续考题：{'、'.join(errors)}")
        else:
            continuity_results[label] = continuation_doc[spec]["overall"]
        p = ROOT / "logs/skill" / run / "model_11499_ready.json"
        item = read_json(p)
        errors = validate_ready(item, 11499, checkpoint)
        if errors:
            failures.append(f"{spec} 准备考题：{'、'.join(errors)}")
        else:
            ready_results[label] = item

    base = read_json(BASE_READY)
    base_checkpoint = ROOT / "logs/rsl_rl/badmintonlab_footwork" / BASE_READY.parent.name / "model_11000.pt"
    errors = validate_ready(base, 11000, base_checkpoint)
    if errors:
        failures.append(f"共同起点准备考题：{'、'.join(errors)}")
        base = None
    base_continuation = (read_json(BASE_CONTINUATION) or {}).get("fw_m1b@11000")
    errors = validate_continuation(base_continuation, base_checkpoint)
    if errors:
        failures.append(f"共同起点连续考题：{'、'.join(errors)}")
        base_continuation = None
    base_overall = (base_continuation or {}).get("overall", {})
    acceptance = {}
    if base:
        baseline_cells = {(c["distance"], c["budget"]): c for c in base["cells"]}
        for label, data in ready_results.items():
            regressions = sum(
                baseline_cells[c["distance"], c["budget"]]["success"] >= 0.8
                and baseline_cells[c["distance"], c["budget"]]["success"] - c["success"] > 0.03 + 1e-9
                for c in data["cells"]
            )
            max_fall = max(c["fall_per_ball"] for c in data["cells"])
            ready_fall = weighted_cell_summary(data)["fall"]
            continuous_fall = continuity_results.get(label, {}).get("fall_rate")
            acceptance[label] = {
                "regressed_cells": regressions, "max_ready_cell_fall_rate": max_fall,
                "ready_fall_rate": ready_fall,
                "continuation_fall_rate": continuous_fall,
                "passes_guardrails": regressions == 0 and ready_fall <= 0.005,
            }

    lines = [
        f"## 9. 三条正式对照的最终评测（{now}）",
        "",
        f"评测队列状态：{'全部完成' if not failures else '未全部通过；需恢复或补测'}。"
        + (f"失败项：{'；'.join(dict.fromkeys(failures))}。" if failures else ""),
        "",
        "### 连续考题",
        "",
        f"共同起点 `fw_m1b@11000`：两段均成功 {pct(base_overall.get('pair_success'))}，"
        f"摔倒 {pct(base_overall.get('fall_rate'))}，成功 B 耗时中位数 "
        f"{seconds(base_overall.get('second_prepare_s_median_success_only'))}、90 分位 "
        f"{seconds(base_overall.get('second_prepare_s_p90_success_only'))}，球拍波动 "
        f"{centimeters(base_overall.get('racket_std_cm_median_ready_only'))}。基线读取自 `continuation_baseline.json`。",
        "",
        "| 线 | 试次 | A 成功 | B 成功 | 两段均成功 | 摔倒 | 未完成 | 无效发球 | B 耗时中位数 / P90 | 球拍波动中位数 | 机械能均值 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in RUNS:
        r = continuity_results.get(label, {})
        lines.append(
            f"| {label} | {r.get('trials', '—')} | {pct(r.get('first_success'))} | {pct(r.get('second_success'))} | {pct(r.get('pair_success'))} | "
            f"{pct(r.get('fall_rate'))} | {pct(r.get('uncompleted_trial_rate'))} | {pct(r.get('feeder_invalid_trial_rate'))} | "
            f"{seconds(r.get('second_prepare_s_median_success_only'))} / {seconds(r.get('second_prepare_s_p90_success_only'))} | "
            f"{centimeters(r.get('racket_std_cm_median_ready_only'))} | "
            f"{r.get('energy_j_mean', '—')} J |"
        )
    lines.extend(["", "完成状态表示产物与考题口径通过校验；性能门槛另行列出，不代表新增奖励已经有效。", ""])
    for label, item in acceptance.items():
        lines.append(
            f"- {label}：回退 {item['regressed_cells']} 格；原考题加权每球摔倒率 "
            f"{pct(item['ready_fall_rate'])}；连续考题摔倒率 {pct(item['continuation_fall_rate'])}；"
            f"原考题不退步与摔倒门槛{'通过' if item['passes_guardrails'] else '未通过'}。"
        )
    lines.extend(["", "### 原准备窗口考题", ""])
    if ready_results:
        lines.append("加粗基线成功率 ≥80% 且新线下降超过 3 个百分点的格子；这类格子违反预设的不退步条件。每格显示成功率（摔倒率）。")
        for label, result in ready_results.items():
            cells = result.get("cells", [])
            by_key = {(float(c["distance"]), float(c["budget"])): c for c in cells}
            base_cells = {
                (float(c["distance"]), float(c["budget"])): c for c in (base or {}).get("cells", [])
            }
            distances = sorted({d for d, _ in by_key})
            budgets = sorted({b for _, b in by_key})
            lines.extend(["", f"**{label}**：加权成功率 {pct(weighted_cell_summary(result)['success'])}，加权每球摔倒率 {pct(weighted_cell_summary(result)['fall'])}。", ""])
            lines.append("| 距离 | " + " | ".join(f"{b:g} s" for b in budgets) + " |")
            lines.append("|---:|" + "---:|" * len(budgets))
            for distance in distances:
                row = []
                for budget in budgets:
                    c = by_key.get((distance, budget))
                    if c is None:
                        row.append("—")
                        continue
                    success = float(c["success"])
                    fall = float(c.get("fall_per_ball", 0.0))
                    old = base_cells.get((distance, budget))
                    regressed = old is not None and float(old["success"]) >= 0.8 and float(old["success"]) - success > 0.03 + 1e-9
                    value = f"{pct(success)} ({pct(fall)})"
                    row.append(f"**{value}**" if regressed else value)
                lines.append(f"| {distance:g} m | " + " | ".join(row) + " |")
            aggregate = weighted_cell_summary(result)
            if base is not None:
                base_aggregate = weighted_cell_summary(base)
                lines.append(
                    f"\n相对共同起点 11000：加权成功率差 {pct(aggregate['success'] - base_aggregate['success']) if aggregate['success'] is not None and base_aggregate['success'] is not None else '—'}；"
                    f"按预设条件回退的格子数见加粗项。"
                )
    else:
        lines.append("最终准备考题结果缺失。")

    lines.extend(["", "### 分组连续结果", "", "成功率与上表总体指标共同解读；分组样本量较小，不单独据此选线。", ""])
    for label in continuity_results:
        turn_data = continuation_doc.get(continuation_name[label], {}).get("by_turn", {})
        lines.extend([f"**{label}：**", "", "| B 方向 | 试次 | 两段均成功 | B 成功 | 摔倒 | B 准备耗时中位数 |", "|---|---:|---:|---:|---:|---:|"])
        for turn, item in turn_data.items():
            lines.append(
                f"| {turn} | {item.get('trials', '—')} | {pct(item.get('pair_success'))} | {pct(item.get('second_success'))} | "
                f"{pct(item.get('fall_rate'))} | {seconds(item.get('second_prepare_s_median_success_only'))} |"
            )
        lines.append("")

    if not failures:
        lines.append("评测来自共同策略观测、相同考题种子与 11499 轮存档。连续考题保留全部失败、摔倒和未完成试次；准备耗时只统计成功样本。该评测不等同于击球能力验收，也不代表 G1 整体完成。")

    report = "\n".join(lines).rstrip() + "\n"
    report_path = WORK / "final_m1next_report.md"
    atomic_write(report_path, report)

    status = {
        "time": now,
        "complete": not failures,
        "eval_queue_exit_code": eval_exit_code,
        "failed": list(dict.fromkeys(failures)),
        "continuation_specs": sorted(continuity_results),
        "ready_specs": sorted(ready_results),
        "report": str(report_path),
        "guardrails": acceptance,
    }

    doc16 = DOC16.read_text()
    doc16 = replace_marked(doc16, "<!-- M1NEXT_FINAL_START -->", "<!-- M1NEXT_FINAL_END -->", report)
    atomic_write(DOC16, doc16)

    headline = (
        f"**最新结论（{now}）：** M1-b 三条正式对照训练与指定的最终考题评测{'已完成' if not failures else '未全部完成'}。"
        f"详细结果和分组数据见 [16 M1-b 连续行动实验](16-M1b连续行动实验.md)；自动核验状态见 `{WORK / 'm1next_completion_status.json'}`。"
        "评测完成不代表性能门槛通过或 G1 完成。"
    )
    doc11 = DOC11.read_text()
    start, end = "<!-- M1NEXT_STATUS_START -->", "<!-- M1NEXT_STATUS_END -->"
    if start not in doc11:
        title_end = doc11.index("\n") + 1
        doc11 = doc11[:title_end] + f"\n{start}\n{end}\n" + doc11[title_end:]
    doc11 = replace_marked(doc11, start, end, headline + "\n\n以下为此前现场快照，当前状态以上述自动核验为准。")
    atomic_write(DOC11, doc11)
    status["documents_updated"] = True
    atomic_write(WORK / "m1next_completion_status.json", json.dumps(status, ensure_ascii=False, indent=2) + "\n")

    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0 if not failures else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-exit-code", type=int, default=0)
    args = parser.parse_args()
    return summarize(args.eval_exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
