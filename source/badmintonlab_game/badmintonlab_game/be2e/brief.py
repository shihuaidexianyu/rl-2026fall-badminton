"""One-page per-stage brief for a be2e pipeline.

Only the numbers that decide whether a stage is healthy survive here, so a fourteen-stage run can be
read at a glance. Everything is derived from the orchestrator state and the stage console logs, which
means it works offline and retroactively, including for runs whose dashboards were logged in the full
English format.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .acceptance import ACCEPTANCE
from .swanlab_metrics import STAGE_TITLES, key_metrics

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_METRIC = re.compile(r"^\s+([A-Za-z_][\w./-]*):\s+(-?[\d.]+(?:[eE][-+]?\d+)?)\s*$")
_ITERATION = re.compile(r"Learning iteration (\d+)/(\d+)")
_PARENTHETICAL = re.compile(r"\s*\([^)]*\)\s*$")

STATUS_LABELS = {
    "pending": "待跑",
    "running": "进行中",
    "awaiting_evaluation": "待验收",
    "completed": "完成",
    "needs_training": "需续训",
    "gate_failed": "验收失败",
    "failed": "运行失败",
}

GATE_LABELS = {
    "s1_gate": "移动",
    "s2b_gate": "接球",
    "s2c_gate": "击球",
    "s3_gate": "对打",
}


@dataclass
class StageBrief:
    id: str
    title: str
    status: str
    iteration: int | None = None
    budget: int | None = None
    numbers: dict[str, float] = field(default_factory=dict)
    verdict: str | None = None
    failed: tuple[str, ...] = ()

    @property
    def progress(self) -> str:
        if self.iteration is None:
            return "-"
        if self.budget:
            return f"{self.iteration}/{self.budget}"
        return str(self.iteration)


def parse_log(path: str | Path | None) -> tuple[dict[str, float], int | None, int | None]:
    """Return the newest metrics block plus the last reported iteration and budget."""
    metrics: dict[str, float] = {}
    iteration = budget = None
    target = Path(path) if path else None
    if target is None or not target.is_file():
        return metrics, iteration, budget
    block: dict[str, float] = {}
    for raw_line in target.read_text(errors="replace").splitlines():
        line = _ANSI.sub("", raw_line)
        if match := _ITERATION.search(line):
            iteration, budget = int(match[1]), int(match[2])
            continue
        if line.startswith("---"):
            if block:
                metrics = block
            block = {}
            continue
        if match := _METRIC.match(line):
            block[match[1]] = float(match[2])
    if block:
        metrics.update(block)
    return metrics, iteration, budget


def _verdict(stage_id: str, state: dict[str, Any]) -> tuple[str | None, tuple[str, ...]]:
    """Frozen gate verdict for an evaluation stage, read from its saved report."""
    report_path = (state.get("artifacts") or {}).get("report")
    if not report_path or not Path(report_path).is_file():
        return None, ()
    try:
        report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, ()
    for gate, criteria in ACCEPTANCE.items():
        verdict = report.get(gate)
        if not isinstance(verdict, dict):
            continue
        passed = sum(bool(verdict.get(key)) for key in criteria)
        failed = tuple(key for key in criteria if not verdict.get(key))
        return f"{passed}/{len(criteria)}", failed
    return None, ()


def collect(state: dict[str, Any], logs_dir: str | Path) -> list[StageBrief]:
    """Build one row per planned stage, newest attempt first."""
    logs_dir = Path(logs_dir)
    rows: list[StageBrief] = []
    for planned in state.get("plan", []):
        stage_id = planned["id"]
        entry = (state.get("stages") or {}).get(stage_id, {})
        attempts = entry.get("attempts") or []
        log_path = attempts[-1].get("log") if attempts else None
        metrics, iteration, budget = parse_log(log_path)
        numbers = key_metrics(metrics)
        numbers.pop("关键/已训练轮数", None)
        verdict, failed = _verdict(stage_id, entry)
        rows.append(
            StageBrief(
                id=stage_id,
                title=STAGE_TITLES.get(stage_id, stage_id),
                status=STATUS_LABELS.get(entry.get("status", "pending"), entry.get("status", "pending")),
                iteration=iteration,
                budget=budget if budget is not None else planned.get("iterations"),
                numbers={_PARENTHETICAL.sub("", key.removeprefix("关键/")): value for key, value in numbers.items()},
                verdict=verdict,
                failed=failed,
            )
        )
    return rows


def _number(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    if abs(value) >= 1:
        return f"{value:.2f}"
    return f"{value:.3f}"


def headline(row: StageBrief) -> str:
    """One line of the numbers that matter, verdict first."""
    parts: list[str] = []
    if row.verdict is not None:
        parts.append(("✅ 通过 " if not row.failed else "❌ 未过 ") + row.verdict)
    parts.extend(f"{label} {_number(value)}" for label, value in row.numbers.items())
    return " · ".join(parts) if parts else "-"


def render_markdown(name: str, status: str, rows: list[StageBrief], updated: str) -> str:
    done = sum(row.status == "完成" for row in rows)
    lines = [
        f"# be2e 简报 · {name}",
        "",
        f"**状态** {STATUS_LABELS.get(status, status)} · 完成 {done}/{len(rows)} · 更新 {updated}",
        "",
        "| 阶段 | 状态 | 进度 | 关键数字 |",
        "|---|---|---|---|",
    ]
    for row in rows:
        lines.append(f"| {row.title} | {row.status} | {row.progress} | {headline(row)} |")
    return "\n".join(lines) + "\n"


_HTML_STYLE = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--muted:#6b6b66;--line:#e4e4df;--ok:#0f7b4f;--bad:#b4372e;--chip:#f1f1ec}
@media (prefers-color-scheme:dark){:root{--bg:#16171a;--fg:#e8e8e4;--muted:#9b9b95;--line:#2c2e33;--ok:#4ec98d;--bad:#e8736a;--chip:#212327}}
*{box-sizing:border-box}
body{margin:0;padding:32px 20px 64px;background:var(--bg);color:var(--fg);
font:15px/1.5 -apple-system,"PingFang SC","Noto Sans CJK SC",sans-serif}
main{max-width:980px;margin:0 auto}
h1{font-size:22px;margin:0 0 6px}
.sub{color:var(--muted);font-size:13px;margin-bottom:22px}
table{width:100%;border-collapse:collapse}
th,td{text-align:left;padding:10px 12px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:600;color:var(--muted);font-size:12px;letter-spacing:.04em}
td.stage{white-space:nowrap;font-weight:550}
td.status{white-space:nowrap;color:var(--muted)}
td.progress{white-space:nowrap;font-variant-numeric:tabular-nums;color:var(--muted)}
td.nums{font-variant-numeric:tabular-nums}
.ok{color:var(--ok);font-weight:600}
.bad{color:var(--bad);font-weight:600}
.empty{color:var(--muted)}
"""


def render_html(name: str, status: str, rows: list[StageBrief], updated: str) -> str:
    done = sum(row.status == "完成" for row in rows)
    body: list[str] = []
    for row in rows:
        if row.verdict is None:
            nums = " · ".join(f"{label} <b>{_number(value)}</b>" for label, value in row.numbers.items()) or "-"
            nums = f'<span class="empty">{nums}</span>' if not row.numbers else nums
        else:
            mark = f'<span class="bad">❌ 未过 {html.escape(row.verdict)}</span>'
            if not row.failed:
                mark = f'<span class="ok">✅ 通过 {html.escape(row.verdict)}</span>'
            detail = "、".join(html.escape(item) for item in row.failed)
            nums = mark + (f'<span class="empty"> · {detail}</span>' if detail else "")
        body.append(
            "<tr>"
            f'<td class="stage">{html.escape(row.title)}</td>'
            f'<td class="status">{html.escape(row.status)}</td>'
            f'<td class="progress">{html.escape(row.progress)}</td>'
            f'<td class="nums">{nums}</td>'
            "</tr>"
        )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>be2e 简报 · {html.escape(name)}</title><style>{_HTML_STYLE}</style></head>
<body><main>
<h1>be2e 简报 · {html.escape(name)}</h1>
<div class="sub">{STATUS_LABELS.get(status, status)} · 完成 {done}/{len(rows)} · 更新 {html.escape(updated)}</div>
<table><thead><tr><th>阶段</th><th>状态</th><th>进度</th><th>关键数字</th></tr></thead>
<tbody>{"".join(body)}</tbody></table>
</main></body></html>
"""
