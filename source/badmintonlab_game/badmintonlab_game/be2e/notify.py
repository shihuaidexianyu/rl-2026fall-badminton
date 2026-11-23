"""Server酱 stage-entry briefings for the be2e pipeline (standard library only).

The SendKey is read from ``SERVERCHAN_SENDKEY`` at send time and is never written to state,
logs, or command lines. Notification failures are reported as warnings and never break training.
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .acceptance import ACCEPTANCE

SENDKEY_ENV = "SERVERCHAN_SENDKEY"
TURBO_ENDPOINT = "https://sctapi.ftqq.com/{key}.send"
SC3_ENDPOINT = "https://{num}.push.ft07.com/send/{key}.send"


def serverchan_endpoint(key: str) -> str:
    """Return the Server酱 endpoint for a Turbo (``SCT…``) or SC3 (``sctp…``) SendKey."""
    if key.startswith("sctp"):
        number = key[4:].split("t", 1)[0]
        if not number.isdigit():
            raise ValueError("SC3 SendKey is missing its numeric tenant prefix")
        return SC3_ENDPOINT.format(num=number, key=key)
    return TURBO_ENDPOINT.format(key=key)


def post_form(url: str, fields: dict[str, str], *, timeout: float = 5.0) -> tuple[int, str]:
    """POST an ``application/x-www-form-urlencoded`` body and return ``(status, body)``."""
    request = urllib.request.Request(url, data=urllib.parse.urlencode(fields).encode(), method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return int(response.status), response.read().decode("utf-8", errors="replace")


Transport = Callable[[str, dict[str, str]], tuple[int, str]]


def _response_ok(status: int, body: str) -> bool:
    if not 200 <= status < 300:
        return False
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return False
    return payload.get("code") == 0


def _format_upstream(input_name: str, artifacts: dict[str, Any]) -> str:
    path = artifacts.get(input_name) or artifacts.get("checkpoint") or artifacts.get("report") or artifacts.get("pool")
    if not path:
        return f"`{input_name}`=?"
    return f"`{input_name}`=`{Path(path).name}`"


def _gate_lines(report: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for gate, criteria in ACCEPTANCE.items():
        verdict = report.get(gate)
        if not isinstance(verdict, dict):
            continue
        passed = verdict.get("passed") is True
        count = sum(bool(verdict.get(key)) for key in criteria)
        lines.append(f"**验收** `{gate}` {'✅ 通过' if passed else '❌ 未通过'}（{count}/{len(criteria)}）")
        if not passed:
            failed = [key for key in criteria if not verdict.get(key)]
            if failed:
                lines.append("未过项：" + "、".join(failed))
    return lines


def stage_entry_brief(context: dict[str, Any], *, now: datetime | None = None) -> tuple[str, str]:
    """Build a compact Chinese briefing for entering ``context["stage"]``."""
    stage = context["stage"]
    pipeline = str(context["pipeline"])
    index = int(context["index"])
    total = int(context["total"])

    title = f"[be2e] {pipeline} 进入 {stage.id}"
    if len(title) > 32:
        title = title[:31] + "…"

    lines = [f"**阶段** {index}/{total} `{stage.id}`（{stage.kind}）"]
    if stage.task:
        lines.append(f"**任务** `{stage.task}`")

    scale: list[str] = []
    if stage.num_envs:
        scale.append(f"{stage.num_envs:,} 环境")
    if stage.iterations:
        scale.append(f"{stage.iterations:,} 轮")
    if stage.eval_every:
        scale.append(f"每 {stage.eval_every} 轮评测")
    if stage.jitter_start_iter is not None:
        scale.append(f"jitter≥{stage.jitter_start_iter}")
    if stage.fine50hz_start_iter is not None:
        scale.append(f"50Hz≥{stage.fine50hz_start_iter}")
    if scale:
        lines.append("**规模** " + " · ".join(scale))

    if stage.inputs:
        upstream = context.get("upstream") or {}
        items = [_format_upstream(input_name, upstream.get(input_name) or {}) for input_name in stage.inputs]
        lines.append("**输入** " + "，".join(items))
    else:
        lines.append("**输入** 从零开始")

    previous = context.get("previous")
    if previous is not None:
        previous_state = context.get("previous_state") or {}
        status = previous_state.get("status", "pending")
        lines.append(f"**上一阶段** `{previous.id}` {status}")
        report_path = (previous_state.get("artifacts") or {}).get("report")
        if report_path and Path(report_path).is_file():
            try:
                report = json.loads(Path(report_path).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                report = {}
            lines.extend(_gate_lines(report))

    lines.append(f"**日志** `{context.get('log_path', '-')}`")
    lines.append(f"**管线** `{context.get('pipeline_dir', '-')}`")
    if context.get("swanlab_url"):
        lines.append(f"**SwanLab** {context['swanlab_url']}")
    lines.append(f"**时间** {(now or datetime.now()):%Y-%m-%d %H:%M}")

    return title, "\n\n".join(lines)


def notify_stage_entry(
    context: dict[str, Any],
    *,
    key: str | None = None,
    transport: Transport | None = None,
) -> bool:
    """Send one stage-entry briefing. Returns ``True`` only when Server酱 accepts it."""
    sendkey = key or os.environ.get(SENDKEY_ENV, "")
    if not sendkey:
        return False

    title, markdown = stage_entry_brief(context)
    sender = transport or post_form
    try:
        status, body = sender(serverchan_endpoint(sendkey), {"title": title, "desp": markdown, "short": title})
    except Exception as exc:  # noqa: BLE001 - notifications must never break training
        print(f"[notify] Server酱 发送失败：{type(exc).__name__}", flush=True)
        return False

    if not _response_ok(status, body):
        print(f"[notify] Server酱 拒绝消息：HTTP {status}", flush=True)
        return False
    return True
