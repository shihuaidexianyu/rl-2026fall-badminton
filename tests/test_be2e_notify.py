"""Pure-Python tests for Server酱 stage-entry briefings."""

from __future__ import annotations

import json

from badmintonlab_game.be2e.acceptance import evaluate_acceptance
from badmintonlab_game.be2e.notify import (
    SENDKEY_ENV,
    notify_stage_entry,
    serverchan_endpoint,
    stage_entry_brief,
)
from badmintonlab_game.be2e.pipeline import Stage


def _context(tmp_path):
    report = {
        "travel_speed": 0.61,
        "arrival_rate": 0.78,
        "deadline_stable_rate": 0.80,
        "fall_rate": 0.002,
        "racket_touch_rate": 0.0,
    }
    report["stage1_gate"] = evaluate_acceptance("stage1_gate", report)
    report_path = tmp_path / "gate.json"
    report_path.write_text(json.dumps(report))
    stage = Stage(
        "s2a_fast",
        "train",
        inputs={"checkpoint": "s1_polish", "report": "s1_gate"},
        task="T1-Be2e-Hit2AFast-v0",
        num_envs=32768,
        iterations=2700,
    )
    previous = Stage("s1_gate", "eval", inputs={"checkpoint": "s1_polish"}, gate_key="stage1_gate")
    return {
        "pipeline": "full_v1",
        "stage": stage,
        "index": 4,
        "total": 14,
        "upstream": {
            "checkpoint": {"checkpoint": "/runs/s1_polish/model_199.pt"},
            "report": {"report": str(report_path)},
        },
        "previous": previous,
        "previous_state": {"status": "completed", "artifacts": {"report": str(report_path)}},
        "log_path": "/logs/s2a_fast_attempt_001.log",
        "pipeline_dir": "/logs/pipelines/full_v1",
        "swanlab_url": "https://example.invalid/run",
    }


def test_endpoint_selects_turbo_and_sc3():
    assert serverchan_endpoint("SCT123abc") == "https://sctapi.ftqq.com/SCT123abc.send"
    assert serverchan_endpoint("sctp42tsecret") == "https://42.push.ft07.com/send/sctp42tsecret.send"


def test_stage_entry_brief_contains_stage_budget_upstream_and_gate(tmp_path):
    title, body = stage_entry_brief(_context(tmp_path))
    assert len(title) <= 32
    assert "s2a_fast" in title and "full_v1" in title
    assert "4/14" in body
    assert "T1-Be2e-Hit2AFast-v0" in body
    assert "32,768 环境" in body and "2,700 轮" in body
    assert "model_199.pt" in body and "gate.json" in body
    assert "stage1_gate" in body and "通过" in body
    assert "https://example.invalid/run" in body


def test_notify_stage_entry_posts_and_never_raises(tmp_path):
    calls = []

    def transport(url, fields):
        calls.append((url, fields))
        return 200, '{"code":0,"message":"ok"}'

    assert notify_stage_entry(_context(tmp_path), key="SCTunit", transport=transport) is True
    url, fields = calls[0]
    assert url == "https://sctapi.ftqq.com/SCTunit.send"
    assert fields["title"].startswith("[be2e] full_v1")
    assert "s2a_fast" in fields["desp"]

    def broken(url, fields):
        raise TimeoutError("slow")

    assert notify_stage_entry(_context(tmp_path), key="SCTunit", transport=broken) is False

    def rejected(url, fields):
        return 200, '{"code":400,"message":"bad"}'

    assert notify_stage_entry(_context(tmp_path), key="SCTunit", transport=rejected) is False


def test_notify_skips_without_sendkey(monkeypatch, tmp_path):
    monkeypatch.delenv(SENDKEY_ENV, raising=False)
    calls = []

    def transport(url, fields):
        calls.append(url)
        return 200, '{"code":0}'

    assert notify_stage_entry(_context(tmp_path), transport=transport) is False
    assert calls == []
