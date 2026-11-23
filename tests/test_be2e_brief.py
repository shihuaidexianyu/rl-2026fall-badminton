"""Tests for the one-page be2e brief. Pure Python, no simulator."""

from __future__ import annotations

import json

from badmintonlab_game.be2e import brief
from badmintonlab_game.be2e.swanlab_metrics import key_metrics, training_metrics

_LOG = """                     \x1b[1m Learning iteration 1600/3000 \x1b[0m
---------------------------------------------
      Loco/track_kernel: 0.5136
      Diag/move_speed_mps: 0.6474
      Diag/peak_speed_mps: 0.7982
      Episode_Termination/fall: 0.0050
      LocoCurriculum/L1_frontier_pass: 0.0000
            Progress/iterations_completed: 1600
---------------------------------------------
                   Total timesteps: 767950848
                    Iteration time: 5.45s
                               ETA: 02:03:17
"""


def test_parse_log_keeps_the_newest_block_and_ignores_totals(tmp_path):
    path = tmp_path / "train.log"
    path.write_text(_LOG, encoding="utf-8")
    metrics, iteration, budget = brief.parse_log(path)
    assert (iteration, budget) == (1600, 3000)
    assert metrics["Loco/track_kernel"] == 0.5136
    assert "Total timesteps" not in metrics
    assert "Iteration time" not in metrics
    assert brief.parse_log(tmp_path / "missing.log") == ({}, None, None)


def test_key_metrics_keeps_only_the_headline_numbers_in_display_units():
    metrics = key_metrics(
        {
            "Loco/track_kernel": 0.51,
            "Episode_Termination/fall": 0.005,
            "LocoCurriculum/L1_frontier_pass": 0.0,
            "Loco/some_noise": 9.0,
        }
    )
    assert metrics == {
        "关键/移动跟踪 (0-1)": 0.51,
        "关键/跌倒率 (%)": 0.5,
        "关键/L1 攻关通过率 (%)": 0.0,
    }
    assert key_metrics({"Episode_Reward/foo": 1.0}) == {}


def test_stage_families_do_not_collide_with_the_curriculum_namespace():
    assert key_metrics({"Hit2ABCurriculum/L0_frontier_receive_pass": 0.5}) == {}
    assert "关键/触球率 (%)" in key_metrics({"Hit/contact_rate": 0.8, "Hit/land_err_m": 0.2})


def test_training_metrics_leads_with_the_key_group():
    metrics = training_metrics({"Loco/track_kernel": 0.51, "Diag/move_speed_mps": 0.65})
    assert list(metrics)[:2] == ["关键/移动跟踪 (0-1)", "关键/移动速度 (米每秒)"]
    assert metrics["表现/移动速度 (米每秒)"] == 0.65


def test_collect_and_render_one_page(tmp_path):
    log_path = tmp_path / "s1_fast_attempt_001.log"
    log_path.write_text(_LOG, encoding="utf-8")
    report = {
        "travel_speed": 0.60,
        "arrival_rate": 0.75,
        "deadline_stable_rate": 0.62,
        "fall_rate": 0.02,
        "racket_touch_rate": 0.001,
    }
    report["stage1_gate"] = {
        "travel_speed_058": True,
        "arrival_70": True,
        "stable_70": False,
        "fall_1p5": True,
        "racket_0p5": True,
        "passed": False,
    }
    report_path = tmp_path / "s1_gate.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    state = {
        "name": "unit",
        "status": "running",
        "updated_at": "2026-11-23T13:24:24Z",
        "plan": [
            {"id": "s1_fast", "iterations": 3000},
            {"id": "s1_gate"},
            {"id": "s2a_fast", "iterations": 2700},
        ],
        "stages": {
            "s1_fast": {"status": "running", "attempts": [{"log": str(log_path)}]},
            "s1_gate": {"status": "gate_failed", "artifacts": {"report": str(report_path)}, "attempts": []},
        },
    }
    rows = brief.collect(state, tmp_path)
    assert [row.progress for row in rows] == ["1600/3000", "-", "-"]
    assert rows[1].verdict == "4/5" and rows[1].failed == ("stable_70",)

    markdown = brief.render_markdown("unit", "running", rows, "2026-11-23 13:24")
    assert "1 移动 · 快速代理" in markdown
    assert "移动跟踪 0.514" in markdown
    assert "❌ 未过 4/5" in markdown

    page = brief.render_html("unit", "running", rows, "2026-11-23 13:24")
    assert page.startswith("<!doctype html>")
    assert "be2e 简报 · unit" in page
    assert "stable_70" in page
