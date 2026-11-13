"""实时 leaderboard 的纯数据逻辑与 TensorBoard 事件读取测试。"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1] / "code"
SPEC = importlib.util.spec_from_file_location("dashboard", ROOT / "dashboard.py")
DASHBOARD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = DASHBOARD
SPEC.loader.exec_module(DASHBOARD)


def series(steps, values):
    return {
        "step": np.asarray(steps, dtype=np.int64),
        "value": np.asarray(values, dtype=float),
        "wall_time": np.arange(len(steps), dtype=float),
    }


def test_run_names_and_difficulty_labels_stay_visible():
    name = "2026-11-13_01-44-11_v4r2_E3d_keepadam_8k_20261113"
    assert DASHBOARD.short_run_name(name) == "v4r2_E3d_keepadam_8k_20261113"
    assert DASHBOARD.compact_run_name(name) == "E3d_keepadam"
    run = DASHBOARD.Run(
        name=name, label="E3d", path=Path(name), event=None, modified=0,
        env={"lesson": 5, "contact_warmup": True, "contact_warmup_level": 1.0,
             "incoming_velocity_min": [-1, 0, 0], "incoming_velocity_max": [0, 0, 0]},
        agent={},
    )
    assert DASHBOARD.config_label(run) == "S2a · 热身 1 · 变速来球"


def test_window_stats_uses_recent_window_and_previous_window_for_delta():
    data = {"metric": series(range(40), np.arange(40))}
    result = DASHBOARD.window_stats(data, "metric", window=20)
    assert result["value"] == 29.5
    assert result["delta"] == 20
    assert result["step"] == 39
    assert DASHBOARD.window_stats(data, "missing")["value"] is None


def test_last_step_ignores_wall_clock_auxiliary_series():
    data = {"Train/mean_reward": series([10, 11], [0, 1]), "Train/mean_reward/time": series([26000], [1])}
    assert DASHBOARD.last_step(data) == 11


def test_lesson_snapshot_aggregates_counts_and_ignores_zero_sample_iterations():
    slug = "S1b_medium"
    prefix = f"Pipeline/lesson/{slug}"
    steps = np.arange(30)
    data = {
        f"{prefix}/count/episodes": series(steps, [0] * 10 + [2] * 20),
        f"{prefix}/count/successes": series(steps, [0] * 10 + [1] * 10 + [2] * 10),
        f"{prefix}/count/commands": series(steps, [0] * 10 + [4] * 20),
        f"{prefix}/count/successful_commands": series(steps, [0] * 10 + [1] * 10 + [3] * 10),
        "Pipeline/fall": series(steps, [0.1] * 30),
        f"Pipeline/curriculum/{slug}/probability": series(steps, [0.5] * 30),
    }
    result = DASHBOARD.lesson_snapshot(data, slug, window=10)
    assert result["episodes"] == 20
    assert result["commands"] == 40
    assert result["episode_success"] == 1
    assert result["command_success"] == .75
    assert result["score"] == .75
    assert result["delta"] == .5
    assert result["step"] == 29
    assert np.isclose(result["fall"], .1)
    assert result["probability"] == .5


def test_s0_uses_strict_episode_success_as_primary_score():
    slug = "S0a_default"
    prefix = f"Pipeline/lesson/{slug}"
    data = {
        f"{prefix}/count/episodes": series([1], [4]),
        f"{prefix}/count/successes": series([1], [3]),
        f"{prefix}/count/commands": series([1], [0]),
        f"{prefix}/count/successful_commands": series([1], [0]),
    }
    result = DASHBOARD.lesson_snapshot(data, slug)
    assert result["score"] == .75
    assert result["command_success"] is None


def test_percentage_columns_converts_once_for_streamlit_printf_formats():
    frame = DASHBOARD.pd.DataFrame({"成功率": [.77, None], "其他": [2, 3]})
    result = DASHBOARD.percentage_columns(frame, ["成功率"])
    assert result["成功率"].iloc[0] == 77
    assert np.isnan(result["成功率"].iloc[1])
    assert result["其他"].tolist() == [2, 3]


def test_read_scalars_reads_real_tensorboard_event_file(tmp_path):
    writer = SummaryWriter(tmp_path)
    writer.add_scalar("Pipeline/fall", .5, 1)
    writer.add_scalar("Pipeline/fall", .25, 2)
    writer.close()
    event = next(tmp_path.glob("events.out.tfevents.*"))
    data = DASHBOARD.read_scalars(event)
    assert data["Pipeline/fall"]["step"].tolist() == [1, 2]
    assert data["Pipeline/fall"]["value"].tolist() == [.5, .25]


def test_evaluation_readers_keep_official_matches_and_course_replays_separate(tmp_path):
    official_path = tmp_path / "official.json"
    official_path.write_text(json.dumps({
        "meta": {"started": "20261113", "a": {"name": "A"}, "b": {"name": "zero"}},
        "summary": {"A": {"rallies": 10, "win_rate": .6, "serves": 5, "serve_hit": 2, "fell": 1}},
    }))
    replay_path = tmp_path / "replay.json"
    replay_path.write_text(json.dumps({
        "checkpoint": "/tmp/2026-11-13_00-00-00_v4r2_E3_test_8k_20261113/model_100.pt",
        "contact_warmup": True, "contact_warmup_level": 1., "control_steps": 1000,
        "completed_episodes": 20, "complete": True, "command_success_rate": .7,
        "contact_rate": .8, "fall_rate": .05, "hold_quality_mean": .9,
    }))
    official, replay = DASHBOARD.discover_evaluations((tmp_path,))
    assert official.iloc[0]["胜率"] == .6
    assert official.iloc[0]["开球触球率"] == .4
    assert replay.iloc[0]["命令成功率"] == .7
    assert replay.iloc[0]["模型"].endswith("@model_100")
