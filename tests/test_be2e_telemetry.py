"""Pure-torch tests for frozen acceptance metrics and per-iteration live telemetry."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from badmintonlab_game.be2e.acceptance import acceptance_metrics, acceptance_rows, evaluate_acceptance
from badmintonlab_game.be2e.skill_ladder import PerEnvSkillLadder
from badmintonlab_game.be2e.telemetry import aggregate_rollout_logs, collect_live_metrics


def test_rollout_logs_keep_late_reward_and_behavior_keys():
    metrics = aggregate_rollout_logs(
        [
            {"Hit/contact_rate": torch.tensor(0.25)},
            {"Hit/contact_rate": 0.75, "Hit/serve_legal_rate": 1.0, "Episode_Reward/contact": torch.tensor([1.0, 2.0])},
            {"Episode_Reward/contact": 3.0},
        ],
        "cpu",
    )
    assert {key: value.item() for key, value in metrics.items()} == {
        "Hit/contact_rate": 0.5,
        "Hit/serve_legal_rate": 1.0,
        "Episode_Reward/contact": 2.0,
    }


def test_stage3_reward_rates_use_total_elapsed_time():
    metrics = aggregate_rollout_logs(
        [
            {"Reward_Transition/duration_s": 0.05, "Reward_Transition/rally_outcome": 1.0},
            {"Reward_Transition/duration_s": 0.15, "Reward_Transition/rally_outcome": 0.0},
        ],
        "cpu",
    )
    assert metrics["Reward_Transition/rally_outcome"] == 0.5
    assert metrics["Reward_Per_Second/rally_outcome"] == 5.0


def _stage1_report() -> dict:
    return {
        "travel_speed": 0.60,
        "arrival_rate": 0.75,
        "deadline_stable_rate": 0.72,
        "fall_rate": 0.02,
        "racket_touch_rate": 0.001,
    }


def test_acceptance_target_actual_margin_and_override():
    report = _stage1_report()
    gates = evaluate_acceptance("stage1_gate", report)
    report["stage1_gate"] = gates
    assert not gates["fall_1p5"] and not gates["passed"]
    rows = {row["gate"]: row for row in acceptance_rows("stage1_gate", report)}
    assert rows["travel_speed_058"]["actual"] == 0.60
    assert rows["travel_speed_058"]["target"] == 0.58
    assert rows["travel_speed_058"]["margin"] > 0
    assert rows["fall_1p5"]["margin"] < 0

    metrics = acceptance_metrics("s1_gate", report)
    assert metrics["Eval/s1_gate/actual/travel_speed_058"] == 0.60
    assert metrics["Eval/s1_gate/target/fall_1p5"] == 0.015
    assert metrics["Eval/s1_gate/passed/fall_1p5"] == 0.0
    assert metrics["Eval/s1_gate/criteria_passed"] == 4.0
    assert metrics["Eval/s1_gate/criteria_total"] == 5.0
    assert metrics["Eval/s1_gate/gate_passed"] == 0.0

    recoil = evaluate_acceptance("stage1_gate", report, target_overrides={"fall_1p5": 0.03})
    assert recoil["passed"]
    recoil_rows = acceptance_rows("stage1_gate", report, target_overrides={"fall_1p5": 0.03})
    assert next(row for row in recoil_rows if row["gate"] == "fall_1p5")["passed"]


def _algorithm(action_std: list[float], joint_names: list[str] | None = None):
    std = torch.tensor(action_std).repeat(4, 1)
    policy = SimpleNamespace(
        action_std=std,
        min_log_std=torch.full((len(action_std),), 0.01).log(),
        max_log_std=torch.full((len(action_std),), 1.0).log(),
    )
    if joint_names is not None:
        policy.joint_names = joint_names
    return SimpleNamespace(
        policy=policy,
        last_update_metrics={
            "actor_frozen": 1.0,
            "critic_frozen": 0.0,
            "actor_lr": 0.0,
            "critic_lr": 3e-4,
            "critic_ev": 0.81,
            "critic_ev_target": 0.85,
            "actor_grad_norm_mean": 0.0,
            "critic_grad_norm_mean": 0.42,
        },
        desired_kl=0.01,
        max_kl=0.03,
        critic_unfreeze_ev=0.85,
        actor_warmup_iterations=20,
        critic_warmup_max_iterations=100,
    )


def _locs(num_steps: int = 16) -> dict:
    return {
        "it": 9,
        "start_iter": 5,
        "tot_iter": 20,
        "collection_time": 2.0,
        "learn_time": 1.0,
        # RSL-RL keeps this on the runner, not as a separate local variable.
        "self": SimpleNamespace(num_steps_per_env=num_steps),
    }


def test_live_progress_learning_and_per_env_ladder_counts():
    n = 8
    ladder = PerEnvSkillLadder(n, "cpu")
    ladder.level.copy_(torch.tensor([0, 0, 1, 1, 2, 3, 4, 4]))
    ladder.ep_level.copy_(torch.tensor([0, 0, 0, 1, 1, 2, 3, 4]))
    ladder.is_replay.copy_(torch.tensor([0, 0, 1, 0, 1, 1, 1, 0], dtype=torch.bool))
    ladder.fail_streak.copy_(torch.tensor([0, 1, 2, 0, 3, 0, 1, 0]))
    ladder.l0_side_pass[:, 0] = True
    ladder.l1_arc_pass[:, 1] = True
    base = SimpleNamespace(
        skill_ladder=ladder,
        joint_names=["hip", "knee", "shoulder"],
        subtask=torch.tensor([0, 0, 0, 1, 1, 1, 2, 2]),
        hit_task=torch.tensor([0, 1, 2, 3, 0, 1, 2, 3]),
        fallen=torch.tensor([0, 0, 0, 0, 0, 0, 1, 0], dtype=torch.bool),
        episode_length_buf=torch.arange(n),
        cfg=SimpleNamespace(curriculum=None, hit_curriculum=None),
    )
    env = SimpleNamespace(num_envs=n, unwrapped=base)
    metrics = collect_live_metrics(
        env,
        _algorithm([0.1, 0.2, 0.3]),
        _locs(),
        total_time_s=15.0,
        total_samples=640,
    )
    assert metrics["Progress/iterations_completed"] == 10
    assert metrics["Progress/iterations_remaining"] == 10
    assert metrics["Progress/completion_fraction"] == 0.5
    assert metrics["Progress/estimated_eta_s"] == 30.0
    assert metrics["Progress/samples_per_iteration"] == 128
    assert metrics["Throughput/learner_samples_per_s"] == pytest.approx(128 / 3)
    assert metrics["Throughput/rollout_samples_per_s"] == 64
    assert metrics["LearningState/actor_active"] == 0.0
    assert metrics["LearningState/critic_active"] == 1.0
    assert metrics["LearningState/critic_ev"] == pytest.approx(0.81)
    assert metrics["Target/PPO/critic_unfreeze_ev"] == 0.85
    assert metrics["Policy/std_per_joint/shoulder"] == pytest.approx(0.3)

    assert metrics["EnvState/mastered_level_count/L0"] == 2
    assert metrics["EnvState/mastered_level_count/L1"] == 2
    assert metrics["EnvState/mastered_level_count/L4"] == 2
    assert metrics["EnvState/active_episode_level_count/L0"] == 3
    assert metrics["EnvState/replay_fraction"] == 0.5
    assert metrics["EnvState/frontier_fail_streak_max"] == 3
    assert metrics["EnvState/l0_side_passed/right_forehand"] == 1.0
    assert metrics["EnvState/l1_arc_passed/high_arc"] == 1.0
    assert metrics["Target/Skill/L2/speed_min_mps"] == 1.95


def test_live_pfsp_readiness_opponents_and_tactical_actions():
    n = 4
    pool = SimpleNamespace(
        in_selfplay=False,
        warmup_rallies=500,
        completed_rallies=500,
        ema_win_base=0.70,
        ema_win_hist=0.5,
        ema_win_self=0.5,
        ema_serve_fault=0.01,
        ema_self_fall=0.02,
        ema_rally_hits=2.0,
        ema_timeout=0.1,
        num_active_snapshots=1,
        last_archive_iter=0,
        promote_win_rate=0.65,
        min_warmup_rallies=1000,
        promote_max_serve_fault=0.02,
        promote_max_fall_rate=0.05,
        promote_min_rally_hits=1.5,
        max_snapshots=20,
        match_type=torch.tensor([0, 0, 0, 0]),
        learner_side=torch.tensor([0, 1, 0, 1]),
        baseline_style=torch.tensor([0, 1, 2, 3]),
        snapshots=[SimpleNamespace(ema_learner_win=0.6, games=12, iteration=20, retired=False)],
    )
    # ManagerBasedRLEnvCfg also has a curriculum manager config, but it is not the direct-env loco schedule.
    base = SimpleNamespace(cfg=SimpleNamespace(curriculum=SimpleNamespace(), hit_curriculum=None))
    low_level = torch.nn.Linear(2, 2)
    for parameter in low_level.parameters():
        parameter.requires_grad_(False)
    env = SimpleNamespace(
        num_envs=n,
        unwrapped=base,
        pool=pool,
        low_level_actor=low_level,
        macro_steps=10,
        macro_steps_min=5,
        macro_steps_max=10,
        _last_macro_steps=5,
        current_iteration=21,
        court_count=n,
        both_sides_selfplay=False,
        _prev_u_hl=torch.linspace(-2.5, 2.5, n * 2 * 6).reshape(n, 2, 6),
    )
    metrics = collect_live_metrics(
        env,
        _algorithm([0.2] * 6),
        _locs(num_steps=8),
        total_time_s=5.0,
        total_samples=160,
    )
    assert metrics["PFSP/warmup_rally_fraction"] == 0.5
    assert metrics["TrainingReadiness/PFSP/promotion/min_rallies"] == 0.0
    assert metrics["TrainingReadiness/PFSP/promotion/win_rate"] == 1.0
    assert metrics["TrainingReadiness/PFSP/promotion/all"] == 0.0
    assert metrics["PFSP/courts_count/baseline"] == 4
    assert metrics["PFSP/learner_side_count/player1"] == 2
    assert metrics["PFSP/baseline_style_count/smash"] == 1
    assert metrics["PFSP/snapshot_0/games"] == 12
    assert "Tactical/action_std/shot_arc" in metrics
    assert "Policy/std_per_joint/intercept_logit" in metrics
    assert metrics["LearningState/low_level_actor_frozen"] == 1.0
    assert metrics["LearningState/high_level_training_scope"] == 1.0
    assert metrics["Tactical/decision_hz_last"] == 10.0
    assert metrics["Tactical/macro_steps_min"] == 5.0
