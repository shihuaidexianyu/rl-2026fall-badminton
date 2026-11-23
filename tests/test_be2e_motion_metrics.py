"""Fixed motion-diagnostic summaries and their explicit denominators."""

import math

import pytest
import torch
from badmintonlab_game.be2e.motion_metrics import summarize_shot_motion, summarize_sprint_brake


def test_sprint_brake_uses_only_commands_that_reached_the_deadline():
    result = summarize_sprint_brake(
        torch.tensor(
            [
                [1.8, 0.05],
                [2.1, 0.40],
                [1.2, math.nan],  # unfinished command: peak counts, deadline does not
            ]
        ),
        stop_speed=0.12,
    )
    assert result == {
        "commands": 3,
        "peak_speed_samples": 3,
        "mean_peak_speed_mps": pytest.approx(1.7),
        "deadline_observed": 2,
        "mean_deadline_speed_mps": pytest.approx(0.225),
        "stopped_at_deadline": 1,
        "stopped_at_deadline_rate": pytest.approx(0.5),
        "mean_peak_to_deadline_reduction_mps": pytest.approx(1.725),
    }


def test_sprint_brake_does_not_turn_missing_deadlines_into_stops():
    result = summarize_sprint_brake(torch.tensor([[1.5, math.nan]]), stop_speed=0.12)
    assert result["commands"] == 1
    assert result["mean_peak_speed_mps"] == pytest.approx(1.5)
    assert result["deadline_observed"] == 0
    assert result["mean_deadline_speed_mps"] is None
    assert result["stopped_at_deadline_rate"] is None
    assert result["mean_peak_to_deadline_reduction_mps"] is None


def test_sprint_brake_rejects_ambiguous_columns():
    with pytest.raises(ValueError, match="commands, 2"):
        summarize_sprint_brake(torch.zeros(3), stop_speed=0.12)


def _shot(**overrides):
    record = {
        "contact": 1.0,
        "contact_y_h": -0.20,
        "contact_yaw_abs": 0.30,
        "prefer_forehand": 1.0,
        "contact_face_nx": 0.50,
        "contact_racket_vx_h": 2.0,
        "contact_racket_vy_h": 0.5,
        "contact_racket_vz_h": 1.0,
        "contact_z": 1.70,
        "ball_high": 1.0,
        "airborne_hit": 1.0,
        "legal_in": 1.0,
        "fell": 0.0,
        "jump_root_z": 0.82,
        "jump_height": 0.15,
    }
    record.update(overrides)
    return record


def test_stroke_summary_requires_side_face_posture_and_forward_swing():
    result = summarize_shot_motion(
        [
            _shot(),  # complete preferred forehand and legal airborne hit
            _shot(
                contact_y_h=0.10,
                prefer_forehand=0.0,
                contact_face_nx=-0.40,
                airborne_hit=0.0,
            ),  # complete preferred backhand
            _shot(
                contact_y_h=0.10,
                contact_yaw_abs=2.0,
                contact_face_nx=-0.40,
                airborne_hit=0.0,
            ),  # right-side position alone is not a forehand
            _shot(contact_face_nx=math.nan, airborne_hit=0.0),  # missing face cannot be classified
            _shot(contact=0.0, contact_y_h=math.nan, contact_face_nx=math.nan),
        ]
    )
    assert result["trials"] == 5
    assert result["contact_trials"] == 4
    assert result["contact_side"]["samples"] == 4
    assert result["racket_face"]["samples"] == 3
    assert result["racket_face"]["coverage_rate"] == pytest.approx(0.75)
    assert result["racket_face"]["preferred_face_matches"] == 2
    assert result["control_step_swing"]["forward"] == 4
    assert result["combined_strokes"] == {
        "samples": 3,
        "coverage_rate": pytest.approx(0.75),
        "preferred_forehand": 1,
        "preferred_backhand": 1,
        "unclassified": 1,
    }
    assert result["airborne"]["airborne_contacts"] == 1
    assert result["airborne"]["airborne_rate"] == pytest.approx(0.25)
    assert result["airborne"]["legal_airborne_contacts"] == 1
    assert result["airborne"]["high_ball_contacts"] == 4
    assert result["airborne"]["high_ball_airborne_rate"] == pytest.approx(0.25)
    assert result["height"]["mean_contact_z_m"] == pytest.approx(1.70)


def test_motion_summary_distinguishes_missing_telemetry_from_zero_success():
    result = summarize_shot_motion(
        [
            _shot(
                contact_face_nx=math.nan,
                contact_racket_vx_h=math.nan,
                airborne_hit=0.0,
                ball_high=0.0,
                legal_in=0.0,
            )
        ]
    )
    assert result["racket_face"]["samples"] == 0
    assert result["racket_face"]["coverage_rate"] == pytest.approx(0.0)
    assert result["racket_face"]["preferred_face_match_rate"] is None
    assert result["combined_strokes"]["samples"] == 0
    assert result["combined_strokes"]["preferred_forehand"] == 0
    assert result["airborne"]["airborne_rate"] == pytest.approx(0.0)
    assert result["airborne"]["legal_rate_among_airborne"] is None
    assert result["airborne"]["high_ball_contacts"] == 0
    assert result["airborne"]["high_ball_airborne_rate"] is None


def test_backward_control_step_velocity_is_not_a_combined_stroke():
    result = summarize_shot_motion([_shot(contact_racket_vx_h=-0.1)])
    assert result["control_step_swing"]["forward_rate"] == pytest.approx(0.0)
    assert result["combined_strokes"]["samples"] == 1
    assert result["combined_strokes"]["preferred_forehand"] == 0
    assert result["combined_strokes"]["unclassified"] == 1


def test_stroke_summary_prefers_intent_over_legacy_actual_side():
    result = summarize_shot_motion([_shot(intended_forehand=0.0, prefer_forehand=1.0)])
    assert result["contact_side"]["preferred_side_matches"] == 0
    assert result["combined_strokes"]["unclassified"] == 1
