"""Pure-torch diagnostics for fixed locomotion and striking evaluations.

These summaries are deliberately separate from acceptance gates: they expose their denominators and
return ``None`` for an unobserved quantity instead of silently converting missing measurements to zero.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch


def _mean(values: torch.Tensor) -> float | None:
    return float(values.mean()) if values.numel() else None


def summarize_sprint_brake(samples: torch.Tensor, *, stop_speed: float) -> dict[str, int | float | None]:
    """Summarize per-command ``[peak_speed, deadline_speed]`` samples.

    Every command contributes one peak-speed sample. Deadline metrics use only commands that actually
    reached their deadline, matching the existing S1b deadline-stability denominator. ``stopped`` is a
    translational-speed diagnostic, not a replacement for S1b's full position/velocity/hold stability test.
    """
    if samples.ndim != 2 or samples.shape[1] != 2:
        raise ValueError(f"Expected [commands, 2] peak/deadline speed samples, got {tuple(samples.shape)}")
    peak = samples[:, 0]
    finite_peak = peak[torch.isfinite(peak)]
    deadline_mask = torch.isfinite(samples[:, 1])
    deadline = samples[deadline_mask, 1]
    stopped = deadline <= float(stop_speed) + 1e-6
    return {
        "commands": int(samples.shape[0]),
        "peak_speed_samples": int(finite_peak.numel()),
        "mean_peak_speed_mps": _mean(finite_peak),
        "deadline_observed": int(deadline.numel()),
        "mean_deadline_speed_mps": _mean(deadline),
        "stopped_at_deadline": int(stopped.sum()),
        "stopped_at_deadline_rate": float(stopped.float().mean()) if deadline.numel() else None,
        "mean_peak_to_deadline_reduction_mps": _mean(samples[deadline_mask, 0] - deadline),
    }


def _finite(record: Mapping[str, float], key: str) -> bool:
    try:
        return math.isfinite(float(record[key]))
    except (KeyError, TypeError, ValueError):
        return False


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _mean_records(records: Sequence[Mapping[str, float]], key: str) -> float | None:
    values = [float(record[key]) for record in records if _finite(record, key)]
    return sum(values) / len(values) if values else None


def summarize_shot_motion(
    records: Sequence[Mapping[str, float]],
    *,
    forehand_y: float = -0.10,
    backhand_y: float = 0.02,
    max_yaw_rad: float = 1.45,
    min_face_align: float = 0.25,
) -> dict:
    """Report contact-side, racket-face, posture, swing, and airborne evidence separately.

    A ``combined`` forehand/backhand requires the latched preferred side, matching contact side and
    signed racket face, face-net torso yaw, and forward racket velocity at contact. This conservative
    diagnostic is not an acceptance gate and does not infer labels for records with missing telemetry.
    """
    contacts = [record for record in records if record.get("contact", 0.0) > 0.5]
    side = [record for record in contacts if _finite(record, "contact_y_h")]

    def intent(record: Mapping[str, float]) -> float:
        # Some historical files wrote actual side to prefer_forehand and intent to intended_forehand.
        for key in ("intended_forehand", "prefer_forehand"):
            if _finite(record, key):
                return float(record[key])
        return float("nan")

    preferred_side = [record for record in side if math.isfinite(intent(record))]
    face = [record for record in contacts if _finite(record, "contact_face_nx")]
    preferred_face = [record for record in face if math.isfinite(intent(record))]
    velocity = [record for record in contacts if _finite(record, "contact_racket_vx_h")]
    complete = [
        record
        for record in preferred_side
        if _finite(record, "contact_face_nx")
        and _finite(record, "contact_yaw_abs")
        and _finite(record, "contact_racket_vx_h")
    ]

    def side_matches(record: Mapping[str, float], forehand: bool) -> bool:
        return (intent(record) > 0.5) == forehand and (
            float(record["contact_y_h"]) <= forehand_y if forehand else float(record["contact_y_h"]) >= backhand_y
        )

    def face_matches(record: Mapping[str, float], forehand: bool) -> bool:
        return (intent(record) > 0.5) == forehand and (
            float(record["contact_face_nx"]) >= min_face_align
            if forehand
            else float(record["contact_face_nx"]) <= -min_face_align
        )

    def combined_matches(record: Mapping[str, float], forehand: bool) -> bool:
        return (
            side_matches(record, forehand)
            and face_matches(record, forehand)
            and abs(float(record["contact_yaw_abs"])) <= max_yaw_rad
            and float(record["contact_racket_vx_h"]) > 0.0
        )

    combined_fh = sum(combined_matches(record, True) for record in complete)
    combined_bh = sum(combined_matches(record, False) for record in complete)
    airborne = [record for record in contacts if record.get("airborne_hit", 0.0) > 0.5]
    legal_airborne = [
        record for record in airborne if record.get("legal_in", 0.0) > 0.5 and record.get("fell", 0.0) <= 0.5
    ]
    high = [record for record in contacts if record.get("ball_high", 0.0) > 0.5]
    high_airborne = [record for record in high if record.get("airborne_hit", 0.0) > 0.5]
    high_legal_airborne = [
        record for record in high_airborne if record.get("legal_in", 0.0) > 0.5 and record.get("fell", 0.0) <= 0.5
    ]
    struck = [
        record
        for record in contacts
        if _finite(record, "struck_face") and _finite(record, "required_stroke") and record["struck_face"] != 0
    ]

    def stroke_stats(sign: float) -> dict:
        hit = [record for record in struck if float(record["struck_face"]) == sign]
        req = [record for record in struck if float(record["required_stroke"]) == sign]
        matched = [record for record in req if float(record["struck_face"]) == sign]
        return {
            "struck": len(hit),
            "required": len(req),
            "match_rate": _rate(len(matched), len(req)),
            "aim_off_deg_mean": _mean_records(hit, "face_aim_off_deg"),
            "aim_ok_rate": _rate(sum(float(record.get("face_aim_off_deg", 1.0)) <= 0.0 for record in hit), len(hit)),
            "elev_deg_mean": _mean_records(hit, "face_elev_deg"),
            "legal_rate_when_required": _rate(sum(record.get("legal_in", 0.0) > 0.5 for record in matched), len(req)),
        }

    return {
        "trials": len(records),
        "contact_trials": len(contacts),
        # Struck-face binding (the training definition): physical face that touched the shuttle vs the
        # stroke latched at the feed; +1 forehand (+X face), -1 backhand (-X face).
        "stroke_binding": {
            "samples": len(struck),
            "forehand": stroke_stats(1.0),
            "backhand": stroke_stats(-1.0),
        },
        "contact_side": {
            "samples": len(side),
            "coverage_rate": _rate(len(side), len(contacts)),
            "forehand_side": sum(float(record["contact_y_h"]) <= forehand_y for record in side),
            "backhand_side": sum(float(record["contact_y_h"]) >= backhand_y for record in side),
            "preferred_side_samples": len(preferred_side),
            "preferred_side_matches": sum(
                side_matches(record, True) or side_matches(record, False) for record in preferred_side
            ),
            "preferred_side_match_rate": _rate(
                sum(side_matches(record, True) or side_matches(record, False) for record in preferred_side),
                len(preferred_side),
            ),
        },
        "racket_face": {
            "samples": len(face),
            "coverage_rate": _rate(len(face), len(contacts)),
            "forehand_face": sum(float(record["contact_face_nx"]) >= min_face_align for record in face),
            "backhand_face": sum(float(record["contact_face_nx"]) <= -min_face_align for record in face),
            "preferred_face_samples": len(preferred_face),
            "preferred_face_matches": sum(
                face_matches(record, True) or face_matches(record, False) for record in preferred_face
            ),
            "preferred_face_match_rate": _rate(
                sum(face_matches(record, True) or face_matches(record, False) for record in preferred_face),
                len(preferred_face),
            ),
        },
        "control_step_swing": {
            "samples": len(velocity),
            "coverage_rate": _rate(len(velocity), len(contacts)),
            "forward": sum(float(record["contact_racket_vx_h"]) > 0.0 for record in velocity),
            "forward_rate": _rate(
                sum(float(record["contact_racket_vx_h"]) > 0.0 for record in velocity), len(velocity)
            ),
            "mean_vx_h_mps": _mean_records(velocity, "contact_racket_vx_h"),
            "mean_vy_h_mps": _mean_records(velocity, "contact_racket_vy_h"),
            "mean_vz_h_mps": _mean_records(velocity, "contact_racket_vz_h"),
        },
        "combined_strokes": {
            "samples": len(complete),
            "coverage_rate": _rate(len(complete), len(contacts)),
            "preferred_forehand": combined_fh,
            "preferred_backhand": combined_bh,
            "unclassified": len(complete) - combined_fh - combined_bh,
        },
        "airborne": {
            "contact_denominator": len(contacts),
            "airborne_contacts": len(airborne),
            "airborne_rate": _rate(len(airborne), len(contacts)),
            "legal_airborne_contacts": len(legal_airborne),
            "legal_rate_among_airborne": _rate(len(legal_airborne), len(airborne)),
            "high_ball_contacts": len(high),
            "high_ball_airborne_contacts": len(high_airborne),
            "high_ball_airborne_rate": _rate(len(high_airborne), len(high)),
            "high_ball_legal_airborne_contacts": len(high_legal_airborne),
            "high_ball_legal_rate_among_airborne": _rate(len(high_legal_airborne), len(high_airborne)),
        },
        "height": {
            "contact_z_samples": sum(_finite(record, "contact_z") for record in contacts),
            "mean_contact_z_m": _mean_records(contacts, "contact_z"),
            "mean_peak_root_z_m": _mean_records(
                [record for record in contacts if _finite(record, "jump_root_z") and record["jump_root_z"] > 0.0],
                "jump_root_z",
            ),
            "mean_pelvis_lift_m": _mean_records(contacts, "jump_height"),
        },
        "thresholds": {
            "forehand_y": float(forehand_y),
            "backhand_y": float(backhand_y),
            "max_yaw_rad": float(max_yaw_rad),
            "min_face_align": float(min_face_align),
        },
    }
