"""Diagnose three-height preparation and dynamic swing reachability on the original robot.

IK and dynamic replay are separate evidence levels. IK may write joint states while
screening preparation/contact geometry. Each selected tier then gets a FRESH normal
reset followed by original joint-position actions, delayed PD actuators, a free root,
original gravity and contacts. No root/joint state or external support is written after
that replay starts. A diagnostic controller failure is not a policy result or proof
that the robot cannot execute the motion.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import traceback
from datetime import datetime
from pathlib import Path

import torch
from isaaclab.app import AppLauncher

CANDIDATE_HEIGHTS_M = (0.60, 0.90, 1.20)
HEIGHT_OFFSETS_M = (0.0, -0.05, 0.05, -0.10, 0.10)
XY_OFFSET_M = (0.35, -0.35)
SWING_S = 0.20
PREPARATION_STEPS = 150
PREPARATION_RAMP_STEPS = 100
SWING_STEPS = 10
RECOVERY_STEPS = 50
EXPECTED_STEP_DT = 0.02
CONTACT_FORCE_THRESHOLD_N = 0.1
HARD_LIMIT_MARGIN_RAD = 1e-4
GEOMETRY_THRESHOLDS = {
    "normal_position_error_m": 0.025,
    "tangent_b_position_error_m": 0.040,
    "tangent_c_position_error_m": 0.060,
    "directed_face_angle_deg": 15.0,
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--ik_iterations", type=int, default=180)
parser.add_argument("--twists", type=int, default=12)
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
if args.ik_iterations <= 0 or args.twists <= 0:
    parser.error("--ik_iterations and --twists must be positive")
args.output = args.output.expanduser().resolve()
if args.output.exists():
    parser.error(f"Refusing to overwrite diagnostic output: {args.output}")
args.headless = True
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa:E402,F401
import gymnasium as gym  # noqa:E402
from badmintonlab_game.tasks.manager_based.badmintonlab_game.command_env import CommandTrainEnvCfg  # noqa:E402
from badmintonlab_game.tasks.manager_based.badmintonlab_game.reward_math import racket_center_reference  # noqa:E402
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg  # noqa:E402
from isaaclab.sensors import ContactSensorCfg  # noqa:E402
from isaaclab.utils.math import quat_apply, quat_from_angle_axis, quat_mul, quat_slerp  # noqa:E402

LOCAL_AXIS = torch.tensor([1.0, 0.0, 0.0])
ROBOT_LINKS = (
    "Trunk",
    "H1",
    "H2",
    "AL1",
    "AL2",
    "AL3",
    "left_hand_link",
    "AR1",
    "AR2",
    "AR3",
    "right_hand_link",
    "Waist",
    "Hip_Pitch_Left",
    "Hip_Roll_Left",
    "Hip_Yaw_Left",
    "Shank_Left",
    "Ankle_Cross_Left",
    "left_foot_link",
    "Hip_Pitch_Right",
    "Hip_Roll_Right",
    "Hip_Yaw_Right",
    "Shank_Right",
    "Ankle_Cross_Right",
    "right_foot_link",
    "racket_link",
    "racket_sweet_spot",
)


def tangent_basis(normal):
    """The exact world-up b/c construction used by the command tracking reward."""
    helper = torch.zeros_like(normal)
    helper[2] = 1.0
    if abs(float(helper.dot(normal))) > 0.95:
        helper.zero_()
        helper[0] = 1.0
    tangent_b = torch.nn.functional.normalize(torch.cross(helper, normal, dim=0), dim=0)
    tangent_c = torch.nn.functional.normalize(torch.cross(normal, tangent_b, dim=0), dim=0)
    return tangent_b, tangent_c


def quat_between(source, target):
    """Minimal world-frame rotation taking one unit vector to another, in wxyz."""
    dot = torch.dot(source, target).clamp(-1.0, 1.0)
    cross = torch.cross(source, target, dim=0)
    if float(dot) < -0.999999:
        helper = torch.tensor([1.0, 0.0, 0.0], device=source.device, dtype=source.dtype)
        if abs(float(source[0])) > 0.9:
            helper = torch.tensor([0.0, 1.0, 0.0], device=source.device, dtype=source.dtype)
        cross = torch.nn.functional.normalize(torch.cross(source, helper, dim=0), dim=0)
        return torch.cat((torch.zeros(1, device=source.device, dtype=source.dtype), cross))
    return torch.nn.functional.normalize(torch.cat(((1 + dot).unsqueeze(0), cross)), dim=0)


def measure(robot, sweet_id, origin, target_position, target_normal, target_velocity):
    """Signed court-frame geometry and actual world velocity in the command basis."""
    position = robot.data.body_pos_w[0, sweet_id] - origin
    velocity = robot.data.body_lin_vel_w[0, sweet_id]
    quaternion = robot.data.body_quat_w[0, sweet_id]
    face = quat_apply(quaternion, LOCAL_AXIS.to(device=position.device, dtype=position.dtype))
    tangent_b, tangent_c = tangent_basis(target_normal)
    error = position - target_position
    signed_dot = torch.dot(face, target_normal).clamp(-1, 1)
    actual_normal_velocity = torch.dot(velocity, target_normal)
    actual_tangent_b_velocity = torch.dot(velocity, tangent_b)
    actual_tangent_c_velocity = torch.dot(velocity, tangent_c)
    target_normal_velocity = torch.dot(target_velocity, target_normal)
    return {
        "racket_center_position_m": position,
        "racket_center_velocity_mps": velocity,
        "racket_face_normal": face,
        "target_position_m": target_position,
        "target_velocity_mps": target_velocity,
        "normal_position_error_m": torch.dot(error, target_normal),
        "tangent_b_position_error_m": torch.dot(error, tangent_b),
        "tangent_c_position_error_m": torch.dot(error, tangent_c),
        "position_error_m": error.norm(),
        "signed_face_dot": signed_dot,
        "directed_face_angle_deg": torch.rad2deg(torch.acos(signed_dot)),
        "undirected_face_angle_deg": torch.rad2deg(torch.acos(signed_dot.abs().clamp(-1, 1))),
        "actual_signed_normal_velocity_mps": actual_normal_velocity,
        "actual_signed_tangent_b_velocity_mps": actual_tangent_b_velocity,
        "actual_signed_tangent_c_velocity_mps": actual_tangent_c_velocity,
        "actual_tangent_speed_mps": torch.sqrt(
            actual_tangent_b_velocity.square() + actual_tangent_c_velocity.square()
        ),
        "target_signed_normal_velocity_mps": target_normal_velocity,
        "signed_normal_velocity_error_mps": actual_normal_velocity - target_normal_velocity,
        "absolute_normal_velocity_error_mps": (actual_normal_velocity - target_normal_velocity).abs(),
    }


def within_geometry(errors):
    """Apply the three independent position limits and the directed-face limit."""
    return bool(
        abs(float(errors["normal_position_error_m"])) <= GEOMETRY_THRESHOLDS["normal_position_error_m"]
        and abs(float(errors["tangent_b_position_error_m"]))
        <= GEOMETRY_THRESHOLDS["tangent_b_position_error_m"]
        and abs(float(errors["tangent_c_position_error_m"]))
        <= GEOMETRY_THRESHOLDS["tangent_c_position_error_m"]
        and float(errors["directed_face_angle_deg"]) <= GEOMETRY_THRESHOLDS["directed_face_angle_deg"]
    )


def json_value(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return value.item() if value.ndim == 0 else value.tolist()
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def reference(center, normal, speed, time_left, device):
    position, velocity = racket_center_reference(
        center[None],
        normal[None],
        speed[None],
        torch.tensor([time_left], device=device),
        SWING_S,
    )
    return position[0], velocity[0]


def public_candidate(candidate):
    result = {
        key: json_value(value)
        for key, value in candidate.items()
        if key not in ("q", "target_q", "errors")
    }
    result["errors"] = json_value(candidate["errors"])
    result["joint_positions_rad"] = {
        name: float(value) for name, value in zip(candidate["joint_names"], candidate["q"], strict=True)
    }
    result["joint_hard_limit_margins_rad"] = json_value(candidate["joint_limit_margins"])
    return result


def contact_snapshot(raw, contact_names):
    """Record all measured contacts; unavailable data is never converted to no contact."""
    external_entries = []
    external_errors = []
    external_valid = False
    nonfoot_external_contact = None
    try:
        forces = raw.scene["robot_external_contact"].data.net_forces_w[0]
        external_valid = (
            forces.ndim == 2
            and forces.shape[0] == len(contact_names)
            and forces.shape[1] == 3
            and bool(torch.isfinite(forces).all())
        )
        if not external_valid:
            external_errors.append(f"invalid unfiltered net_forces_w shape/data: {tuple(forces.shape)}")
        else:
            for body, force in zip(contact_names, forces.norm(dim=-1).detach().cpu(), strict=True):
                if float(force) > CONTACT_FORCE_THRESHOLD_N:
                    external_entries.append(
                        {"body": body, "is_foot": "foot" in body.lower(), "force_N": float(force)}
                    )
            nonfoot_external_contact = any(not entry["is_foot"] for entry in external_entries)
    except Exception as error:  # Explicitly preserve missing sensor/API data as unavailable.
        external_errors.append(f"{type(error).__name__}: {error}")

    self_pairs = []
    self_errors = []
    self_data_valid = True
    pair_name_mapping_valid = True
    for link in ROBOT_LINKS:
        try:
            matrix = raw.scene[f"self_contact_{link}"].data.force_matrix_w
            shape_valid = matrix.ndim == 4 and matrix.shape[0] == 1 and matrix.shape[1] == 1
            if not shape_valid or not bool(torch.isfinite(matrix).all()):
                self_data_valid = False
                pair_name_mapping_valid = False
                self_errors.append(f"{link}: invalid force_matrix_w shape/data {tuple(matrix.shape)}")
                continue
            mapping_valid = matrix.shape[2] == len(contact_names)
            pair_name_mapping_valid &= mapping_valid
            force = matrix[0, 0].norm(dim=-1)
            for filter_index in (force > CONTACT_FORCE_THRESHOLD_N).nonzero().flatten().tolist():
                other = contact_names[filter_index] if mapping_valid else None
                self_pairs.append(
                    {
                        "sensor_body": link,
                        "other_body": other,
                        "other_filter_index": filter_index,
                        "force_N": float(force[filter_index]),
                        "pair_name": f"{link} <-> {other}" if other is not None else None,
                    }
                )
        except Exception as error:  # A missing link sensor means unknown, not collision-free.
            self_data_valid = False
            pair_name_mapping_valid = False
            self_errors.append(f"{link}: {type(error).__name__}: {error}")
    return {
        "external_contact_data_valid": external_valid,
        "nonfoot_external_contact": nonfoot_external_contact if external_valid else None,
        "external_contacts": external_entries,
        "external_contact_errors": external_errors,
        "self_contact_data_valid": self_data_valid,
        "self_contact_present": bool(self_pairs) if self_data_valid else None,
        "self_contact_pair_count": len(self_pairs),
        "self_contact_pairs": self_pairs,
        "self_pair_name_mapping_valid": pair_name_mapping_valid,
        "self_contact_errors": self_errors,
    }


def summarize_contacts(records):
    unique_pairs = {}
    unique_external = {}
    for row in records:
        for pair in json.loads(row["self_contact_pairs"]):
            unique_pairs[json.dumps(pair, sort_keys=True)] = pair
        for contact in json.loads(row["external_contacts"]):
            unique_external[json.dumps(contact, sort_keys=True)] = contact
    return {
        "nonfoot_external_contact_step_count": sum(row["nonfoot_external_contact"] is True for row in records),
        "external_contact_data_unavailable_step_count": sum(
            not row["external_contact_data_valid"] for row in records
        ),
        "self_contact_step_count": sum(row["self_contact_present"] is True for row in records),
        "self_contact_data_unavailable_step_count": sum(not row["self_contact_data_valid"] for row in records),
        "self_contact_pair_measurement_count": sum(row["self_contact_pair_count"] for row in records),
        "unique_self_contact_pairs": list(unique_pairs.values()),
        "unique_external_contacts": list(unique_external.values()),
        "all_self_pair_names_resolved": all(
            row["self_pair_name_mapping_valid"] for row in records
        ),
        "self_collision_used_as_automatic_pass_or_fail": False,
        "all_measured_pairs_including_connected_adjacent_links_are_recorded": True,
    }


def install_replay_command(raw, tier_index, center, normal, speed, stand):
    """Fix only command tensors after normal reset; this writes no physical state."""
    command = raw.command
    root_xy = raw.scene["robot_0"].data.root_pos_w[0, :2] - raw.scene.env_origins[0, :2]
    raw.episode_active[0] = True
    raw.episode_center[0] = center
    raw.episode_normal[0] = normal
    raw.episode_speed[0] = speed
    raw.episode_stand[0] = stand
    raw.episode_target_time[0] = 3.0 + SWING_S
    raw.episode_end[0] = 1000
    raw.episode_start_xy[0] = root_xy
    raw.movement_direction[0] = -1
    raw.movement_distance[0] = (stand - root_xy).norm()
    raw.swing_height_tier[0] = tier_index
    command.active[0] = True
    command.attempted[0] = True
    command.hit_done[0] = False
    command.plan_made[0] = True
    command.stand[0] = stand
    command.strike[0] = center + 0.03 * normal
    command.direction[0] = normal
    command.delta_v[0] = normal
    command.incoming[0] = 0
    command.magnitude[0] = speed
    command.deadline[0] = 3.0 + SWING_S
    raw.max_episode_length = 1000


def main():
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    cfg = CommandTrainEnvCfg()
    cfg.scene.num_envs = 1
    cfg.seed = 1007
    cfg.sim.device = args.device
    # Ground filtering and many-to-many filtering are unsupported by this Isaac
    # backend. Keep unfiltered external forces and one-to-many self sensors per link.
    cfg.scene.robot_external_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot0/.*",
        filter_prim_paths_expr=[],
        history_length=1,
        track_air_time=False,
    )
    for link in ROBOT_LINKS:
        setattr(
            cfg.scene,
            f"self_contact_{link}",
            ContactSensorCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot0/{link}",
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot0/.*"],
                history_length=1,
                track_air_time=False,
            ),
        )
    env = gym.make("BadmintonLab-Game-Command-Train", cfg=cfg)
    records = []
    try:
        raw = env.unwrapped
        env.reset()
        if not math.isclose(raw.step_dt, EXPECTED_STEP_DT, abs_tol=1e-9):
            raise RuntimeError(f"Diagnostic requires 0.02 s control steps, got {raw.step_dt}")
        robot = raw.scene["robot_0"]
        sweet_id = raw.sweet_id
        origin = raw.scene.env_origins[0]
        template = raw._serve_template()
        normal = torch.nn.functional.normalize(template["normal"], dim=0)
        template_speed = template["speed"].clone()
        speed = template_speed.clamp(1.0, 1.5)
        stand = template["stand"].clone()
        center_xy = stand + torch.tensor(XY_OFFSET_M, device=raw.device)
        tangent_b, tangent_c = tangent_basis(normal)
        default_q = robot.data.default_joint_pos[0].clone()
        lower = robot.data.joint_pos_limits[0, :, 0].clone()
        upper = robot.data.joint_pos_limits[0, :, 1].clone()
        joint_names = list(robot.joint_names)
        controller = DifferentialIKController(
            DifferentialIKControllerCfg(
                command_type="pose", ik_method="dls", ik_params={"lambda_val": 0.03}
            ),
            num_envs=1,
            device=raw.device,
        )

        def refresh(q):
            # IK-only state writes. Dynamic replay never calls this function.
            robot.write_joint_state_to_sim(q[None], torch.zeros_like(q)[None])
            raw.scene.write_data_to_sim()
            raw.sim.forward()
            raw.scene.update(raw.physics_dt)

        def solve_single(target_position, target_velocity, target_q, initial_q, phase, twist_deg, time_left=None):
            q = initial_q.clone()
            refresh(q)
            controller.set_command(torch.cat((target_position + origin, target_q))[None])
            best = None
            converged_iteration = None
            iterations_done = 0
            for iteration in range(args.ik_iterations):
                iterations_done = iteration + 1
                ee_pos = robot.data.body_pos_w[0, sweet_id]
                ee_quat = robot.data.body_quat_w[0, sweet_id]
                jacobian = robot.root_physx_view.get_jacobians()[0, sweet_id][:, 6:].unsqueeze(0)
                updated = controller.compute(ee_pos[None], ee_quat[None], jacobian, q[None])[0]
                q = (q + (updated - q).clamp(-0.08, 0.08)).clamp(lower, upper)
                refresh(q)
                errors = measure(robot, sweet_id, origin, target_position, normal, target_velocity)
                score = float(errors["position_error_m"]) + 0.003 * float(errors["directed_face_angle_deg"])
                margins = torch.minimum(q - lower, upper - q)
                candidate = {
                    "phase": phase,
                    "reference_time_left_s": time_left,
                    "twist_deg": twist_deg,
                    "iterations": iterations_done,
                    "best_iteration": iterations_done,
                    "converged_iteration": None,
                    "score": score,
                    "q": q.clone(),
                    "target_q": target_q.clone(),
                    "joint_names": joint_names,
                    "joint_limit_margins": {
                        name: float(margin) for name, margin in zip(joint_names, margins.detach().cpu(), strict=True)
                    },
                    "at_hard_limit_joints": [
                        name
                        for name, margin in zip(joint_names, margins.detach().cpu(), strict=True)
                        if float(margin) < HARD_LIMIT_MARGIN_RAD
                    ],
                    "errors": errors,
                    "geometry_pass": within_geometry(errors),
                    "min_body_center_height_m": float(
                        (robot.data.body_pos_w[0, :, 2] - origin[2]).min()
                    ),
                }
                key = (not candidate["geometry_pass"], score)
                if best is None or key < (not best["geometry_pass"], best["score"]):
                    best = candidate
                if float(errors["position_error_m"]) < 0.004 and float(errors["directed_face_angle_deg"]) < 2.0:
                    converged_iteration = iteration + 1
                    break
            best["iterations"] = iterations_done
            best["converged_iteration"] = converged_iteration
            return best

        def solve(target_position, target_velocity, phase):
            best = None
            for twist_index in range(args.twists):
                twist_deg = 360.0 * twist_index / args.twists
                refresh(default_q)
                current_face = quat_apply(
                    robot.data.body_quat_w[0, sweet_id],
                    LOCAL_AXIS.to(device=raw.device, dtype=normal.dtype),
                )
                target_q = quat_mul(quat_between(current_face, normal), robot.data.body_quat_w[0, sweet_id])
                twist = quat_from_angle_axis(torch.tensor(math.radians(twist_deg), device=raw.device), normal)
                target_q = torch.nn.functional.normalize(quat_mul(twist, target_q), dim=0)
                candidate = solve_single(
                    target_position, target_velocity, target_q, default_q, phase, twist_deg
                )
                key = (not candidate["geometry_pass"], candidate["score"])
                if best is None or key < (not best["geometry_pass"], best["score"]):
                    best = candidate
            return best

        selected_candidates = []
        for nominal_height in CANDIDATE_HEIGHTS_M:
            attempts = []
            selected = None
            for offset in HEIGHT_OFFSETS_M:
                height = nominal_height + offset
                center = torch.cat((center_xy, torch.tensor([height], device=raw.device)))
                preparation, zero_velocity = reference(center, normal, speed, SWING_S, raw.device)
                _, contact_velocity = reference(center, normal, speed, 0.0, raw.device)
                preparation_ik = solve(preparation, zero_velocity, "preparation")
                contact_ik = solve(center, contact_velocity, "contact")
                geometry_pass = preparation_ik["geometry_pass"] and contact_ik["geometry_pass"]
                attempt = {
                    "height_m": height,
                    "offset_m": offset,
                    "center": center,
                    "preparation": preparation_ik,
                    "contact": contact_ik,
                    "both_geometry_pass": geometry_pass,
                }
                attempts.append(attempt)
                if geometry_pass:
                    selected = attempt
                    break
            selected_candidates.append(
                {
                    "nominal_height_m": nominal_height,
                    "attempts": attempts,
                    "selected": selected,
                }
            )

        selected_heights = [
            item["selected"]["height_m"] if item["selected"] is not None else None
            for item in selected_candidates
        ]
        spacings = [
            selected_heights[index + 1] - selected_heights[index]
            if selected_heights[index] is not None and selected_heights[index + 1] is not None
            else None
            for index in range(2)
        ]
        all_geometry_pass = all(item["selected"] is not None for item in selected_candidates)
        spacing_pass = all(value is not None and value >= 0.15 - 1e-9 for value in spacings)
        middle_height = selected_heights[1]
        middle_pass = middle_height is not None and abs(middle_height - 0.873) <= 0.10 + 1e-9
        final_three_tiers_valid = all_geometry_pass and spacing_pass and middle_pass
        failure_reasons = []
        if not all_geometry_pass:
            failure_reasons.append("At least one nominal height and its ordered offsets failed preparation/contact IK.")
        if not spacing_pass:
            failure_reasons.append("Selected adjacent heights do not all have spacing >= 0.15 m.")
        if not middle_pass:
            failure_reasons.append("Selected middle height is outside 0.873 +/- 0.10 m.")

        # Build diagnostic swing joint targets from the same 0.20 s reference curve.
        # These IK waypoints control only the replay; they are not dynamic evidence.
        if final_three_tiers_valid:
            for item in selected_candidates:
                selected = item["selected"]
                preparation_ik = selected["preparation"]
                contact_ik = selected["contact"]
                swing = []
                previous_q = preparation_ik["q"]
                for swing_step in range(1, SWING_STEPS):
                    time_left = SWING_S - swing_step * EXPECTED_STEP_DT
                    target_position, target_velocity = reference(
                        selected["center"], normal, speed, time_left, raw.device
                    )
                    alpha = swing_step / SWING_STEPS
                    target_q = quat_slerp(
                        preparation_ik["target_q"].clone(), contact_ik["target_q"].clone(), alpha
                    )
                    waypoint = solve_single(
                        target_position,
                        target_velocity,
                        target_q,
                        previous_q,
                        "swing",
                        None,
                        time_left,
                    )
                    swing.append(waypoint)
                    previous_q = waypoint["q"]
                swing.append(contact_ik)
                selected["swing"] = swing

        kinematic_report = {
            "evidence_level": "joint-limit IK only; not policy or dynamic execution evidence",
            "joint_writes_allowed_in_this_phase_only": True,
            "joint_hard_limits_rad": {
                name: [float(low), float(high)]
                for name, low, high in zip(joint_names, lower.detach().cpu(), upper.detach().cpu(), strict=True)
            },
            "candidates": [
                {
                    "nominal_height_m": item["nominal_height_m"],
                    "selected_height_m": (
                        item["selected"]["height_m"] if item["selected"] is not None else None
                    ),
                    "selected_offset_m": (
                        item["selected"]["offset_m"] if item["selected"] is not None else None
                    ),
                    "geometry_pass": item["selected"] is not None,
                    "attempts": [
                        {
                            "height_m": attempt["height_m"],
                            "offset_m": attempt["offset_m"],
                            "racket_center_contact": json_value(attempt["center"]),
                            "both_geometry_pass": attempt["both_geometry_pass"],
                            "preparation": public_candidate(attempt["preparation"]),
                            "contact": public_candidate(attempt["contact"]),
                        }
                        for attempt in item["attempts"]
                    ],
                }
                for item in selected_candidates
            ],
            "diagnostic_swing_ik_waypoints": [
                {
                    "selected_height_m": item["selected"]["height_m"],
                    "waypoints": [public_candidate(waypoint) for waypoint in item["selected"]["swing"]],
                }
                for item in selected_candidates
                if item["selected"] is not None and "swing" in item["selected"]
            ],
        }
        protocol = {
            "candidate_heights_m": list(CANDIDATE_HEIGHTS_M),
            "ordered_height_offsets_m": list(HEIGHT_OFFSETS_M),
            "geometry_thresholds": GEOMETRY_THRESHOLDS,
            "tangent_thresholds_are_independent_not_hypot_merged": True,
            "tangent_b": json_value(tangent_b),
            "tangent_c": json_value(tangent_c),
            "fixed_destination_stand": json_value(stand),
            "fixed_destination_stand_source": "existing true serve template",
            "racket_center_xy_offset_from_stand_m": list(XY_OFFSET_M),
            "directed_normal": json_value(normal),
            "normal_source": "existing true serve template; unchanged for every height and offset",
            "template_normal_speed_mps": json_value(template_speed),
            "diagnostic_normal_speed_mps": json_value(speed),
            "template_speed_clipped_to_1p0_1p5": not bool(torch.equal(template_speed, speed)),
            "official_serve_ball_strike_for_template_provenance": json_value(template["strike"]),
            "reference_swing_s": SWING_S,
            "control_dt_s": raw.step_dt,
            "preparation_steps": PREPARATION_STEPS,
            "preparation_ramp_steps": PREPARATION_RAMP_STEPS,
            "preparation_hold_steps": PREPARATION_STEPS - PREPARATION_RAMP_STEPS,
            "swing_steps": SWING_STEPS,
            "recovery_steps": RECOVERY_STEPS,
            "contact_at_time_s": (PREPARATION_STEPS + SWING_STEPS) * raw.step_dt,
        }
        tier_validation = {
            "selected_heights_m": selected_heights,
            "adjacent_spacings_m": spacings,
            "all_candidates_have_passing_geometry": all_geometry_pass,
            "minimum_spacing_requirement_m": 0.15,
            "spacing_pass": spacing_pass,
            "middle_target_m": 0.873,
            "middle_tolerance_m": 0.10,
            "middle_pass": middle_pass,
            "final_three_tiers_valid": final_three_tiers_valid,
            "failure_reasons": failure_reasons,
            "low_only_fallback_used": False,
        }
        physical_reports = []
        normal_reset_idx = raw._reset_idx
        external_sensor = raw.scene["robot_external_contact"]
        contact_names = list(external_sensor.body_names)
        foot_names = [name for name in contact_names if "foot" in name.lower()]
        action_term = raw.action_manager.get_term("player_0")
        action_scale = action_term._scale[0].clone()
        action_offset = action_term._offset[0].clone()
        if list(action_term._joint_names) != joint_names:
            raise RuntimeError("Diagnostic expects the original all-joint player_0 action ordering")

        if final_three_tiers_valid:
            for tier_index, item in enumerate(selected_candidates):
                selected = item["selected"]
                center = selected["center"]
                preparation_ik = selected["preparation"]
                contact_ik = selected["contact"]
                q_prep = preparation_ik["q"].to(raw.device)
                q_contact = contact_ik["q"].to(raw.device)
                swing = selected["swing"]

                # This fresh normal reset is the final root/joint state write. The
                # original bound reset is restored before each tier and disabled only
                # during replay so a terminal fall cannot silently reset the robot.
                raw._reset_idx = normal_reset_idx
                env.reset()
                replay_root = robot.data.root_state_w[0].clone()
                install_replay_command(raw, tier_index, center, normal, speed, stand)
                raw._reset_idx = lambda env_ids: None
                replay_records = []
                standing_streak = 0
                terminal = None
                target_sample = None
                preparation_position, preparation_velocity = reference(
                    center, normal, speed, SWING_S, raw.device
                )
                total_steps = PREPARATION_STEPS + SWING_STEPS + RECOVERY_STEPS
                for global_step in range(1, total_steps + 1):
                    if global_step <= PREPARATION_STEPS:
                        phase = "preparation"
                        phase_step = global_step
                        alpha = min(phase_step / PREPARATION_RAMP_STEPS, 1.0)
                        desired = torch.lerp(default_q, q_prep, alpha)
                        target_position = preparation_position
                        target_velocity = preparation_velocity
                        time_left = SWING_S
                    elif global_step <= PREPARATION_STEPS + SWING_STEPS:
                        phase = "swing"
                        phase_step = global_step - PREPARATION_STEPS
                        waypoint = swing[phase_step - 1]
                        desired = waypoint["q"]
                        target_position = waypoint["errors"]["target_position_m"]
                        target_velocity = waypoint["errors"]["target_velocity_mps"]
                        time_left = SWING_S - phase_step * EXPECTED_STEP_DT
                    else:
                        phase = "recovery"
                        phase_step = global_step - PREPARATION_STEPS - SWING_STEPS
                        desired = q_contact
                        target_position = center
                        target_velocity = torch.zeros_like(normal)
                        time_left = -phase_step * EXPECTED_STEP_DT
                    action = ((desired - action_offset) / action_scale)[None]
                    env.step(action)
                    errors = measure(robot, sweet_id, origin, target_position, normal, target_velocity)
                    contacts = contact_snapshot(raw, contact_names)
                    root = robot.data.root_pos_w[0] - origin
                    root_linear = robot.data.root_lin_vel_w[0]
                    root_angular_vector = robot.data.root_ang_vel_w[0]
                    root_speed = float(root_linear[:2].norm())
                    root_angular = float(root_angular_vector.norm())
                    lean = math.degrees(
                        math.acos(float((-robot.data.projected_gravity_b[0, 2]).clamp(-1, 1)))
                    )
                    stand_error = float((root[:2] - stand).norm())
                    actual_q = robot.data.joint_pos[0]
                    margins = torch.minimum(actual_q - lower, upper - actual_q)
                    at_limits = [
                        name
                        for name, margin in zip(joint_names, margins.detach().cpu(), strict=True)
                        if float(margin) < HARD_LIMIT_MARGIN_RAD
                    ]
                    limit_violations = int(
                        (
                            (actual_q < lower - HARD_LIMIT_MARGIN_RAD)
                            | (actual_q > upper + HARD_LIMIT_MARGIN_RAD)
                        ).sum()
                    )
                    computed = robot.data.computed_torque[0]
                    applied = robot.data.applied_torque[0]
                    torque_clipped = int(
                        ((applied.abs() + 1e-4 < computed.abs()) & (computed.abs() > 0.1)).sum()
                    )
                    standing_ok = bool(
                        root_speed <= 0.20
                        and root_angular <= 0.50
                        and lean <= 20.0
                        and float(root[2]) >= 0.45
                        and stand_error <= 0.15
                    )
                    standing_streak = standing_streak + 1 if standing_ok else 0
                    severe_now = bool(raw._severe_now()[0])
                    row = {
                        "tier": tier_index,
                        "nominal_height_m": item["nominal_height_m"],
                        "selected_height_m": selected["height_m"],
                        "selected_offset_m": selected["offset_m"],
                        "step": global_step,
                        "time_s": global_step * raw.step_dt,
                        "phase": phase,
                        "phase_step": phase_step,
                        "reference_time_left_s": time_left,
                        "normal_position_error_m": float(errors["normal_position_error_m"]),
                        "tangent_b_position_error_m": float(errors["tangent_b_position_error_m"]),
                        "tangent_c_position_error_m": float(errors["tangent_c_position_error_m"]),
                        "position_error_m": float(errors["position_error_m"]),
                        "signed_face_dot": float(errors["signed_face_dot"]),
                        "directed_face_angle_deg": float(errors["directed_face_angle_deg"]),
                        "undirected_face_angle_deg": float(errors["undirected_face_angle_deg"]),
                        "actual_signed_normal_velocity_mps": float(
                            errors["actual_signed_normal_velocity_mps"]
                        ),
                        "actual_signed_tangent_b_velocity_mps": float(
                            errors["actual_signed_tangent_b_velocity_mps"]
                        ),
                        "actual_signed_tangent_c_velocity_mps": float(
                            errors["actual_signed_tangent_c_velocity_mps"]
                        ),
                        "actual_tangent_speed_mps": float(errors["actual_tangent_speed_mps"]),
                        "target_signed_normal_velocity_mps": float(
                            errors["target_signed_normal_velocity_mps"]
                        ),
                        "signed_normal_velocity_error_mps": float(
                            errors["signed_normal_velocity_error_mps"]
                        ),
                        "absolute_normal_velocity_error_mps": float(
                            errors["absolute_normal_velocity_error_mps"]
                        ),
                        "root_x_m": float(root[0]),
                        "root_y_m": float(root[1]),
                        "root_height_m": float(root[2]),
                        "root_linear_velocity_x_mps": float(root_linear[0]),
                        "root_linear_velocity_y_mps": float(root_linear[1]),
                        "root_linear_velocity_z_mps": float(root_linear[2]),
                        "root_linear_speed_mps": root_speed,
                        "root_angular_velocity_x_radps": float(root_angular_vector[0]),
                        "root_angular_velocity_y_radps": float(root_angular_vector[1]),
                        "root_angular_velocity_z_radps": float(root_angular_vector[2]),
                        "root_angular_speed_radps": root_angular,
                        "stand_error_m": stand_error,
                        "lean_angle_deg": lean,
                        "at_hard_limit_joints": json.dumps(at_limits),
                        "joint_hard_limit_violation_count": limit_violations,
                        "min_joint_hard_limit_margin_rad": float(margins.min()),
                        "torque_clipped_joint_count": torque_clipped,
                        "standing_ok": standing_ok,
                        "standing_streak": standing_streak,
                        "severe_now": severe_now,
                        "terminal_now": bool(raw.end_mask[0]),
                        "geometry_pass": within_geometry(errors),
                        "max_abs_raw_action": float(action.abs().max()),
                        "external_contact_data_valid": contacts["external_contact_data_valid"],
                        "nonfoot_external_contact": contacts["nonfoot_external_contact"],
                        "external_contacts": json.dumps(contacts["external_contacts"]),
                        "external_contact_errors": json.dumps(contacts["external_contact_errors"]),
                        "self_contact_data_valid": contacts["self_contact_data_valid"],
                        "self_contact_present": contacts["self_contact_present"],
                        "self_contact_pair_count": contacts["self_contact_pair_count"],
                        "self_contact_pairs": json.dumps(contacts["self_contact_pairs"]),
                        "self_pair_name_mapping_valid": contacts["self_pair_name_mapping_valid"],
                        "self_contact_errors": json.dumps(contacts["self_contact_errors"]),
                    }
                    replay_records.append(row)
                    if phase == "swing" and phase_step == SWING_STEPS:
                        target_sample = {
                            "step": global_step,
                            "time_s": global_step * raw.step_dt,
                            "errors": json_value(errors),
                            "geometry_pass": within_geometry(errors),
                            "stand_error_m": stand_error,
                            "standing_ok": standing_ok,
                            "root_height_m": float(root[2]),
                            "lean_angle_deg": lean,
                            "at_hard_limit_joints": at_limits,
                            "nonfoot_external_contact": contacts["nonfoot_external_contact"],
                            "external_contact_data_valid": contacts["external_contact_data_valid"],
                            "self_contact_pairs": contacts["self_contact_pairs"],
                            "self_contact_data_valid": contacts["self_contact_data_valid"],
                        }
                    if terminal is None and bool(raw.end_mask[0]):
                        terminal = {
                            "step": global_step,
                            "time_s": global_step * raw.step_dt,
                            "severe_fall": bool(raw.end_fall[0]),
                            "end_steps": int(raw.end_steps[0]),
                        }
                records.extend(replay_records)
                hard_limit_union = sorted(
                    {
                        name
                        for row in replay_records
                        for name in json.loads(row["at_hard_limit_joints"])
                    }
                )
                physical_reports.append(
                    {
                        "tier": tier_index,
                        "nominal_height_m": item["nominal_height_m"],
                        "selected_height_m": selected["height_m"],
                        "selected_offset_m": selected["offset_m"],
                        "racket_center_contact": json_value(center),
                        "evidence_level": "diagnostic original-action/PD replay; not a learned-policy result",
                        "dynamic_controller_error_is_not_robot_impossibility": True,
                        "normal_reset_root_state": json_value(replay_root),
                        "fresh_normal_reset_before_replay": True,
                        "root_or_joint_writes_after_replay_start": False,
                        "external_support_after_replay_start": False,
                        "free_root_original_gravity_original_contact_delayed_pd": True,
                        "terminal_reset_disabled_to_preserve_physical_measurements": True,
                        "recovery_controller": "hold the contact IK joint target with the original action manager/PD",
                        "joint_action_scale": json_value(action_scale),
                        "joint_action_offset": json_value(action_offset),
                        "steps": len(replay_records),
                        "preparation_steps": sum(row["phase"] == "preparation" for row in replay_records),
                        "swing_steps": sum(row["phase"] == "swing" for row in replay_records),
                        "recovery_steps": sum(row["phase"] == "recovery" for row in replay_records),
                        "target_sample": target_sample,
                        "diagnostic_controller_speed_error": {
                            "actual_signed_normal_velocity_at_target_mps": target_sample["errors"][
                                "actual_signed_normal_velocity_mps"
                            ],
                            "commanded_signed_normal_velocity_at_target_mps": target_sample["errors"][
                                "target_signed_normal_velocity_mps"
                            ],
                            "signed_normal_velocity_error_at_target_mps": target_sample["errors"][
                                "signed_normal_velocity_error_mps"
                            ],
                            "exact_target_speed_match_within_1e-6_mps": (
                                target_sample["errors"]["absolute_normal_velocity_error_mps"] <= 1e-6
                            ),
                            "max_absolute_normal_velocity_error_over_0p2s_swing_mps": max(
                                row["absolute_normal_velocity_error_mps"]
                                for row in replay_records
                                if row["phase"] == "swing"
                            ),
                            "interpretation": "diagnostic controller error, not proof of robot impossibility",
                        },
                        "terminal": terminal,
                        "final_standing_streak": replay_records[-1]["standing_streak"],
                        "recovery_final_1s_hold_pass": (
                            replay_records[-1]["phase"] == "recovery"
                            and replay_records[-1]["standing_streak"] >= RECOVERY_STEPS
                        ),
                        "at_hard_limit_joints": hard_limit_union,
                        "max_joint_hard_limit_violation_count": max(
                            row["joint_hard_limit_violation_count"] for row in replay_records
                        ),
                        "max_torque_clipped_joint_count": max(
                            row["torque_clipped_joint_count"] for row in replay_records
                        ),
                        "min_root_height_m": min(row["root_height_m"] for row in replay_records),
                        "max_lean_angle_deg": max(row["lean_angle_deg"] for row in replay_records),
                        "max_root_linear_speed_mps": max(row["root_linear_speed_mps"] for row in replay_records),
                        "max_root_angular_speed_radps": max(
                            row["root_angular_speed_radps"] for row in replay_records
                        ),
                        "contacts": summarize_contacts(replay_records),
                    }
                )

        report = {
            "created": datetime.now().isoformat(),
            "diagnostic_only_not_a_policy_result": True,
            "ik_success_is_not_dynamic_success": True,
            "dynamic_speed_mismatch_is_diagnostic_controller_error_not_robot_impossibility": True,
            "protocol": protocol,
            "three_tier_validation": tier_validation,
            "kinematic": kinematic_report,
            "physical_replay": {
                "skipped": not final_three_tiers_valid,
                "skip_reasons": failure_reasons,
                "dynamic_0p2s_swing_tested": bool(physical_reports)
                and all(item["swing_steps"] == SWING_STEPS for item in physical_reports),
                "joint_action_scale": json_value(action_scale),
                "joint_action_offset": json_value(action_offset),
                "foot_body_names": foot_names,
                "contact_body_names": contact_names,
                "ground_filter_supported": False,
                "many_to_many_self_contact_filter_supported": False,
                "nonfoot_external_contact_semantics": (
                    "unfiltered net external contact force; ground-only classification is unavailable"
                ),
                "missing_or_invalid_contact_data_means_unknown_not_no_contact": True,
                "self_contact_sensor_count": len(ROBOT_LINKS),
                "self_contact_semantics": (
                    "one-to-many force matrix per link; every measured ordered pair is retained, including "
                    "physically connected/adjacent links; unresolved filter indices remain explicit null names"
                ),
                "self_contact_used_as_automatic_pass_or_fail": False,
                "tiers": physical_reports,
            },
        }
        (output / "report.json").write_text(json.dumps(json_value(report), indent=2) + "\n")
        fieldnames = list(records[0]) if records else ["tier", "selected_height_m", "step", "phase"]
        with (output / "trajectory.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
        print(f"[THREE_TIER] {json.dumps(tier_validation)}", flush=True)
        for physical in physical_reports:
            print(
                f"[PHYSICAL tier={physical['tier']}] {json.dumps(json_value(physical['target_sample']))}",
                flush=True,
            )
        print(f"[DIAGNOSTIC] saved {output}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
