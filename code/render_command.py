"""Render one fixed command episode with actor mean or a labelled fixed-seed sampling diagnostic."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import traceback
from pathlib import Path

import torch
from isaaclab.app import AppLauncher

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "rsl_rl"))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--eval_set", type=Path)
parser.add_argument("--sample_index", type=int)
parser.add_argument("--output", type=Path)
parser.add_argument(
    "--reward_design",
    choices=("legacy", "r32_v1", "r33_discovery_v1", "r34_discovery_stability_v1"),
    default=None,
    help="Optional evaluation-rule override when reusing identical pre-r32 initial states and targets.",
)
parser.add_argument("--slowdown", type=float, default=0.5)
parser.add_argument("--action_mode", choices=("mean", "sample"), default="mean")
parser.add_argument("--action_seed", type=int, default=1007)
parser.add_argument(
    "--preserve_eval_batch",
    action="store_true",
    help=(
        "Simulate the complete fixed-set batch and render only --sample_index. This preserves batched actor "
        "outputs and PhysX scheduling for closer trajectory comparison, but rendering is still an independent "
        "realization with no bitwise replay guarantee. Default single-env rendering is likewise independent."
    ),
)
parser.add_argument(
    "--extension_steps", type=int, default=0, help="Continue the same policy beyond the original episode end."
)
parser.add_argument(
    "--task_steps",
    type=int,
    default=None,
    help="Complete-task boundary used for labels, e.g. 200; longer rendering remains an extended diagnostic.",
)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--camera_eye", type=float, nargs=3, default=(0.0, -4.5, 2.8))
parser.add_argument("--camera_target", type=float, nargs=3, default=(-2.65, 0.15, 1.0))
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
required = ("checkpoint", "eval_set", "sample_index", "output")
missing = [f"--{name}" for name in required if getattr(args, name) is None]
if missing:
    parser.error("missing required arguments: " + ", ".join(missing))
if args.sample_index < 0 or args.extension_steps < 0 or args.slowdown <= 0:
    parser.error("--sample_index/--extension_steps must be nonnegative and --slowdown must be positive")
if args.task_steps is not None and args.task_steps <= 0:
    parser.error("--task_steps must be positive")
args.headless = True
args.enable_cameras = True
args.livestream = 0
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402,F401
import gymnasium as gym  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
from badmintonlab_game.tasks.manager_based.badmintonlab_game.command_env import ERROR_NAMES, CommandTrainEnvCfg  # noqa: E402
from export_policy import build, generate_indexed_action_noise, load  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from pxr import Gf, UsdGeom, UsdShade  # noqa: E402
from render_scene import MatchVisuals  # noqa: E402


def annotate(frame, lines, font):
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    for row, (text, color) in enumerate(lines):
        draw.text((18, 14 + 32 * row), text, fill=color, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(image)


def main():
    checkpoint = args.checkpoint.expanduser().resolve()
    eval_set = args.eval_set.expanduser().resolve()
    output = args.output.expanduser().resolve()
    metadata_path = output.with_suffix(".json")
    trajectory_path = output.with_suffix(".csv")
    for path in (output, metadata_path, trajectory_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite: {path}")
    payload = torch.load(eval_set, map_location="cpu", weights_only=False)
    if payload["suite"] != "commands":
        raise ValueError("This renderer requires a commands evaluation set")
    samples = payload["samples"]
    total = len(samples["active"])
    if args.sample_index >= total:
        raise IndexError(f"sample_index={args.sample_index}, but fixed set Count={total}")
    movement = payload["stage"] in ("a_move", "a_move_swing")
    if not bool(samples["active"][args.sample_index]) and not movement:
        raise ValueError(f"sample {args.sample_index} is stand-only; choose an active swing command")
    if args.preserve_eval_batch:
        batch = samples
        env_id = args.sample_index
    else:
        batch = {key: value[args.sample_index : args.sample_index + 1] for key, value in samples.items()}
        env_id = 0

    policy, layout, iteration = load(checkpoint)
    model = build(policy, layout).to(args.device).eval()
    cfg = CommandTrainEnvCfg()
    cfg.stage = payload["stage"]
    cfg.reward_design = args.reward_design or payload.get("reward_design", "legacy")
    if movement:
        cfg.complete_task = True
        cfg.aux_episode_steps = (300, 300)
        if cfg.reward_design == "r32_v1":
            cfg.movement_target_time_s = (2.5, 3.0)
            tiers = payload.get("generation", {}).get("racket_height_tiers_m")
            if tiers is not None:
                cfg.movement_height_tiers_m = tuple(tiers)
    cfg.scene.num_envs = total if args.preserve_eval_batch else 1
    cfg.seed = int(payload.get("seed", 1007))
    cfg.sim.device = args.device
    cfg.sim.render_interval = cfg.decimation
    cfg.sim.render.antialiasing_mode = "DLAA"
    cfg.sim.render.enable_shadows = True
    cfg.sim.render.enable_ambient_occlusion = True
    cfg.viewer.origin_type = "env"
    cfg.viewer.env_index = env_id
    cfg.viewer.eye = tuple(args.camera_eye)
    cfg.viewer.lookat = tuple(args.camera_target)
    cfg.viewer.resolution = (args.width, args.height)

    output.parent.mkdir(parents=True, exist_ok=True)
    env = gym.make("BadmintonLab-Game-Command-Train", cfg=cfg)
    frames = 0
    try:
        raw = env.unwrapped
        raw.set_eval_samples(batch)
        obs, _ = env.reset()
        if bool(raw.episode_active[env_id]) != bool(samples["active"][args.sample_index]):
            raise RuntimeError("Fixed command active flag was not restored")
        visuals = MatchVisuals(raw)
        stage = visuals.stage
        origin = raw.scene.env_origins[env_id].detach().cpu()
        target = (raw.episode_center[env_id].detach().cpu() + origin).tolist()
        normal = raw.episode_normal[env_id].detach().cpu().tolist()
        stand_target = [
            float(raw.episode_stand[env_id, 0] + origin[0]),
            float(raw.episode_stand[env_id, 1] + origin[1]),
            float(origin[2] + 0.04),
        ]
        if movement:
            stand_material = visuals._material("StandTarget", (0.05, 0.85, 1.0))
            stand_sphere = UsdGeom.Sphere.Define(stage, visuals.root + "/StandTarget")
            stand_sphere.CreateRadiusAttr(0.09)
            stand_sphere.AddTranslateOp().Set(Gf.Vec3d(*stand_target))
            UsdShade.MaterialBindingAPI.Apply(stand_sphere.GetPrim()).Bind(stand_material)
            start = [
                float(raw.episode_start_xy[env_id, 0] + origin[0]),
                float(raw.episode_start_xy[env_id, 1] + origin[1]),
                stand_target[2],
            ]
            visuals._curves("StandTargetDirection", [[start, stand_target]], 0.012, stand_material)
        if bool(raw.episode_active[env_id]):
            target_material = visuals._material("CommandTarget", (1.0, 0.72, 0.08))
            sphere = UsdGeom.Sphere.Define(stage, visuals.root + "/CommandTarget")
            sphere.CreateRadiusAttr(0.035)
            sphere.AddTranslateOp().Set(Gf.Vec3d(*target))
            UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(target_material)
            normal_end = [target[i] + 0.22 * normal[i] for i in range(3)]
            visuals._curves("CommandNormal", [[target, normal_end]], 0.009, target_material)

        render_product = rep.create.render_product(cfg.viewer.cam_prim_path, cfg.viewer.resolution)
        rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        rgb.attach([render_product])
        font = ImageFont.load_default(size=24)
        fps = round(1.0 / raw.step_dt)
        target_time = float(raw.episode_target_time[env_id])
        speed = float(raw.episode_speed[env_id])
        original_end_step = int(raw.episode_end[env_id])
        task_end_step = args.task_steps or original_end_step
        end_step = original_end_step + args.extension_steps
        action_noise = None
        action_std = None
        action_noise_sha256 = None
        if args.action_mode == "sample":
            if policy.state_dependent_std:
                raise NotImplementedError("Fixed indexed-noise rendering requires state-independent std")
            fixed_noise = generate_indexed_action_noise(total, end_step, 23, args.action_seed)
            action_noise = (fixed_noise if args.preserve_eval_batch else fixed_noise[args.sample_index]).to(args.device)
            action_std = policy.log_std.detach().exp().to(args.device)
            action_noise_sha256 = hashlib.sha256(fixed_noise.numpy().tobytes()).hexdigest()
        if args.extension_steps:
            raw.episode_end[env_id] = end_step
        records = []
        result = None
        try:
            for _ in range(10):
                raw.sim.render()
            print(f"[RENDER] sample={args.sample_index}; target={target_time:.3f}s; end={end_step} steps", flush=True)
            with imageio.get_writer(
                output, fps=fps * args.slowdown, codec="libx264", pixelformat="yuv420p", macro_block_size=2
            ) as writer:
                for step in range(end_step):
                    if not simulation_app.is_running():
                        raise RuntimeError("Simulation stopped before the fixed episode ended")
                    raw.sim.render()
                    elapsed = step * raw.step_dt
                    robot = raw.scene["robot_0"].data
                    origin_w = raw.scene.env_origins[env_id]
                    root = robot.root_pos_w[env_id] - origin_w
                    sweet = robot.body_pos_w[env_id, raw.sweet_id] - origin_w
                    feet = robot.body_pos_w[env_id, raw.foot_body_ids] - origin_w
                    foot_midpoint = feet[:, :2].mean(dim=0)
                    lean = math.degrees(
                        math.acos(float((-robot.projected_gravity_b[env_id, 2]).clamp(-1.0, 1.0)))
                    )
                    root_delta = root[:2] - raw.episode_start_xy[env_id]
                    target_delta = raw.episode_stand[env_id] - raw.episode_start_xy[env_id]
                    signed_progress = float((root_delta * target_delta).sum() / target_delta.norm().clamp_min(1e-6))
                    records.append(
                        {
                            "step": step,
                            "time_s": elapsed,
                            "root_x_m": float(root[0]),
                            "root_y_m": float(root[1]),
                            "root_height_m": float(root[2]),
                            "root_linear_speed_mps": float(robot.root_lin_vel_w[env_id, :2].norm()),
                            "root_angular_speed_radps": float(robot.root_ang_vel_w[env_id].norm()),
                            "stand_error_m": float((root[:2] - raw.command.stand[env_id]).norm()),
                            "signed_target_progress_m": signed_progress,
                            "b_max_m": float(raw.discovery_b_max[env_id]),
                            "max_valid_root_reduction_m": float(raw.discovery_max_valid_root_reduction[env_id]),
                            "foot_midpoint_x_m": float(foot_midpoint[0]),
                            "foot_midpoint_y_m": float(foot_midpoint[1]),
                            "left_foot_x_m": float(feet[0, 0]),
                            "left_foot_y_m": float(feet[0, 1]),
                            "left_foot_z_m": float(feet[0, 2]),
                            "right_foot_x_m": float(feet[1, 0]),
                            "right_foot_y_m": float(feet[1, 1]),
                            "right_foot_z_m": float(feet[1, 2]),
                            "target_distance_m": float(raw.movement_distance[env_id]),
                            "arrived_within_5s": bool(raw.first_arrival_step[env_id] > 0),
                            "hold_streak": int(raw.hold_streak[env_id]),
                            "lean_angle_deg": lean,
                            "racket_x_m": float(sweet[0]),
                            "racket_y_m": float(sweet[1]),
                            "racket_z_m": float(sweet[2]),
                            "command_active": bool(raw.command.active[env_id]),
                            "severe_now": bool(raw._severe_now()[env_id]),
                            "fall_counter": int(raw.fall_count[env_id]),
                        }
                    )
                    if movement:
                        direction_names = ("forward", "backward", "left", "right")
                        direction_index = int(raw.movement_direction[env_id])
                        direction = direction_names[direction_index] if direction_index >= 0 else "stand"
                        lines = [
                            (
                                f"{cfg.stage.upper()} LOCAL NO-BALL | model_{iteration} | sample {args.sample_index}",
                                (255, 255, 255),
                            ),
                            (
                                f"t={elapsed:.2f}s / 6.00s | target swing={target_time:.2f}s | {args.action_mode}",
                                (190, 220, 255),
                            ),
                            (
                                f"stand: {direction} {float(raw.movement_distance[env_id]):.3f}m | "
                                f"progress={signed_progress:.3f}m | remaining={records[-1]['stand_error_m']:.3f}m",
                                (100, 230, 255),
                            ),
                            ("cyan = fixed destination stand and target direction", (100, 230, 255)),
                        ]
                        if bool(raw.episode_active[env_id]):
                            lines.append(
                                (
                                    f"yellow = racket target z={float(raw.episode_center[env_id, 2]):.3f}m | "
                                    f"w={speed:.3f}m/s (NOT a shuttle)",
                                    (255, 220, 100),
                                )
                            )
                        else:
                            lines.append(("movement-only: no racket/swing reward", (220, 220, 220)))
                        if raw.r33_task:
                            lines.append(
                                (
                                    f"discovery b_max={float(raw.discovery_b_max[env_id]):.3f}m | "
                                    f"valid root reduction={float(raw.discovery_max_valid_root_reduction[env_id]):.3f}m",
                                    (160, 255, 160),
                                )
                            )
                    else:
                        lines = [
                            (
                                f"{cfg.stage.upper()} LOCAL NO-BALL | NOT A REAL SERVE | model_{iteration} | sample {args.sample_index}",
                                (255, 255, 255),
                            ),
                            (
                                f"t={elapsed:.2f}s / target={target_time:.2f}s | action mode={args.action_mode}",
                                (190, 220, 255),
                            ),
                            (
                                f"target w={speed:.3f}m/s | racket-center z={float(raw.episode_center[env_id, 2]):.3f}m"
                                " | official serve ball z=0.90m",
                                (255, 220, 100),
                            ),
                            ("yellow = racket-center target (NOT a shuttle)", (255, 220, 100)),
                        ]
                    if bool(raw.completion_paid[env_id]):
                        errors = {name: float(raw.target_errors[name][env_id]) for name in ERROR_NAMES}
                        lines.extend(
                            [
                                (
                                    f"target error: normal p={100 * errors['normal_position_m']:.2f}cm | "
                                    f"normal v={errors['normal_velocity_mps']:.3f}m/s",
                                    (255, 255, 255),
                                ),
                                (
                                    f"plane={errors['plane_angle_deg']:.2f}deg | joint={bool(raw.raw_joint[env_id])}",
                                    (160, 255, 160) if bool(raw.raw_joint[env_id]) else (255, 160, 150),
                                ),
                            ]
                        )
                    else:
                        lines.append(
                            ("Actual physical execution; target marker does not move the robot", (220, 220, 220))
                        )
                    if step >= task_end_step:
                        phase = f"EXTENDED DIAGNOSTIC (beyond {task_end_step * raw.step_dt:.0f}s gate)"
                    elif movement:
                        if bool(raw.episode_active[env_id]) and elapsed >= target_time + 0.05:
                            phase = "post-swing braking / final hold"
                        elif bool(raw.episode_active[env_id]):
                            phase = "move to stand + timed swing"
                        else:
                            phase = "move to stand / final hold"
                    elif elapsed >= target_time:
                        phase = "recovery"
                    else:
                        phase = "swing"
                    lines.extend(
                        [
                            (
                                f"{phase} | root h={float(root[2]):.3f}m | lean={lean:.1f}deg | "
                                f"fall counter={int(raw.fall_count[env_id])}",
                                (255, 190, 170) if bool(raw._severe_now()[env_id]) else (200, 230, 255),
                            ),
                            (
                                f"hold streak={int(raw.hold_streak[env_id])}/50 | "
                                f"root v={float(robot.root_lin_vel_w[env_id, :2].norm()):.3f}m/s | "
                                f"omega={float(robot.root_ang_vel_w[env_id].norm()):.3f}rad/s",
                                (180, 255, 190) if int(raw.hold_streak[env_id]) >= 50 else (220, 230, 255),
                            ),
                        ]
                    )
                    writer.append_data(annotate(rgb.get_data()[:, :, :3], lines, font))
                    frames += 1
                    with torch.inference_mode():
                        action = model(obs["player_0"])
                        if action_noise is not None:
                            epsilon = action_noise[:, step] if args.preserve_eval_batch else action_noise[step]
                            action = action + action_std * epsilon
                    obs, _ = env.step(action)
                    if bool(raw.end_mask[env_id]):
                        result = {
                            "joint": bool(raw.end_joint[env_id]),
                            "target_swing": bool(raw.end_target_swing[env_id]),
                            "strict_target_swing": bool(raw.end_strict_target_swing[env_id]),
                            "arrival": bool(raw.end_arrival[env_id]),
                            "arrival_time_s": float(raw.end_arrival_time_s[env_id]),
                            "at_target": bool(raw.end_at_target[env_id]),
                            "root_displacement_m": float(raw.end_root_displacement[env_id]),
                            "signed_target_progress_m": float(raw.end_signed_target_progress[env_id]),
                            "b_max_m": float(raw.end_discovery_b_max[env_id]),
                            "max_valid_root_reduction_m": float(raw.end_discovery_max_valid_root_reduction[env_id]),
                            "first_b01_step": int(raw.end_discovery_first_b01_step[env_id]),
                            "first_b02_step": int(raw.end_discovery_first_b02_step[env_id]),
                            "min_stand_distance_m": float(raw.end_min_stand_distance[env_id]),
                            "target_distance_m": float(raw.end_target_distance[env_id]),
                            "hold": bool(raw.end_hold[env_id]),
                            "full_success": bool(raw.end_full_success[env_id]),
                            "hold_streak": int(raw.end_hold_streak[env_id]),
                            "severe_fall": bool(raw.end_fall[env_id]),
                            "completion_count": int(raw.end_completion_count[env_id]),
                            "steps": int(raw.end_steps[env_id]),
                            "errors": {name: float(raw.end_errors[name][env_id]) for name in ERROR_NAMES},
                        }
                        break
            if result is None:
                raise RuntimeError("Episode did not terminate within its fixed duration")
        finally:
            rgb.detach()
            render_product.destroy()
        with trajectory_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        first = records[0]
        last = records[-1]

        def root_distance(record):
            return math.hypot(record["root_x_m"] - first["root_x_m"], record["root_y_m"] - first["root_y_m"])

        def point_distance(a, b, prefix):
            return math.sqrt(sum((b[f"{prefix}_{axis}_m"] - a[f"{prefix}_{axis}_m"]) ** 2 for axis in "xyz"))

        motion = {
            "target_distance_m": float(raw.end_target_distance[env_id]),
            "signed_target_progress_m": float(raw.end_signed_target_progress[env_id]),
            "final_stand_distance_m": last["stand_error_m"],
            "min_stand_distance_m": min(record["stand_error_m"] for record in records),
            "root_xy_net_displacement_m": root_distance(last),
            "root_xy_max_displacement_m": max(root_distance(record) for record in records),
            "root_xy_path_length_m": sum(
                math.hypot(b["root_x_m"] - a["root_x_m"], b["root_y_m"] - a["root_y_m"])
                for a, b in zip(records, records[1:], strict=False)
            ),
            "racket_path_length_m": sum(
                point_distance(a, b, "racket") for a, b in zip(records, records[1:], strict=False)
            ),
            "racket_net_displacement_m": point_distance(first, last, "racket"),
            "racket_axis_range_m": {
                axis: max(record[f"racket_{axis}_m"] for record in records)
                - min(record[f"racket_{axis}_m"] for record in records)
                for axis in "xyz"
            },
            "min_root_height_m": min(record["root_height_m"] for record in records),
            "max_lean_angle_deg": max(record["lean_angle_deg"] for record in records),
            "severe_step_Count": sum(record["severe_now"] for record in records),
        }
        metadata = {
            "checkpoint": str(checkpoint),
            "checkpoint_iteration": iteration,
            "eval_set": str(eval_set),
            "eval_set_sha256": hashlib.sha256(eval_set.read_bytes()).hexdigest(),
            "reward_design": cfg.reward_design,
            "eval_set_reward_design": payload.get("reward_design", "legacy"),
            "sample_index": args.sample_index,
            "preserve_eval_batch": args.preserve_eval_batch,
            "physics_num_envs": total if args.preserve_eval_batch else 1,
            "target_env_id": env_id,
            "action_mode": args.action_mode,
            "deterministic_actor_mean": args.action_mode == "mean",
            "action_sampling_seed": args.action_seed if args.action_mode == "sample" else None,
            "action_noise_sha256": action_noise_sha256,
            "action_sampling_method": (
                "mean + std * fixed_epsilon[sample,step,joint]" if args.action_mode == "sample" else "actor mean"
            ),
            "normalization_frozen": True,
            "target_time_s": target_time,
            "normal_speed_mps": speed,
            "target_center": target if bool(raw.end_active[env_id]) else None,
            "target_normal": normal if bool(raw.end_active[env_id]) else None,
            "stand_target": stand_target,
            "original_episode_end_step": original_end_step,
            "complete_task_boundary_step": task_end_step,
            "requested_end_step": end_step,
            "extension_steps": args.extension_steps,
            "extended_diagnostic_not_promotion_gate": end_step > task_end_step,
            "frames": frames,
            "simulation_seconds": frames / fps,
            "simulation_fps": fps,
            "playback_fps": fps * args.slowdown,
            "motion": motion,
            "result": result,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"[RENDER] saved {frames} actual frames: {output}", flush=True)
        print(f"[RENDER] result={json.dumps(result)}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
