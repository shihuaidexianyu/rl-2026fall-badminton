"""Prepare named T1 motion data for feedback tracking, without an old policy.

python -m badmintonlab_game.gait_reference --source /abs/sai_t1_jogging.npz --output /abs/reference.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation, Slerp

from .footwork_reference import finite_difference, load_source
from .motion_reference import JOINT_NAMES, RacketKinematics
from .sampling import StandingKinematics


def fit_root_xy(original, feet_offset, contact, source_weight=.005, smooth_weight=.03):
    """Fit translation to stationary support feet; retain a weak source-velocity prior.

    Contact is a geometric hypothesis, not measured force. Joint angles and root
    orientation are unchanged. The fit can leave residual slip with double support.
    """
    count = len(original)
    difference = np.diff(np.eye(count), axis=0)
    rows, targets = [difference * np.sqrt(source_weight)], [np.diff(original, axis=0)*np.sqrt(source_weight)]
    for foot in range(2):
        weight = np.sqrt(np.minimum(contact[:-1, foot], contact[1:, foot]))
        rows.append(difference * weight[:, None])
        targets.append(-np.diff(feet_offset[:, foot, :2], axis=0)*weight[:, None])
    rows.append(np.diff(np.eye(count), n=2, axis=0)*np.sqrt(smooth_weight))
    targets.append(np.zeros((count-2, 2)))
    anchor = np.zeros((1, count))
    anchor[0, 0] = 10.
    rows.append(anchor)
    targets.append(original[:1]*10.)
    return np.linalg.lstsq(np.concatenate(rows), np.concatenate(targets), rcond=None)[0]


def support_hypothesis(bottom, hysteresis=.002):
    """Choose the lowest primary support foot with 2 mm hysteresis to avoid chatter."""
    stance = np.empty(len(bottom), dtype=int)
    stance[0] = bottom[0].argmin()
    for index in range(1, len(bottom)):
        previous = stance[index-1]
        other = 1-previous
        stance[index] = other if bottom[index, other]+hysteresis < bottom[index, previous] else previous
    return np.eye(2)[stance]


def prepare_reference(path, trim=.08, time_scale=1.):
    """Retain source gait timing/angles, anti-alias, and adapt root translation to local feet."""
    if trim < 0 or time_scale < 1 or not np.isfinite([trim, time_scale]).all():
        raise ValueError("trim must be nonnegative and time_scale finite and >=1")
    source = load_source(Path(path))
    start = int(np.ceil(trim*source["frequency"]-1e-8))
    if start >= len(source["time"])-20:
        raise ValueError("Crop leaves insufficient source motion")
    source_time = (source["time"][start:]-source["time"][start])*time_scale
    if len(source_time) < 20 or source_time[-1] < .4:
        raise ValueError("At least 0.4 s of named, timed source motion is required")
    dt = .02
    times = np.arange(int(np.floor(source_time[-1]/dt))+1)*dt
    source_hz = source["frequency"]/time_scale
    cutoff = min(10., source_hz*.4)
    sos = butter(4, cutoff, fs=source_hz, output="sos")
    q_filtered = sosfiltfilt(sos, source["joint_pos"][start:], axis=0)
    joints = CubicSpline(source_time, q_filtered, axis=0)(times)
    limits = RacketKinematics()
    lower, upper = limits.lower.numpy(), limits.upper.numpy()
    excess = np.maximum(lower-joints, joints-upper).clip(0)
    if excess.max() > .01:
        raise ValueError(f"Filtered source exceeds local joint limits by {excess.max():.5f} rad")
    joints = np.clip(joints, lower, upper)
    rotations = Slerp(source_time, Rotation.from_quat(source["root_quaternion"][start:, [1, 2, 3, 0]]))(times)
    original = CubicSpline(source_time, source["root_position"][start:], axis=0)(times)
    original[:, :2] -= original[0, :2]
    kin = StandingKinematics(list(JOINT_NAMES), "cpu")
    q = torch.tensor(joints, dtype=torch.float32)
    matrix = torch.tensor(rotations.as_matrix(), dtype=torch.float32)
    corners = kin.foot_corners(q, matrix).numpy()
    bottom = corners[..., 2].min(-1)
    contact_weight = support_hypothesis(bottom)
    positions = original.copy()
    positions[:, :2] = fit_root_xy(original[:, :2], corners.mean(2), contact_weight)
    positions[:, 2] = .002-bottom.min(-1)
    feet_local = kin.foot_corners(q, torch.eye(3).expand(len(q), 3, 3)).mean(2).numpy()
    feet_world = corners.mean(2)+positions[:, None]
    foot_velocity = finite_difference(feet_world, dt)
    contacts = contact_weight > .5
    angular_velocity = np.zeros((len(q), 3))
    angular_velocity[:-1] = (rotations[1:]*rotations[:-1].inv()).as_rotvec()/dt
    angular_velocity[-1] = angular_velocity[-2]
    slip = np.linalg.norm(foot_velocity[..., :2], axis=-1)
    report = {
        "source": source["source"], "source_frequency_hz": source["frequency"], "trim_source_s": trim,
        "time_scale": time_scale, "control_dt_s": dt, "frames": len(q), "duration_s": float(times[-1]),
        "joint_names": list(JOINT_NAMES), "quaternion_order": "wxyz",
        "root_is": "MuJoCo free-joint pose / local URDF Trunk; not the Waist child link",
        "modifications": ["trim startup", "10 Hz low-pass before 50 Hz sampling",
                          "retain joint motion and root orientation; no old-policy labels",
                          "fit root XY to local geometric support feet, with weak source velocity prior",
                          "reference root Z places lowest local collision corner 2 mm above ground"],
        "joint_limit_clip_max_rad": float(excess.max()),
        "root_z_change_min_max_m": [float((positions[:, 2]-original[:, 2]).min()),
                                    float((positions[:, 2]-original[:, 2]).max())],
        "source_root_net_xy_m": (original[-1, :2]-original[0, :2]).tolist(),
        "adapted_root_net_xy_m": (positions[-1, :2]-positions[0, :2]).tolist(),
        "contact_proxy_slip_mean_m_s": float(slip[contacts].mean()),
        "contact_proxy_slip_p90_m_s": float(np.quantile(slip[contacts], .9)),
        "primary_support_switches": int(np.count_nonzero(np.diff(contact_weight.argmax(-1)))),
        "contact_note": "Lowest primary support foot, 2 mm hysteresis; no source contact forces or flight phase labels.",
        "status": "adapted_reference_for_learning_not_validated_expert",
        "physical_execution_validated": False,
        "loop": False, "old_policy_used": False,
    }
    arrays = {"joint_pos": joints, "joint_vel": finite_difference(joints, dt), "root_pos": positions,
              "root_quat": rotations.as_quat()[:, [3, 0, 1, 2]], "root_vel": finite_difference(positions, dt),
              "root_ang_vel": angular_velocity, "feet_local": feet_local, "feet_world": feet_world,
              "contacts": contacts.astype(float)}
    return {**{k: torch.tensor(v.copy(), dtype=torch.float32) for k, v in arrays.items()}, "metadata": report}


def load_reference(path, device):
    data = torch.load(path, map_location=device, weights_only=False)
    meta = data["metadata"]
    if meta["joint_names"] != list(JOINT_NAMES) or meta["control_dt_s"] != .02 or meta["loop"]:
        raise ValueError("Reference names, dt or finite-clip semantics mismatch")
    expected = {"joint_pos": 23, "joint_vel": 23, "root_pos": 3, "root_quat": 4,
                "root_vel": 3, "root_ang_vel": 3, "feet_local": 6, "feet_world": 6, "contacts": 2}
    for key, width in expected.items():
        value = data[key]
        if value.shape[0] != meta["frames"] or value[0].numel() != width or not torch.isfinite(value).all():
            raise ValueError(f"Malformed reference field {key}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trim", type=float, default=.08)
    parser.add_argument("--time_scale", type=float, default=1.)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError("Use a new reference path to preserve existing results")
    data = prepare_reference(args.source, args.trim, args.time_scale)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.output)
    args.output.with_suffix(".json").write_text(json.dumps(data["metadata"], ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(data["metadata"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
