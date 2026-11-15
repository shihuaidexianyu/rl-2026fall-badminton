"""人工参考必须包含非零穿越速度、物理索引和可检查的限位；不启动仿真。"""

import importlib.util
from pathlib import Path

import pytest
import torch

SPEC = importlib.util.spec_from_file_location(
    "manual_motion_reference", Path(__file__).resolve().parents[1] / "code/motion_reference.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_hermite_preserves_nonzero_crossing_velocity_and_stops_at_ends():
    knots = torch.tensor((0., 1., 2.))
    values = torch.tensor(((0.,), (1.,), (2.,)))
    velocities = torch.tensor(((0.,), (1.5,), (0.,)))
    q, dq = MODULE.hermite(knots, knots, values, velocities)
    torch.testing.assert_close(q, values)
    torch.testing.assert_close(dq, velocities)
    # 两侧导数在穿越时刻连续，避免把关键帧插值写成处处停顿的轨迹。
    _, close_dq = MODULE.hermite(torch.tensor((.9999, 1.0001)), knots, values, velocities)
    torch.testing.assert_close(close_dq, torch.full((2, 1), 1.5), atol=1e-3, rtol=0)


def test_urdf_kinematics_has_correct_default_sweet_and_differentiable_velocity():
    model = MODULE.RacketKinematics()
    q = MODULE.default_pose()
    position, normal = model.forward(q)
    torch.testing.assert_close(position, torch.tensor((.544865, -.299923, -.418112)), atol=2e-5, rtol=0)
    torch.testing.assert_close(normal.norm(), torch.tensor(1.))
    jac = torch.autograd.functional.jacobian(lambda value: model.forward(value)[0], q)
    perturbation = torch.linspace(-.1, .1, 23)
    epsilon = 1e-3
    finite_difference = (model.forward(q+epsilon*perturbation)[0]-model.forward(q-epsilon*perturbation)[0])/(2*epsilon)
    torch.testing.assert_close(jac@perturbation, finite_difference, atol=1e-4, rtol=0)
    # 腰不在 Trunk 到右臂的链中，不能假设转腰直接改变固定根坐标下的拍面。
    torch.testing.assert_close(jac[:, MODULE.JOINT_NAMES.index("Waist")], torch.zeros(3))


def test_reference_crosses_target_with_requested_velocity_and_recovers_without_clipping():
    reference = MODULE.make_reference(hit_time=1.2, normal_speed=.6)
    assert reference["status"] == "unvalidated" and reference["ball_task"] is False
    assert reference["joint_pos"].shape == reference["joint_vel"].shape == (136, 23)
    torch.testing.assert_close(reference["joint_pos"][[0, -1]], MODULE.default_pose()[None].expand(2, -1))
    torch.testing.assert_close(reference["joint_vel"][[0, -1]], torch.zeros(2, 23))
    model = MODULE.RacketKinematics()
    q = reference["joint_pos"][60]
    position, normal = model.forward(q)
    torch.testing.assert_close(position, reference["target_position_root"])
    jac = torch.autograd.functional.jacobian(lambda value: model.forward(value)[0], q)
    velocity = jac @ reference["joint_vel"][60]
    projected = (velocity*reference["target_normal_root"]).sum()
    torch.testing.assert_close(projected, torch.tensor(.6), atol=1e-5, rtol=0)
    assert torch.all(reference["joint_pos"] >= model.lower)
    assert torch.all(reference["joint_pos"] <= model.upper)


def test_unsafe_or_invalid_reference_is_rejected_instead_of_becoming_training_data():
    with pytest.raises(ValueError, match="至少"):
        MODULE.make_reference(hit_time=.2)
    with pytest.raises(ValueError, match="超出硬限位"):
        MODULE.make_reference(normal_speed=20.)
    with pytest.raises(ValueError, match="关键帧"):
        MODULE.hermite(torch.tensor((0.,)), torch.tensor((0., 0.)), torch.zeros(2, 1), torch.zeros(2, 1))


def test_feedback_pose_tracking_reduces_error_and_preserves_other_joints():
    model = MODULE.RacketKinematics()
    q = MODULE.make_reference()["keyframe_pos"][2][None]
    changed = q.clone()
    changed[:, [2, 6, 10, 14]] += torch.tensor((.08, -.06, .1, .04))
    target_p, target_n = model.forward(changed)
    result = MODULE.track_pose(model, q, target_p, target_n)
    actual_p, actual_n = model.forward(result)
    assert (actual_p-target_p).norm() < .003
    assert (actual_n-target_n).norm() < .02
    other = [j for j in range(23) if MODULE.JOINT_NAMES[j] not in MODULE.ARM_NAMES]
    torch.testing.assert_close(result[:, other], q[:, other])


def test_demonstrations_require_motion_joint_accuracy_and_recovery_without_falls():
    position = torch.tensor((.01, .01, .1, .01, .01, .01, float("nan")))
    angle = torch.tensor((5., 5., 5., 30., 5., 5., 5.))
    speed = torch.tensor((.6, 0., .6, .6, .6, .6, .6))
    recovered = torch.tensor((True, True, True, True, False, True, True))
    fell = torch.tensor((False, False, False, False, False, True, False))
    accepted = MODULE.dry_swing_acceptance(position, angle, speed, .6, recovered, fell)
    assert accepted.tolist() == [True, False, False, False, False, False, False]
