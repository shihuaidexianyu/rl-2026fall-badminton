"""真实风险检查：外部关节顺序、四元数/时基、脚滑候选与穿地不能静默导入。"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))
SPEC = importlib.util.spec_from_file_location("footwork_reference", CODE / "footwork_reference.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_import_reorders_joints_aligns_heading_and_keeps_ground_height(tmp_path):
    names = list(reversed(MODULE.JOINT_NAMES))
    qpos = np.zeros((11, 30))
    qvel = np.zeros((11, 29))
    qpos[:, :3] = np.array([3., 4., .67])+np.arange(11)[:, None]*[0., .01, 0.]
    qpos[:, 3:7] = [np.sqrt(.5), 0., 0., np.sqrt(.5)]
    qpos[:, 7:] = np.arange(23)
    file = tmp_path/"source.npz"
    np.savez(file, qpos=qpos, qvel=qvel, frequency=500., joint_names=["root", *names])
    result = MODULE.load_source(file)
    np.testing.assert_allclose(result["joint_pos"][0], np.arange(23)[::-1])
    np.testing.assert_allclose(result["root_position"][:, 2], .67)
    np.testing.assert_allclose(result["root_position"][-1], [.1, 0., .67], atol=1e-10)
    np.testing.assert_allclose(result["root_quaternion"][0], [1., 0., 0., 0.], atol=1e-10)
    assert result["time"][-1] == .02


def test_metadata_missing_is_rejected_instead_of_guessing_other_file_order(tmp_path):
    file = tmp_path/"source.npz"
    np.savez(file, qpos=np.zeros((4, 30)), qvel=np.zeros((4, 29)))
    with pytest.raises(ValueError, match="缺少"):
        MODULE.load_source(file)


def test_resample_does_not_slow_500hz_data_and_preserves_rotation_continuity():
    time = np.arange(51)/500
    quaternion = np.tile([1., 0., 0., 0.], (51, 1))
    quaternion[25:] *= -1
    data = {"time": time, "frequency": 500., "joint_pos": time[:, None]*np.ones((1, 23))*2,
            "root_position": time[:, None]*np.array([[.4, 0., 0.]]), "root_quaternion": quaternion,
            "joint_vel_recorded": np.full((51, 23), 2.),
            "root_linear_velocity_recorded": np.tile([.4, 0., 0.], (51, 1))}
    result = MODULE.resample(data)
    np.testing.assert_allclose(result["time"], np.arange(6)/50)
    np.testing.assert_allclose(result["joint_vel"], 2., atol=1e-10)
    np.testing.assert_allclose(result["root_linear_velocity"][:, 0], .4, atol=1e-10)
    assert result["time"][-1] == .1


def test_geometric_contact_proxy_detects_sliding_and_penetration_without_claiming_forces():
    times = np.arange(11)*.02
    corners = np.zeros((11, 2, 8, 3))
    corners[:, 0, :, 0] = times[:, None]*.5
    report, *_ = MODULE.geometry_metrics(corners, times)
    assert report["penetration_frame_fraction"] == 0
    assert report["slip_proxy_fraction_given_near_ground"] == .5
    corners[:, 1, :, 2] = -.03
    report, *_ = MODULE.geometry_metrics(corners, times)
    assert report["penetration_frame_fraction"] == 1
    assert "未计算接触力" in report["meaning"]


def test_physics_probe_trim_and_slowdown_are_explicit_and_tail_is_separate(tmp_path):
    from diagnose_footwork_reference import prepare

    times = np.arange(51)/500
    qpos = np.zeros((51, 30))
    qpos[:, 0] = .4*times
    qpos[:, 2], qpos[:, 3] = .67, 1.
    qpos[:, 7:] = 2*times[:, None]
    qvel = np.zeros((51, 29))
    qvel[:, 0], qvel[:, 6:] = .4, 2.
    file = tmp_path/"source.npz"
    np.savez(file, qpos=qpos, qvel=qvel, joint_names=["root", *MODULE.JOINT_NAMES], frequency=500.)
    result = prepare(file, trim=.02, time_scale=2., hold=.04)
    np.testing.assert_allclose(result["joint_pos"][0], .04)
    np.testing.assert_allclose(result["joint_vel"][:5], 1.)
    assert result["time"][-1] == .2
    assert result["motion_frames"] == 9
    assert result["time_scale"] == 2.
    np.testing.assert_allclose(result["joint_vel"][-1], 0.)


def test_static_screen_rejects_joint_limit_violation_even_when_not_moving():
    from motion_reference import default_pose

    q = np.tile(default_pose().numpy(), (5, 1))
    q[:, MODULE.JOINT_NAMES.index("Right_Shoulder_Roll")] = 2.
    source = {"source": "synthetic_test", "time": np.arange(5)/50, "frequency": 50.,
              "joint_pos": q, "joint_vel_recorded": np.zeros((5, 23)),
              "root_position": np.tile([0., 0., .7], (5, 1)),
              "root_quaternion": np.tile([1., 0., 0., 0.], (5, 1)),
              "quaternion_order": "wxyz", "alignment_yaw_rad": 0.}
    report, _ = MODULE.analyze(source)
    assert report["joint_limit_bad_frames"] == 5
    assert any("硬限位" in reason for reason in report["screening_reasons"])
    assert report["status"] == "needs_repair_before_physics_tracking"
