"""New-data imitation: timebase, support fitting, provenance and corrupt-reference rejection."""

import importlib

import numpy as np
import pytest
import torch

GAIT = importlib.import_module("badmintonlab_game.gait_reference")
MOTION = importlib.import_module("badmintonlab_game.motion_reference")


def source_file(tmp_path):
    time = np.arange(401)/500
    names = list(reversed(MOTION.JOINT_NAMES))
    q = np.tile(MOTION.default_pose().numpy(), (len(time), 1))
    q[:, MOTION.JOINT_NAMES.index("Left_Knee_Pitch")] += .04*np.sin(2*np.pi*time)
    order = [MOTION.JOINT_NAMES.index(name) for name in names]
    qpos = np.zeros((len(time), 30))
    qpos[:, 2:4] = [.68, 1.]
    qpos[:, 7:] = q[:, order]
    qvel = np.zeros((len(time), 29))
    path = tmp_path/"named_new_motion.npz"
    np.savez(path, qpos=qpos, qvel=qvel, joint_names=["root", *names], frequency=500.)
    return path


def test_reference_uses_named_new_data_and_explicit_timebase(tmp_path):
    path = source_file(tmp_path)
    original = path.read_bytes()
    ref = GAIT.prepare_reference(path, trim=.08, time_scale=1.)
    meta = ref["metadata"]
    assert meta["source"] == str(path.resolve())
    assert meta["joint_names"] == list(MOTION.JOINT_NAMES)
    assert not meta["loop"] and not meta["old_policy_used"]
    assert meta["duration_s"] == pytest.approx(.72)
    assert ref["joint_pos"].shape == (37, 23)
    assert meta["physical_execution_validated"] is False
    assert path.read_bytes() == original
    # The asymmetric source knee remains on the named left side after reordered import.
    left = MOTION.JOINT_NAMES.index("Left_Knee_Pitch")
    right = MOTION.JOINT_NAMES.index("Right_Knee_Pitch")
    assert (ref["joint_pos"][:, left]-ref["joint_pos"][:, right]).abs().max() > .02


def test_reference_height_matches_real_local_foot_geometry(tmp_path):
    ref = GAIT.prepare_reference(source_file(tmp_path))
    from badmintonlab_game.sampling import StandingKinematics

    kin = StandingKinematics(list(MOTION.JOINT_NAMES), "cpu")
    identity = torch.eye(3).expand(len(ref["joint_pos"]), 3, 3)
    corners = kin.foot_corners(ref["joint_pos"], identity)
    bottom = corners[..., 2].amin((1, 2))+ref["root_pos"][:, 2]
    torch.testing.assert_close(bottom, torch.full_like(bottom, .002), atol=1e-6, rtol=0)


def test_support_fit_recovers_stationary_stance_from_sliding_source_root():
    time = np.arange(31)*.02
    foot_offset = np.zeros((len(time), 2, 3))
    foot_offset[:, 0, 0] = -.5*time
    contact = np.tile([1., 0.], (len(time), 1))
    xy = GAIT.fit_root_xy(np.zeros((len(time), 2)), foot_offset, contact)
    velocity = np.diff(xy+foot_offset[:, 0, :2], axis=0)/.02
    assert np.linalg.norm(velocity, axis=-1).mean() < .01
    assert xy[-1, 0] > .29


def test_support_hysteresis_prevents_foot_switch_chatter():
    heights = np.array([[0., .001], [.001, 0.], [0., .001], [.004, 0.]])
    assert GAIT.support_hypothesis(heights).argmax(-1).tolist() == [0, 0, 0, 1]


def test_load_rejects_nan_and_mismatched_joint_names(tmp_path):
    ref = GAIT.prepare_reference(source_file(tmp_path))
    path = tmp_path/"reference.pt"
    torch.save(ref, path)
    assert GAIT.load_reference(path, "cpu")["joint_pos"].shape[-1] == 23
    ref["root_vel"][0, 0] = float("nan")
    torch.save(ref, path)
    with pytest.raises(ValueError, match="root_vel"):
        GAIT.load_reference(path, "cpu")
    ref["metadata"]["joint_names"] = ["wrong"]
    torch.save(ref, path)
    with pytest.raises(ValueError, match="names"):
        GAIT.load_reference(path, "cpu")


def test_invalid_crop_and_short_motion_do_not_silently_train(tmp_path):
    path = source_file(tmp_path)
    with pytest.raises(ValueError):
        GAIT.prepare_reference(path, trim=-1)
    with pytest.raises(ValueError):
        GAIT.prepare_reference(path, trim=.7)
    with pytest.raises(ValueError):
        GAIT.prepare_reference(path, time_scale=.5)
