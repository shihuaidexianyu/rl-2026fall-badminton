"""Playback must preserve unsuccessful attempts before the simulator resets state."""

from types import SimpleNamespace

import torch
from badmintonlab_game.gait_playback import GaitPlaybackRecorder


def test_terminal_measurements_are_recorded_before_reset_with_all_failure_reasons():
    calls = []
    env = SimpleNamespace(
        episode_length_buf=torch.tensor([65, 24, 0]), frame=torch.tensor([65, 24, 0]),
        start_frame=torch.zeros(3, dtype=torch.long), last_frame=65, step_dt=.02,
        scene=SimpleNamespace(env_origins=torch.zeros(3, 3)),
        robot=SimpleNamespace(data=SimpleNamespace(
            root_pos_w=torch.tensor([[0., 0., .65], [0., 0., .3], [0., 0., .65]]),
            projected_gravity_b=torch.tensor([[0., 0., -1.], [0., 0., -.5], [0., 0., -1.]]))),
        error_sum={"joint": torch.tensor([.013, .0048, 0.])},
    )
    env.errors = lambda: {"joint": torch.tensor([.01, .81, 0.]), "root": torch.tensor([.01, 1., 0.])}

    def original_reset(ids):
        calls.append(ids.tolist())
        env.frame[ids] = 0
        env.error_sum["joint"][ids] = 0

    env._reset_idx = original_reset
    recorder = GaitPlaybackRecorder(env)
    env._reset_idx(torch.tensor([0, 1, 2]))
    assert calls == [[0, 1, 2]]
    assert len(recorder.records) == 2
    good, bad = recorder.records
    assert good["reached_reference_end"] and not good["failed"]
    assert good["end_frame"] == 65 and good["rmse"]["joint"] > .099
    assert bad["failed"] and not bad["reached_reference_end"]
    assert bad["failure_reasons"] == ["root_height", "tilt", "root_tracking_error", "joint_tracking_error"]
    assert env.frame.tolist() == [0, 0, 0]
