"""Pure-Torch tests for the official stateful Stage 4 policy wrapper."""

import copy
import math
import subprocess
import sys

import torch
from badmintonlab_game.be2e import ball_preview_op as BPO
from badmintonlab_game.be2e import ball_state as BS
from badmintonlab_game.be2e import ball_triton as BT
from badmintonlab_game.be2e import obs_layout as OL
from badmintonlab_game.be2e import tactical as TAC
from badmintonlab_game.be2e.stage4_policy import (
    OFFICIAL_T1_JOINT_NAMES,
    RAW_OBS_DIM,
    Stage4HierarchicalPolicy,
    _quat_rotate_x,
)
from badmintonlab_game.skill.contract import world_to_heading, wrap_to_pi, yaw_from_quat
from badmintonlab_game.skill.kinematics import T1Kinematics
from torch import nn


class PreviewOnly(nn.Module):
    def forward(self, pos: torch.Tensor, vel: torch.Tensor) -> dict[str, torch.Tensor]:
        return BPO.preview_ball_trajectory_op(pos, vel)


class CaptureActor(nn.Module):
    def __init__(self, output: torch.Tensor):
        super().__init__()
        self.register_buffer("output", output)
        self.register_buffer("last_obs", torch.zeros(0, output.numel()))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        self.last_obs = obs
        return self.output.unsqueeze(0).expand(obs.shape[0], -1)


def _policy(high_action=None) -> Stage4HierarchicalPolicy:
    torch.manual_seed(7)
    low = nn.Sequential(nn.Linear(OL.ACTOR_DIM, 23))
    with torch.no_grad():
        low[0].weight.mul_(0.02)
        low[0].bias.mul_(0.02)
    if high_action is None:
        high = nn.Sequential(nn.Linear(OL.HL_DIM, 6))
        with torch.no_grad():
            high[0].weight.mul_(0.01)
            high[0].bias.mul_(0.01)
    else:
        high = CaptureActor(torch.tensor(high_action, dtype=torch.float32))
    return Stage4HierarchicalPolicy(
        low,
        high,
        default_q=torch.linspace(-0.2, 0.2, 23),
        official_scale=torch.linspace(0.3, 0.8, 23),
        target_lower=torch.full((23,), -1.5),
        target_upper=torch.full((23,), 1.5),
    )


def _yaw_quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def _raw(batch_size: int = 1, *, reset: bool = True, side: float = 0.0) -> torch.Tensor:
    raw = torch.zeros(batch_size, RAW_OBS_DIM)
    raw[:, 0] = side
    raw[:, 1:4] = torch.tensor([-3.0, 0.2, 0.65])
    raw[:, 4:7] = torch.tensor([0.4, -0.2, 0.0])
    raw[:, 7:11] = torch.tensor(_yaw_quat(0.3))
    raw[:, 11:14] = torch.tensor([0.0, 0.0, -1.0])
    raw[:, 14:17] = torch.tensor([0.1, -0.1, 0.2])
    raw[:, 17:40] = torch.linspace(-0.1, 0.1, 23)
    raw[:, 40:63] = torch.linspace(-0.5, 0.5, 23)
    raw[:, 63:86] = torch.linspace(0.2, -0.2, 23)
    raw[:, 86:89] = torch.tensor([-2.7, -0.3, 1.1])
    raw[:, 89:92] = torch.tensor([1.0, 0.4, 2.0])
    raw[:, 92:96] = torch.tensor(_yaw_quat(0.3))
    raw[:, 96:99] = torch.tensor([3.0, -0.4, 0.65])
    raw[:, 99:102] = torch.tensor([-0.2, 0.1, 0.0])
    raw[:, 102:106] = torch.tensor(_yaw_quat(math.pi - 0.2))
    raw[:, 106:109] = torch.tensor([0.0, 0.0, -1.0])
    raw[:, 109:112] = torch.tensor([-1.5, 0.3, 1.4])
    raw[:, 112:115] = torch.tensor([-2.0, 0.2, -1.0])
    raw[:, 115] = float(reset)
    return raw


def _mirror(raw: torch.Tensor) -> torch.Tensor:
    mirrored = raw.clone()
    mirrored[:, 0] = 1.0
    for start in (1, 4, 86, 89, 96, 99, 109, 112):
        mirrored[:, start : start + 2] = -mirrored[:, start : start + 2]
    for start, yaw in ((7, 0.3), (92, 0.3), (102, math.pi - 0.2)):
        mirrored[:, start : start + 4] = torch.tensor(_yaw_quat(yaw + math.pi))
    return mirrored


def test_official_joint_order_is_physx_contract_not_urdf_traversal():
    assert list(OFFICIAL_T1_JOINT_NAMES) == [
        "AAHead_yaw",
        "Left_Shoulder_Pitch",
        "Right_Shoulder_Pitch",
        "Waist",
        "Head_pitch",
        "Left_Shoulder_Roll",
        "Right_Shoulder_Roll",
        "Left_Hip_Pitch",
        "Right_Hip_Pitch",
        "Left_Elbow_Pitch",
        "Right_Elbow_Pitch",
        "Left_Hip_Roll",
        "Right_Hip_Roll",
        "Left_Elbow_Yaw",
        "Right_Elbow_Yaw",
        "Left_Hip_Yaw",
        "Right_Hip_Yaw",
        "Left_Knee_Pitch",
        "Right_Knee_Pitch",
        "Left_Ankle_Pitch",
        "Right_Ankle_Pitch",
        "Left_Ankle_Roll",
        "Right_Ankle_Roll",
    ]
    urdf_order = list(T1Kinematics().revolute)
    assert len(OFFICIAL_T1_JOINT_NAMES) == 23
    assert set(OFFICIAL_T1_JOINT_NAMES) == set(urdf_order)
    assert list(OFFICIAL_T1_JOINT_NAMES) != urdf_order


def test_export_preview_matches_reference_and_torchscript_for_boundary_cases():
    generator = torch.Generator().manual_seed(19)
    pos = torch.empty((64, 3))
    pos[:, 0].uniform_(-8.0, 8.0, generator=generator)
    pos[:, 1].uniform_(-4.0, 4.0, generator=generator)
    pos[:, 2].uniform_(-0.1, 4.0, generator=generator)
    vel = torch.empty((64, 3))
    vel[:, 0].uniform_(-12.0, 12.0, generator=generator)
    vel[:, 1].uniform_(-8.0, 8.0, generator=generator)
    vel[:, 2].uniform_(-8.0, 12.0, generator=generator)
    pos[0] = torch.tensor((-2.0, 0.0, 0.0))
    vel[0] = torch.tensor((2.0, 0.0, -1.0))
    pos[1] = torch.tensor((-1.0, 0.0, 1.0))
    vel[1] = torch.tensor((-1.0, 0.0, -2.0))
    pos[2] = torch.tensor((-1.0, 0.0, 1.2))
    vel[2] = torch.tensor((2.0, 0.0, 8.0))
    pos[3] = torch.tensor((-1.0, 0.0, 1.3))
    vel[3] = torch.tensor((10.0, 0.0, 2.0))
    pos[4] = torch.tensor((-2.0, 0.0, 3.5))
    vel[4] = torch.tensor((0.0, 0.0, 12.0))
    pos[5] = 0.0
    vel[5] = 0.0

    expected = BS.preview_ball_trajectory(pos, vel)
    actual = BS.preview_ball_trajectory_export(pos, vel)
    scripted = torch.jit.script(BS.preview_ball_trajectory_export)
    loaded = scripted(pos, vel)
    for key in expected:
        if expected[key].dtype == torch.bool:
            assert torch.equal(actual[key], expected[key]), key
            assert torch.equal(loaded[key], expected[key]), key
        else:
            torch.testing.assert_close(actual[key], expected[key], atol=2e-5, rtol=2e-5, msg=key)
            torch.testing.assert_close(loaded[key], expected[key], atol=2e-5, rtol=2e-5, msg=key)


def test_export_preview_all_landed_early_exit_matches_full_reference():
    pos = torch.tensor(
        [[-2.0, 0.0, 1.2], [-1.0, 0.2, 2.0], [1.0, -0.3, 0.8], [2.0, 0.1, 1.5]],
        dtype=torch.float32,
    )
    vel = torch.tensor(
        [[2.0, 0.0, -1.0], [-1.0, 0.2, 1.0], [-2.0, 0.1, 0.0], [1.0, 1.0, 2.0]],
        dtype=torch.float32,
    )
    expected = BS.preview_ball_trajectory(pos, vel)
    assert expected["landed"].all()
    assert (expected["t_land"] < 2.5).all()  # Exercises the export rollout's all-landed early exit.
    actual = BS.preview_ball_trajectory_export(pos, vel)
    scripted = torch.jit.script(BS.preview_ball_trajectory_export)(pos, vel)
    for key in expected:
        if expected[key].dtype == torch.bool:
            assert torch.equal(actual[key], expected[key]), key
            assert torch.equal(scripted[key], expected[key]), key
        else:
            torch.testing.assert_close(actual[key], expected[key], atol=2e-5, rtol=2e-5, msg=key)
            torch.testing.assert_close(scripted[key], expected[key], atol=2e-5, rtol=2e-5, msg=key)


def _assert_preview_close(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
    assert tuple(actual) == BPO.PREVIEW_KEYS
    for key in expected:
        if expected[key].dtype == torch.bool:
            assert torch.equal(actual[key], expected[key]), key
        else:
            torch.testing.assert_close(actual[key], expected[key], atol=2e-5, rtol=2e-5, msg=key)


def _preview_cases(device: str) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=device).manual_seed(29)
    pos = torch.empty((64, 3), device=device)
    pos[:, 0].uniform_(-8.0, 8.0, generator=generator)
    pos[:, 1].uniform_(-4.0, 4.0, generator=generator)
    pos[:, 2].uniform_(-0.1, 4.0, generator=generator)
    vel = torch.empty((64, 3), device=device)
    vel[:, 0].uniform_(-12.0, 12.0, generator=generator)
    vel[:, 1].uniform_(-8.0, 8.0, generator=generator)
    vel[:, 2].uniform_(-8.0, 12.0, generator=generator)
    pos[0] = torch.tensor((-2.0, 0.0, 3.5), device=device)
    vel[0] = torch.tensor((0.0, 4.0, 12.0), device=device)
    pos[1] = torch.tensor((-1.0, 0.0, 1.0), device=device)
    vel[1] = torch.tensor((-1.0, -2.0, -2.0), device=device)
    return pos, vel


def test_registered_preview_operator_save_load_matches_reference(tmp_path):
    path = tmp_path / "preview.pt"
    torch.jit.script(PreviewOnly().eval()).save(str(path))
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() and BT.HAS_TRITON else [])
    for device in devices:
        loaded = torch.jit.load(str(path), map_location=device).eval()
        pos, vel = _preview_cases(device)
        with torch.inference_mode():
            expected = BS.preview_ball_trajectory(pos, vel)
            actual = loaded(pos, vel)
        _assert_preview_close(actual, expected)


def test_registered_preview_operator_cuda_falls_back_without_triton():
    if not torch.cuda.is_available():
        return
    previous = BT.HAS_TRITON
    BT.HAS_TRITON = False
    try:
        pos, vel = _preview_cases("cuda")
        with torch.inference_mode():
            expected = BS.preview_ball_trajectory(pos, vel)
            actual = BPO.preview_ball_trajectory_op(pos, vel)
        _assert_preview_close(actual, expected)
    finally:
        BT.HAS_TRITON = previous


def test_torchscript_save_load_matches_eager_over_steps_and_resets(tmp_path):
    eager = _policy().eval()
    scripted = torch.jit.script(copy.deepcopy(eager).eval())
    path = tmp_path / "stage4.pt"
    scripted.save(str(path))
    loaded = torch.jit.load(str(path)).eval()
    frames = [_raw(), _raw(reset=False) + 0.001, _raw(reset=False) - 0.002, _raw(reset=True)]
    for frame in frames:
        with torch.inference_mode():
            expected = eager(frame)
            actual = loaded(frame)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        assert torch.isfinite(actual).all() and actual.shape == (1, 23)


def test_export_loads_without_training_modules_or_custom_ops(tmp_path):
    path = tmp_path / "stage4.pt"
    torch.jit.script(_policy().eval()).save(str(path))
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import sys
import torch

for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
    policy = torch.jit.load(sys.argv[1], map_location=device).eval()
    with torch.inference_mode():
        for n in (1, 1, 1, 3, 1):
            frame = torch.zeros(n, 116, device=device)
            frame[:, 7] = frame[:, 102] = 1
            frame[:, 111] = 2.2
            frame[0, 115] = 1
            action = policy(frame)
            assert action.shape == (n, 23) and action.device == frame.device
            assert torch.isfinite(action).all()
assert not any(name == 'badmintonlab_game' or name.startswith('badmintonlab_game.') for name in sys.modules)
""",
            str(path),
        ],
        check=True,
        timeout=45,
    )


def test_mid_episode_reset_restores_same_action_as_a_fresh_policy():
    used = _policy().eval()
    fresh = _policy().eval()
    reset_frame = _raw(reset=True)
    moved = _raw(reset=False) + 0.003
    with torch.inference_mode():
        used(reset_frame)
        used(moved)
        reset_again = moved.clone()
        reset_again[:, 115] = 1.0
        actual = used(reset_again)
        expected = fresh(reset_again)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_side_mirroring_and_batch_size_are_contract_invariant():
    side0 = _policy().eval()
    side1 = _policy().eval()
    raw0 = _raw(batch_size=2)
    raw1 = _mirror(raw0)
    with torch.inference_mode():
        out0 = side0(raw0)
        out1 = side1(raw1)
    torch.testing.assert_close(out0, out1, atol=2e-6, rtol=2e-6)

    single = _policy().eval()
    with torch.inference_mode():
        one = single(raw0[0:1])
    torch.testing.assert_close(out0[0:1], one, atol=2e-6, rtol=2e-6)


def test_action_history_matches_post_step_official_observation_order():
    policy = _policy().eval()
    capture = CaptureActor(torch.linspace(-0.4, 0.4, 23))
    policy.low_level_actor = capture
    frame0 = _raw(reset=True)
    with torch.inference_mode():
        action0 = policy(frame0)

        frame1 = _raw(reset=False) + 0.001
        frame1[:, 63:86] = action0
        capture.output = torch.linspace(0.3, -0.3, 23)
        action1 = policy(frame1)
        obs1 = capture.last_obs.clone()
        torch.testing.assert_close(obs1[:, OL.ACTOR_SLICES["last_a_sent"]], action0)
        torch.testing.assert_close(obs1[:, OL.ACTOR_SLICES["hist1_q_rel"]], frame0[:, 17:40])
        torch.testing.assert_close(obs1[:, OL.ACTOR_SLICES["hist1_a_sent"]], torch.zeros_like(action0))

        frame2 = _raw(reset=False) - 0.002
        frame2[:, 63:86] = action1
        policy(frame2)
        obs2 = capture.last_obs.clone()

    assert not torch.allclose(action0, action1)
    torch.testing.assert_close(obs2[:, OL.ACTOR_SLICES["last_a_sent"]], action1)
    torch.testing.assert_close(obs2[:, OL.ACTOR_SLICES["hist1_a_sent"]], action0)
    torch.testing.assert_close(obs2[:, OL.ACTOR_SLICES["hist2_a_sent"]], torch.zeros_like(action0))
    torch.testing.assert_close(obs2[:, OL.ACTOR_SLICES["hist1_q_rel"]], frame1[:, 17:40])
    torch.testing.assert_close(obs2[:, OL.ACTOR_SLICES["hist2_q_rel"]], frame0[:, 17:40])


def test_tactical_volley_gate_masks_incoming_ball_but_never_own_serve():
    policy = _policy(high_action=[0.0, 0.0, 0.0, 0.0, 0.0, -2.0]).eval()
    raw = _raw()
    capture = CaptureActor(torch.zeros(23))
    policy.low_level_actor = capture
    with torch.inference_mode():
        policy(raw)
    inc = capture.last_obs[:, OL.ACTOR_SLICES["ball_incoming"]]
    req = capture.last_obs[:, OL.ACTOR_SLICES["req_stroke"]]
    assert torch.equal(inc, torch.zeros_like(inc))
    assert torch.equal(req, torch.zeros_like(req))

    serve = raw.clone()
    serve[:, 109:112] = torch.tensor([-2.55, 0.0, 1.2])
    serve[:, 112:115] = 0.0
    serve[:, 115] = 1.0
    with torch.inference_mode():
        policy(serve)
    inc = capture.last_obs[:, OL.ACTOR_SLICES["ball_incoming"]]
    is_serve = capture.last_obs[:, OL.ACTOR_SLICES["is_serve"]]
    req = capture.last_obs[:, OL.ACTOR_SLICES["req_stroke"]]
    assert torch.equal(inc, torch.ones_like(inc))
    assert torch.equal(is_serve, torch.ones_like(is_serve))
    assert torch.equal(req, torch.zeros_like(req))


def test_batched_preprocessing_matches_unbatched_reference():
    high_action = [0.1, -0.2, 0.3, -0.4, 0.5, 0.6]
    policy = _policy(high_action=high_action).eval()
    low_capture = CaptureActor(torch.zeros(23))
    policy.low_level_actor = low_capture
    high_capture = policy.high_level_actor
    raw = _raw(batch_size=2)
    raw[1] = _mirror(raw[0:1])[0]

    side = raw[:, 0]
    sign = (1.0 - 2.0 * side).unsqueeze(-1)

    def canonical(vector):
        return torch.cat((vector[:, :2] * sign, vector[:, 2:3]), dim=-1)

    root_pos = canonical(raw[:, 1:4])
    root_vel = canonical(raw[:, 4:7])
    opp_pos = canonical(raw[:, 96:99])
    opp_vel = canonical(raw[:, 99:102])
    ball_pos = canonical(raw[:, 109:112])
    ball_vel = canonical(raw[:, 112:115])
    yaw_w = yaw_from_quat(raw[:, 7:11])
    opp_yaw_w = yaw_from_quat(raw[:, 102:106])
    yaw = wrap_to_pi(yaw_w - side * math.pi)
    opp_yaw = wrap_to_pi(opp_yaw_w - side * math.pi)
    preview = BS.preview_ball_trajectory(ball_pos, ball_vel)
    flags = BS.compute_ball_flags(ball_pos, ball_vel)

    self_f = TAC.pack_agent_frame_7d(root_pos, root_vel, yaw, raw[:, 11:14])
    opp_f = TAC.pack_agent_frame_7d(opp_pos, opp_vel, opp_yaw, raw[:, 106:109])
    ball_f = TAC.pack_ball_frame_6d(ball_pos, ball_vel)
    expected_hl = OL.build_hl_obs(
        self_hist=self_f.unsqueeze(1).expand(-1, 2, -1).reshape(2, -1),
        opp_hist=opp_f.unsqueeze(1).expand(-1, 2, -1).reshape(2, -1),
        ball_hist=ball_f.unsqueeze(1).expand(-1, 5, -1).reshape(2, -1),
        preview=preview,
        ball_incoming=flags[0],
        is_serve=flags[1],
        opp_is_serve=flags[2],
        ball_outgoing=flags[3],
    )
    high_output = torch.tensor(high_action).unsqueeze(0).expand(2, -1)
    target, shot_arc, home, intercept_gate, _ = TAC.decode_tactical_action(high_output)
    effective_incoming = (flags[0] & intercept_gate) | flags[1]
    _, anchor_xy = BS.causal_intercept_anchor(preview)
    anchor_h = world_to_heading(anchor_xy - root_pos[:, :2], yaw)
    internal_side = torch.where(anchor_h[:, 1] <= 0.0, -1.0, 1.0)
    req_stroke = torch.where(effective_incoming & (~flags[1]), -internal_side, torch.zeros_like(internal_side))
    q_rel = raw[:, 17:40]
    expected_ll = OL.build_actor_obs(
        root_pos_court=root_pos,
        yaw=yaw,
        gravity_b=raw[:, 11:14],
        lin_vel_h=world_to_heading(raw[:, 4:7], yaw_w),
        ang_vel_b=raw[:, 14:17],
        q_rel=q_rel,
        qd=raw[:, 40:63],
        last_a_sent=torch.zeros_like(q_rel),
        hist1_q_rel=q_rel,
        hist1_a_sent=torch.zeros_like(q_rel),
        hist2_q_rel=q_rel,
        hist2_a_sent=torch.zeros_like(q_rel),
        racket_pos_h=world_to_heading(raw[:, 86:89] - raw[:, 1:4], yaw_w),
        racket_vel_h=world_to_heading(raw[:, 89:92], yaw_w),
        racket_normal_h=world_to_heading(_quat_rotate_x(raw[:, 92:96]), yaw_w),
        ball_pos_court=ball_pos,
        ball_vel_court=ball_vel,
        preview=preview,
        home_pos_court=home,
        home_heading_err=wrap_to_pi(-yaw),
        target_landing_court=target,
        shot_arc=shot_arc,
        ball_incoming=effective_incoming,
        is_serve=flags[1],
        req_stroke=req_stroke,
    )
    with torch.inference_mode():
        policy(raw)
    torch.testing.assert_close(high_capture.last_obs, expected_hl, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(low_capture.last_obs, expected_ll, atol=2e-5, rtol=2e-5)


def test_torchscript_inlined_constants_stay_pinned_to_their_python_sources():
    # TorchScript cannot read module-level floats, so these literals are duplicated in scripted code.
    assert OL.OBS_CLIP == 5.0
    hl = OL.build_hl_obs(
        self_hist=torch.full((1, 14), 99.0),
        opp_hist=torch.full((1, 14), -99.0),
        ball_hist=torch.zeros((1, 30)),
        preview=BS.preview_ball_trajectory(torch.tensor([[-2.0, 0.0, 1.2]]), torch.tensor([[2.0, 0.0, -1.0]])),
        ball_incoming=torch.ones(1, dtype=torch.bool),
        is_serve=torch.zeros(1, dtype=torch.bool),
        opp_is_serve=torch.zeros(1, dtype=torch.bool),
        ball_outgoing=torch.zeros(1, dtype=torch.bool),
    )
    assert hl.max().item() == OL.OBS_CLIP and hl.min().item() == -OL.OBS_CLIP

    below = math.atanh(TAC.INTERCEPT_THRESHOLD - 1e-3)
    above = math.atanh(TAC.INTERCEPT_THRESHOLD + 1e-3)
    gate = TAC.decode_tactical_action(
        torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, below], [0.0, 0.0, 0.0, 0.0, 0.0, above]])
    )[3]
    assert gate.tolist() == [False, True]


class CountingCaptureActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("output", torch.tensor([0.1, -0.2, 0.3, -0.4, 0.5]))
        self.register_buffer("calls", torch.zeros((), dtype=torch.long))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        result = self.output + self.calls.to(torch.float32)
        return result.unsqueeze(0).expand(obs.shape[0], -1)


def test_legacy_5d_policy_holds_tactics_for_ten_ticks_and_refreshes_on_reset(tmp_path):
    high = CountingCaptureActor()
    policy = Stage4HierarchicalPolicy(
        CaptureActor(torch.zeros(23)),
        high,
        default_q=torch.zeros(23),
        official_scale=torch.ones(23),
        target_lower=torch.full((23,), -2.0),
        target_upper=torch.full((23,), 2.0),
        legacy_5d=True,
        high_level_period=10,
    ).eval()
    scripted = torch.jit.script(copy.deepcopy(policy))
    path = tmp_path / "legacy_stage4.pt"
    scripted.save(str(path))
    loaded = torch.jit.load(str(path)).eval()

    held = []
    with torch.inference_mode():
        for step in range(12):
            frame = _raw(reset=step in (0, 5))
            frame[:, 17:40] += 0.001 * step
            expected = policy(frame)
            actual = loaded(frame)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
            held.append(policy.high_action.clone())

    # Decisions happen at ticks 0 and 10, plus the mid-macro reset at tick 5. The actor is not even
    # evaluated on the other ticks, and its held sixth component keeps legacy unconditional intercept.
    assert int(high.calls) == 3
    torch.testing.assert_close(held[0], held[1])
    assert not torch.equal(held[1], held[5])
    torch.testing.assert_close(held[5], held[9])
    assert not torch.equal(held[9], held[10])
    torch.testing.assert_close(policy.high_action[:, 5], torch.full((1,), 0.85))
    inc = policy.low_level_actor.last_obs[:, OL.ACTOR_SLICES["ball_incoming"]]
    assert torch.equal(inc, torch.ones_like(inc))
