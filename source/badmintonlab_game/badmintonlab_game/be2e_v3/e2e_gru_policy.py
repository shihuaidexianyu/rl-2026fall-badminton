"""Pure end-to-end single-GRU policy for Booster T1 badminton (``be2e_v3``).

Zero physics rollouts, zero court-boundary constants, zero aerodynamic constants,
and zero rule-based let-go/latch state machines inside the exported TorchScript
module. Consumes the exact 115-D raw observation from ``player_cfg.py`` and
outputs 23-D official ``eval-play`` joint actions at 50 Hz.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

RAW_OBS_DIM: int = 115
E2E_FEAT_DIM: int = 140
E2E_ACTION_DIM: int = 23
AUX_TARGET_DIM: int = 11
PRIV_CRITIC_EXTRA_DIM: int = 24
ACTION_CLIP_ABS: float = 6.0


def _quat_rotate_x(quat_wxyz: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat_wxyz.unbind(-1)
    return torch.stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
        ),
        dim=-1,
    )


def _yaw_from_quat(quat_wxyz: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat_wxyz.unbind(-1)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


def _world_to_heading_3d(vec: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    vx = vec[:, 0]
    vy = vec[:, 1]
    vz = vec[:, 2]
    return torch.stack((c * vx + s * vy, -s * vx + c * vy, vz), dim=-1)


def _world_to_heading_2d(vec_xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    vx = vec_xy[:, 0]
    vy = vec_xy[:, 1]
    return torch.stack((c * vx + s * vy, -s * vx + c * vy), dim=-1)


def preprocess_raw_115_to_140(raw: torch.Tensor, last_a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure SE(2) coordinate normalization from 115-D raw ``player_cfg`` obs + 23-D ``last_a`` -> 140-D features.

    Contains ONLY 180-deg side canonicalization (mirroring ``side == 1`` into canonical ``x < 0``) and
    heading-frame relative transforms. Zero court bounds, zero drag/gravity constants, zero rules.
    """
    reset = raw[:, 114] > 0.5
    side = raw[:, 0]

    root_pos_w = raw[:, 1:4]
    root_vel_w = raw[:, 4:7]
    root_quat_w = raw[:, 7:11]
    gravity_b = raw[:, 11:14]
    ang_vel_b = raw[:, 14:17]
    q_rel_default = raw[:, 17:40]
    qd = raw[:, 40:63]
    pelvis_pos_w = raw[:, 63:66]
    pelvis_vel_w = raw[:, 66:69]
    pelvis_quat_w = raw[:, 69:73]
    lfoot_pos_w = raw[:, 73:76]
    rfoot_pos_w = raw[:, 76:79]
    lfoot_vel_w = raw[:, 79:82]
    rfoot_vel_w = raw[:, 82:85]
    racket_pos_w = raw[:, 85:88]
    racket_vel_w = raw[:, 88:91]
    racket_quat_w = raw[:, 91:95]
    opp_pos_w = raw[:, 95:98]
    opp_vel_w = raw[:, 98:101]
    opp_quat_w = raw[:, 101:105]
    opp_gravity_b = raw[:, 105:108]
    ball_pos_w = raw[:, 108:111]
    ball_vel_w = raw[:, 111:114]

    # 180-deg Z canonicalization for side == 1 (pure geometric symmetry transform)
    s_sign = (1.0 - 2.0 * side).unsqueeze(-1)
    xy_scale = torch.cat((s_sign, s_sign, torch.ones_like(s_sign)), dim=-1)

    root_pos = root_pos_w * xy_scale
    root_vel = root_vel_w * xy_scale
    pelvis_pos = pelvis_pos_w * xy_scale
    pelvis_vel = pelvis_vel_w * xy_scale
    lfoot_pos = lfoot_pos_w * xy_scale
    rfoot_pos = rfoot_pos_w * xy_scale
    lfoot_vel = lfoot_vel_w * xy_scale
    rfoot_vel = rfoot_vel_w * xy_scale
    racket_pos = racket_pos_w * xy_scale
    racket_vel = racket_vel_w * xy_scale
    racket_face_x = _quat_rotate_x(racket_quat_w) * xy_scale
    opp_pos = opp_pos_w * xy_scale
    opp_vel = opp_vel_w * xy_scale
    ball_pos = ball_pos_w * xy_scale
    ball_vel = ball_vel_w * xy_scale

    n = raw.shape[0]
    yaw_trio = _yaw_from_quat(torch.stack((root_quat_w, pelvis_quat_w, opp_quat_w), dim=1).reshape(3 * n, 4)).reshape(
        n, 3
    )
    yaw_canon = yaw_trio - side.unsqueeze(-1) * math.pi
    root_yaw = yaw_canon[:, 0]
    pelvis_yaw = yaw_canon[:, 1]
    opp_yaw = yaw_canon[:, 2]

    root_vel_h = _world_to_heading_3d(root_vel, root_yaw)
    pelvis_vel_h = _world_to_heading_3d(pelvis_vel, pelvis_yaw)
    lfoot_rel_h = _world_to_heading_3d(lfoot_pos - pelvis_pos, pelvis_yaw)
    rfoot_rel_h = _world_to_heading_3d(rfoot_pos - pelvis_pos, pelvis_yaw)
    lfoot_vel_h = _world_to_heading_3d(lfoot_vel, pelvis_yaw)
    rfoot_vel_h = _world_to_heading_3d(rfoot_vel, pelvis_yaw)
    racket_rel_h = _world_to_heading_3d(racket_pos - pelvis_pos, pelvis_yaw)
    racket_vel_h = _world_to_heading_3d(racket_vel, pelvis_yaw)
    racket_face_x_h = _world_to_heading_3d(racket_face_x, pelvis_yaw)
    opp_rel_h_xy = _world_to_heading_2d(opp_pos[:, :2] - pelvis_pos[:, :2], pelvis_yaw)
    ball_rel_h = _world_to_heading_3d(ball_pos - pelvis_pos, pelvis_yaw)
    ball_vel_h = _world_to_heading_3d(ball_vel, pelvis_yaw)
    ball_to_racket_h = _world_to_heading_3d(ball_pos - racket_pos, pelvis_yaw)

    feats = torch.cat(
        (
            root_pos,  # 3
            root_vel_h,  # 3
            torch.cos(root_yaw).unsqueeze(-1),  # 1
            torch.sin(root_yaw).unsqueeze(-1),  # 1
            gravity_b,  # 3
            ang_vel_b,  # 3
            pelvis_pos,  # 3
            pelvis_vel_h,  # 3
            torch.cos(pelvis_yaw).unsqueeze(-1),  # 1
            torch.sin(pelvis_yaw).unsqueeze(-1),  # 1
            q_rel_default,  # 23
            qd,  # 23
            last_a,  # 23
            lfoot_rel_h,  # 3
            rfoot_rel_h,  # 3
            lfoot_vel_h,  # 3
            rfoot_vel_h,  # 3
            racket_rel_h,  # 3
            racket_vel_h,  # 3
            racket_face_x_h,  # 3
            opp_pos,  # 3
            opp_rel_h_xy,  # 2
            opp_vel,  # 3
            torch.cos(opp_yaw).unsqueeze(-1),  # 1
            torch.sin(opp_yaw).unsqueeze(-1),  # 1
            opp_gravity_b,  # 3
            ball_pos,  # 3
            ball_vel,  # 3
            ball_rel_h,  # 3
            ball_vel_h,  # 3
            ball_to_racket_h,  # 3
        ),
        dim=-1,
    )
    return feats, reset


class RunningMeanStd(nn.Module):
    """Welford online normalizer that freezes cleanly to fixed ``(mean, inv_std)`` at export."""

    def __init__(self, dim: int, eps: float = 1e-4, clip_val: float = 5.0) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.clip_val = float(clip_val)
        self.register_buffer("mean", torch.zeros(self.dim))
        self.register_buffer("var", torch.ones(self.dim))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float64))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.detach().reshape(-1, self.dim).to(dtype=torch.float64)
        n = flat.shape[0]
        if n == 0:
            return
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)
        cur_mean = self.mean.to(dtype=torch.float64)
        cur_var = self.var.to(dtype=torch.float64)
        cur_count = self.count
        total = cur_count + float(n)
        delta = batch_mean - cur_mean
        new_mean = cur_mean + delta * (float(n) / total)
        m_a = cur_var * cur_count
        m_b = batch_var * float(n)
        m2 = m_a + m_b + delta.square() * (cur_count * float(n) / total)
        new_var = (m2 / total).clamp_min(1e-6)
        self.mean.copy_(new_mean.to(dtype=self.mean.dtype))
        self.var.copy_(new_var.to(dtype=self.var.dtype))
        self.count.copy_(total)

    def inv_std(self) -> torch.Tensor:
        return torch.rsqrt(self.var.clamp_min(1e-6) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) * self.inv_std()).clamp(-self.clip_val, self.clip_val)


class V3EndToEndGRUCore(nn.Module):
    """Training module for the pure end-to-end Skip-Proprioception + GRUCell(256) policy.

    Uses ``nn.GRUCell`` directly so training BPTT sequences (with exact mid-chunk per-court resets)
    and exported single-step TorchScript inference share 100% bit-for-bit identical math and weights.
    The training-only ``aux_head`` and ``log_std`` are completely omitted when exporting ``policy.pt``.
    """

    def __init__(
        self,
        feat_dim: int = E2E_FEAT_DIM,
        hidden_dim: int = 256,
        action_dim: int = E2E_ACTION_DIM,
        aux_dim: int = AUX_TARGET_DIM,
        init_std: float = 0.12,
        min_std: float = 0.03,
        max_std: float = 0.30,
    ) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.hidden_dim = int(hidden_dim)
        self.action_dim = int(action_dim)
        self.aux_dim = int(aux_dim)
        self.min_log_std = math.log(float(min_std))
        self.max_log_std = math.log(float(max_std))

        self.obs_norm = RunningMeanStd(self.feat_dim)
        self.fast_encoder = nn.Sequential(
            nn.Linear(self.feat_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ELU(),
        )
        self.temp_encoder = nn.Sequential(
            nn.Linear(self.feat_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ELU(),
        )
        self.gru_cell = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        self.gru_ln = nn.LayerNorm(self.hidden_dim)
        self.fusion_head = nn.Sequential(
            nn.Linear(2 * self.hidden_dim, 512),
            nn.LayerNorm(512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, self.action_dim),
        )
        # Training-only auxiliary head predicting teacher physics/tactics from h_t (DROPPED at export!)
        self.aux_head = nn.Sequential(
            nn.Linear(self.hidden_dim, 128),
            nn.LayerNorm(128),
            nn.ELU(),
            nn.Linear(128, self.aux_dim),
        )
        # Training-only exploration log-std for Phase 2 PPO (DROPPED at export!)
        self.log_std = nn.Parameter(torch.full((self.action_dim,), math.log(float(init_std))))
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in (self.fast_encoder, self.temp_encoder, self.fusion_head, self.aux_head):
            for layer in mod:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
                    nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.fusion_head[-1].weight, gain=0.1)
        nn.init.zeros_(self.fusion_head[-1].bias)
        nn.init.orthogonal_(self.aux_head[-1].weight, gain=0.5)
        nn.init.zeros_(self.aux_head[-1].bias)
        for name, p in self.gru_cell.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

    def action_std(self) -> torch.Tensor:
        return torch.exp(self.log_std.clamp(self.min_log_std, self.max_log_std))

    def step_features(
        self,
        feats: torch.Tensor,
        h_prev: torch.Tensor,
        reset: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step forward on 140-D unnormalized features -> ``(action_mean, h_new, aux_pred)``."""
        x = self.obs_norm(feats)
        z_fast = self.fast_encoder(x)
        z_temp = self.temp_encoder(x)
        h_in = torch.where(reset.unsqueeze(-1), torch.zeros_like(h_prev), h_prev)
        h_new = self.gru_cell(z_temp, h_in)
        h_norm = self.gru_ln(h_new)
        action = self.fusion_head(torch.cat((z_fast, h_norm), dim=-1)).clamp(-ACTION_CLIP_ABS, ACTION_CLIP_ABS)
        aux = self.aux_head(h_norm)
        return action, h_new, aux

    def forward_sequence(
        self,
        feats_seq: torch.Tensor,
        h_init: torch.Tensor,
        resets_seq: torch.Tensor,
        *,
        return_aux: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """BPTT sequence forward on ``(T, B, 140)`` with exact mid-sequence resets ``(T, B)``.

        Returns ``(actions (T, B, 23), h_norms (T, B, H), h_last (B, H), aux (T, B, 11) | None)``.
        """
        t_len, b_sz, _ = feats_seq.shape
        x_seq = self.obs_norm(feats_seq)
        z_fast_seq = self.fast_encoder(x_seq)
        z_temp_seq = self.temp_encoder(x_seq)

        h = h_init
        zeros = torch.zeros_like(h_init)
        h_list: list[torch.Tensor] = []
        for t in range(t_len):
            h = torch.where(resets_seq[t].unsqueeze(-1), zeros, h)
            h = self.gru_cell(z_temp_seq[t], h)
            h_list.append(h)

        h_stack = torch.stack(h_list, dim=0)
        h_norms = self.gru_ln(h_stack)
        fused = torch.cat((z_fast_seq, h_norms), dim=-1)
        actions = self.fusion_head(fused).clamp(-ACTION_CLIP_ABS, ACTION_CLIP_ABS)
        aux = self.aux_head(h_norms) if return_aux else None
        return actions, h_norms, h, aux


class V3PrivilegedCritic(nn.Module):
    """Training-only asymmetric privileged value network for Phase 2 RL (NEVER exported)."""

    def __init__(
        self,
        feat_dim: int = E2E_FEAT_DIM,
        hidden_dim: int = 256,
        priv_dim: int = PRIV_CRITIC_EXTRA_DIM,
    ) -> None:
        super().__init__()
        in_dim = int(feat_dim) + int(hidden_dim) + int(priv_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.ELU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, 1),
        )
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.net[-1].weight, gain=1.0)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x_norm: torch.Tensor, h_norm: torch.Tensor, priv: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((x_norm, h_norm, priv), dim=-1)).squeeze(-1)


class V3EndToEndGRUPolicyExport(nn.Module):
    """Single-file TorchScript pure end-to-end policy for official ``eval-play``.

    Contains ONLY:
      - SE(2) coordinate normalization (``preprocess_raw_115_to_140``)
      - Frozen fixed ``(obs_mean, obs_inv_std)`` normalization
      - ``fast_encoder`` + ``temp_encoder`` + ``gru_cell`` + ``gru_ln`` + ``fusion_head``
      - Non-inplace stateful ``h`` and ``last_a`` buffers with dynamic batch size ``N`` support

    Zero RK4 physics loops, zero court constants, zero rule gates, zero auxiliary heads.
    """

    def __init__(self, core: V3EndToEndGRUCore) -> None:
        super().__init__()
        self.hidden_dim = int(core.hidden_dim)
        self.action_dim = int(core.action_dim)
        self.clip_val = float(core.obs_norm.clip_val)
        self.action_clip = float(ACTION_CLIP_ABS)

        self.register_buffer("obs_mean", core.obs_norm.mean.detach().clone().float())
        self.register_buffer("obs_inv_std", core.obs_norm.inv_std().detach().clone().float())

        # Deep-copy weights so exported graph is completely independent of training module
        self.fast_encoder = nn.Sequential(
            nn.Linear(core.feat_dim, core.hidden_dim),
            nn.LayerNorm(core.hidden_dim),
            nn.ELU(),
        )
        self.temp_encoder = nn.Sequential(
            nn.Linear(core.feat_dim, core.hidden_dim),
            nn.LayerNorm(core.hidden_dim),
            nn.ELU(),
        )
        self.gru_cell = nn.GRUCell(core.hidden_dim, core.hidden_dim)
        self.gru_ln = nn.LayerNorm(core.hidden_dim)
        self.fusion_head = nn.Sequential(
            nn.Linear(2 * core.hidden_dim, 512),
            nn.LayerNorm(512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, core.action_dim),
        )
        self.fast_encoder.load_state_dict(core.fast_encoder.state_dict())
        self.temp_encoder.load_state_dict(core.temp_encoder.state_dict())
        self.gru_cell.load_state_dict(core.gru_cell.state_dict())
        self.gru_ln.load_state_dict(core.gru_ln.state_dict())
        self.fusion_head.load_state_dict(core.fusion_head.state_dict())

        self.register_buffer("h", torch.zeros(0, self.hidden_dim))
        self.register_buffer("last_a", torch.zeros(0, self.action_dim))

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        if raw.ndim != 2 or raw.shape[1] != 115:
            raise ValueError("Expected V3 raw observations with shape (N, 115)")
        inference_device = raw.device
        # Run lightweight SE(2) coordinate preprocessing on CPU to avoid TorchScript CUDA fuser hangs on Blackwell
        # and eliminate per-op CUDA launch overhead on small eval-play batches; run the neural backbone on device.
        raw_cpu = raw.cpu()
        n = raw_cpu.shape[0]
        dt = raw_cpu.dtype

        fresh = n != self.last_a.shape[0]
        if fresh:
            h_cur = torch.zeros((n, self.hidden_dim), device=inference_device, dtype=dt)
            last_a_cur = torch.zeros((n, self.action_dim), dtype=dt)
            reset_cpu = torch.ones((n,), dtype=torch.bool)
        else:
            h_cur = self.h.to(inference_device)
            last_a_cur = self.last_a.cpu()
            reset_cpu = raw_cpu[:, 114] > 0.5

        last_a_prev = torch.where(reset_cpu.unsqueeze(-1), torch.zeros_like(last_a_cur), last_a_cur)
        feats_cpu, _ = preprocess_raw_115_to_140(raw_cpu, last_a_prev)

        feats = feats_cpu.to(inference_device)
        reset = reset_cpu.to(inference_device)
        h_prev = torch.where(reset.unsqueeze(-1), torch.zeros_like(h_cur), h_cur)

        x = ((feats - self.obs_mean) * self.obs_inv_std).clamp(-self.clip_val, self.clip_val)
        z_fast = self.fast_encoder(x)
        z_temp = self.temp_encoder(x)
        h_new = self.gru_cell(z_temp, h_prev)
        h_norm = self.gru_ln(h_new)
        action = self.fusion_head(torch.cat((z_fast, h_norm), dim=-1)).clamp(-self.action_clip, self.action_clip)

        # Non-inplace buffer updates (safe under torch.inference_mode() in official eval-play)
        self.h = h_new.detach()
        self.last_a = action.detach().cpu()
        return action


def export_v3_torchscript(core: V3EndToEndGRUCore, save_path: str | None = None) -> torch.jit.ScriptModule:
    """Export ``V3EndToEndGRUCore`` to a pure standalone TorchScript ``RecursiveScriptModule``."""
    was_training = core.training
    core.eval()
    try:
        export_mod = V3EndToEndGRUPolicyExport(core).cpu().eval()
        scripted = torch.jit.script(export_mod)
        if save_path is not None:
            torch.jit.save(scripted, save_path)
        return scripted
    finally:
        if was_training:
            core.train()
