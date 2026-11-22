from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import RewardManager
from isaaclab.sensors import ContactSensor


@torch.jit.script
def _fused_dual_shuttle_force_b(
    vel_w: torch.Tensor,
    quat_w: torch.Tensor,
    drag_k: float,
    mass_g: float,
) -> torch.Tensor:
    """Fused shuttle drag + gravity rotated into shuttle body frame (zero intermediate allocations)."""
    speed = torch.sqrt(vel_w[:, 0] * vel_w[:, 0] + vel_w[:, 1] * vel_w[:, 1] + vel_w[:, 2] * vel_w[:, 2])
    c = -drag_k * speed
    fx = c * vel_w[:, 0]
    fy = c * vel_w[:, 1]
    fz = c * vel_w[:, 2] + mass_g
    # Inverse quaternion rotation q^{-1} * (0, f) * q where q = (w, x, y, z)
    qw = quat_w[:, 0]
    qx = -quat_w[:, 1]
    qy = -quat_w[:, 2]
    qz = -quat_w[:, 3]
    tx = 2.0 * (qy * fz - qz * fy)
    ty = 2.0 * (qz * fx - qx * fz)
    tz = 2.0 * (qx * fy - qy * fx)
    bx = fx + qw * tx + (qy * tz - qz * ty)
    by = fy + qw * ty + (qz * tx - qx * tz)
    bz = fz + qw * tz + (qx * ty - qy * tx)
    return torch.stack((bx, by, bz), dim=-1).unsqueeze(1)


@torch.jit.script
def _fused_dual_substep_events(
    shuttle_pos_w: torch.Tensor,
    prev_shuttle_pos_w: torch.Tensor,
    env_origins: torch.Tensor,
    f0_w: torch.Tensor,
    f1_w: torch.Tensor,
    in_contact: torch.Tensor,
    shuttle_landed: torch.Tensor,
    rally_resolved: torch.Tensor,
    rally_just_resolved: torch.Tensor,
    rally_loser: torch.Tensor,
    last_hitter: torch.Tensor,
    next_hitter: torch.Tensor,
    initial_hitter: torch.Tensor,
    serve_contact: torch.Tensor,
    serve_legal: torch.Tensor,
    just_hit: torch.Tensor,
    hit_count: torch.Tensor,
    outgoing_eval_step: torch.Tensor,
    ep_len_plus2: torch.Tensor,
    double_hit_fault: torch.Tensor,
    serve_height_fault: torch.Tensor,
    net_fault: torch.Tensor,
    out_fault: torch.Tensor,
    landing_h: float,
    hit_thresh: float,
    max_serve_h: float,
    net_x: float,
    net_center_h: float,
    net_edge_h: float,
    doubles_half_w: float,
    half_len: float,
    bounds_half_w: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 1 ms substep landing, contact edge detection, and net/out adjudication (exact eval-play parity)."""
    local = shuttle_pos_w - env_origins
    prev_local = prev_shuttle_pos_w - env_origins
    local_z = local[:, 2]
    shuttle_landed.logical_or_(local_z <= landing_h)

    c0 = torch.linalg.norm(f0_w, dim=-1).flatten(1).amax(dim=1) > hit_thresh
    c1 = torch.linalg.norm(f1_w, dim=-1).flatten(1).amax(dim=1) > hit_thresh
    new0 = c0 & (~in_contact[:, 0])
    new1 = c1 & (~in_contact[:, 1])
    in_contact[:, 0].copy_(c0)
    in_contact[:, 1].copy_(c1)

    # Side 0 then Side 1 (exact sequential order matching official eval-play)
    for side in range(2):
        new_c = new0 if side == 0 else new1
        hit = new_c & (~rally_resolved)
        # Physical opening contact is recorded even when it is high or on the wrong turn. This is
        # deliberately independent of hit_count, which contains only valid contacts.
        serve_contact[:, side].logical_or_(hit & (last_hitter < 0))
        wrong_turn = hit & (next_hitter != side)
        high_serve = hit & (last_hitter < 0) & (local_z > max_serve_h)
        fault = wrong_turn | high_serve
        double_hit_fault.logical_or_(wrong_turn)
        serve_height_fault.logical_or_(high_serve)
        rally_loser = torch.where(fault, side, rally_loser)
        rally_just_resolved.logical_or_(fault)
        rally_resolved.logical_or_(fault)
        valid = hit & (~rally_resolved)
        # A valid first return proves that the opening serve crossed into playable territory. Later
        # valid hits cannot set this because both per-side hit counts have advanced by then.
        serve_return = valid & (initial_hitter != side) & (hit_count[:, 1 - side] == 1) & (hit_count[:, side] == 0)
        serve_legal[:, 1 - side].logical_or_(serve_return)
        just_hit[:, side].logical_or_(valid)
        hit_count[:, side].add_(valid.long())
        last_hitter = torch.where(valid, side, last_hitter)
        next_hitter = torch.where(valid, 1 - side, next_hitter)
        outgoing_eval_step[:, side] = torch.where(valid, ep_len_plus2, outgoing_eval_step[:, side])

    # Single-pass net crossing & out-of-bounds adjudication (matches assets/court.py bit-for-bit)
    dx_prev = prev_local[:, 0] - net_x
    dx_curr = local[:, 0] - net_x
    crossed_x = ((dx_prev < 0.0) & (dx_curr >= 0.0)) | ((dx_prev > 0.0) & (dx_curr <= 0.0))
    dx = local[:, 0] - prev_local[:, 0]
    safe_dx = torch.where(dx.abs() > 1e-8, dx, 1.0)
    t = ((net_x - prev_local[:, 0]) / safe_dx).clamp(0.0, 1.0)
    y_cross = prev_local[:, 1] + t * (local[:, 1] - prev_local[:, 1])
    z_cross = prev_local[:, 2] + t * (local[:, 2] - prev_local[:, 2])
    ay_cross = y_cross.abs()
    h_net = net_center_h + (net_edge_h - net_center_h) * (ay_cross / max(doubles_half_w, 1e-6)).clamp(max=1.0)
    nf = crossed_x & (ay_cross <= doubles_half_w) & (z_cross < h_net) & (~rally_resolved)
    of = ((local[:, 0].abs() > half_len) | (local[:, 1].abs() > bounds_half_w)) & (~rally_resolved) & (last_hitter >= 0)
    net_fault.logical_or_(nf)
    out_fault.logical_or_(of)
    newly_resolved = (~rally_resolved) & (nf | of | shuttle_landed)
    fault_with_hitter = (nf | of) & (last_hitter >= 0)
    landing_loser = (local[:, 0] >= 0.0).long()
    loser = torch.where(fault_with_hitter, last_hitter, landing_loser)
    rally_loser = torch.where(newly_resolved, loser, rally_loser)
    rally_just_resolved.logical_or_(newly_resolved)
    rally_resolved.logical_or_(newly_resolved)
    # If the receiver does not make a valid return, an opening serve is legal only when its own
    # terminal event is an in-bounds landing on the receiver's half. Net/out faults, a landing on
    # the server's half, and a still-unresolved serve at timeout all remain illegal/incomplete.
    for side in range(2):
        opening_landed_in = (
            newly_resolved
            & shuttle_landed
            & (~nf)
            & (~of)
            & (initial_hitter == side)
            & (hit_count[:, side] == 1)
            & (hit_count[:, 1 - side] == 0)
            & (rally_loser == 1 - side)
        )
        serve_legal[:, side].logical_or_(opening_landed_in)
    return rally_loser, last_hitter, next_hitter


class DualAgentBadmintonEnv(ManagerBasedRLEnv):
    """Two-player court whose learning interface is provided by SharedPolicyVecEnvWrapper."""

    READY = 0
    RECOVER = 1

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)
        n = self.num_envs

        self.single_agent_action_dim = self.action_manager.get_term("player_0").action_dim
        self.reward_buf = torch.zeros(n, device=self.device)
        self.agent_reward_buf = torch.zeros((n, 2), device=self.device)
        self.just_hit = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.initial_hitter = torch.zeros(n, dtype=torch.long, device=self.device)
        self.next_hitter = torch.zeros(n, dtype=torch.long, device=self.device)
        self.hit_count = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self.last_hitter = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self.rally_resolved = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.rally_just_resolved = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.rally_loser = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self._in_contact = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.serve_height_fault = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.serve_contact = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.serve_legal = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.double_hit_fault = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.shuttle_landed = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.prev_shuttle_pos_w = torch.zeros((n, 3), device=self.device)
        self.curr_shuttle_pos_w = torch.zeros((n, 3), device=self.device)
        self.net_fault = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.out_fault = torch.zeros(n, dtype=torch.bool, device=self.device)

        self.outgoing_eval_step = torch.full((n, 2), -1, dtype=torch.long, device=self.device)

        self.approach_min_distance = torch.full((n, 2), torch.inf, device=self.device)
        self.approach_event_distance = torch.zeros((n, 2), device=self.device)
        self.approach_reward_event = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.approach_reward_pending = torch.zeros((n, 2), dtype=torch.bool, device=self.device)

        self.return_history_window = max(int(cfg.return_history_window), 1)
        self.return_history = torch.zeros((n, 2, self.return_history_window), dtype=torch.bool, device=self.device)
        self.return_history_next = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self.return_opportunity_slot = torch.full((n, 2), -1, dtype=torch.long, device=self.device)
        self.return_opportunity_pending = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.return_hit_pending = torch.zeros((n, 2), dtype=torch.bool, device=self.device)

        self.agent_state = torch.full((n, 2), self.READY, dtype=torch.long, device=self.device)

        self._shuttle: RigidObject = self.scene["shuttle"]
        self._robots: tuple[Articulation, Articulation] = (self.scene["robot_0"], self.scene["robot_1"])
        self._sweet_spot_ids = tuple(robot.find_bodies("racket_sweet_spot")[0][0] for robot in self._robots)
        self._contacts: tuple[ContactSensor, ContactSensor] = (
            self.scene.sensors["racket_contact_0"],
            self.scene.sensors["racket_contact_1"],
        )
        self.player_1_reward_manager = RewardManager(cfg.player_1_rewards, self)
        self._drag_k = float(cfg.shuttle_drag_k)
        self._mass = float(cfg.shuttle_mass)
        self._mass_g = float(cfg.shuttle_mass) * float(cfg.gravity_z)
        self._g_vec = torch.tensor((0.0, 0.0, float(cfg.gravity_z)), device=self.device)
        self._zero_shuttle_t = torch.zeros((n, 1, 3), device=self.device)
        self.defer_reset: bool = bool(getattr(cfg, "defer_reset", False))
        self.skip_manager_obs_rew: bool = bool(getattr(cfg, "skip_manager_obs_rew", False))
        self._has_recorders: bool = bool(getattr(self.recorder_manager, "active_terms", None))
        self._landing_h: float = float(cfg.shuttle_landing_detection_height)
        self._hit_thresh: float = float(cfg.hit_contact_threshold)
        self._max_serve_h: float = float(getattr(cfg, "max_serve_height", 1.15))
        court = cfg.court
        self._net_x: float = float(court.net_x)
        self._net_center_h: float = float(court.net_center_height)
        self._net_edge_h: float = float(court.net_edge_height)
        self._doubles_half_w: float = float(court.doubles_half_width)
        self._half_len: float = float(court.half_length)
        self._bounds_half_w: float = float(
            court.singles_half_width if court.use_singles_bounds else court.doubles_half_width
        )
        for sensor_name in ("racket_contact_0", "racket_contact_1"):
            history_len = int(getattr(self.cfg.scene, sensor_name).history_length)
            if history_len != int(self.cfg.decimation):
                raise ValueError(
                    f"{sensor_name}.history_length ({history_len}) must equal decimation "
                    f"({self.cfg.decimation}): the hit detector reduces the whole history "
                    "window, which must cover exactly one control step's substeps."
                )

    def step(self, action: torch.Tensor):
        """Advance physics, update event state per 1 ms substep (matching eval-play), rewards, and resets."""
        self.action_manager.process_action(action.to(self.device))
        self.just_hit.zero_()
        self.rally_just_resolved.zero_()
        if self._has_recorders:
            self.recorder_manager.record_pre_step()
        rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()
        ep_len_plus2 = self.episode_length_buf + 2
        c0_data = self._contacts[0].data
        c1_data = self._contacts[1].data
        origins = self.scene.env_origins
        sh_data = self._shuttle.data
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self.action_manager.apply_action()
            self._apply_shuttle_forces()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            if self._has_recorders:
                self.recorder_manager.record_post_physics_decimation_step()
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and rendering:
                self.sim.render()
            self.scene.update(dt=self.physics_dt)
            self.prev_shuttle_pos_w.copy_(self.curr_shuttle_pos_w)
            self.curr_shuttle_pos_w.copy_(sh_data.root_pos_w)
            self.rally_loser, self.last_hitter, self.next_hitter = _fused_dual_substep_events(
                self.curr_shuttle_pos_w,
                self.prev_shuttle_pos_w,
                origins,
                c0_data.force_matrix_w,
                c1_data.force_matrix_w,
                self._in_contact,
                self.shuttle_landed,
                self.rally_resolved,
                self.rally_just_resolved,
                self.rally_loser,
                self.last_hitter,
                self.next_hitter,
                self.initial_hitter,
                self.serve_contact,
                self.serve_legal,
                self.just_hit,
                self.hit_count,
                self.outgoing_eval_step,
                ep_len_plus2,
                self.double_hit_fault,
                self.serve_height_fault,
                self.net_fault,
                self.out_fault,
                self._landing_h,
                self._hit_thresh,
                self._max_serve_h,
                self._net_x,
                self._net_center_h,
                self._net_edge_h,
                self._doubles_half_w,
                self._half_len,
                self._bounds_half_w,
            )

        self.episode_length_buf += 1
        self.common_step_counter += 1
        if self.skip_manager_obs_rew:
            # Fast hierarchical wrapper path: wrapper computes its own obs/rewards and handles deferred resets
            self.reset_terminated = self.rally_resolved
            self.reset_time_outs = self.episode_length_buf >= self.max_episode_length
            self.reset_buf = self.reset_terminated | self.reset_time_outs
            if not self.defer_reset:
                reset_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
                if len(reset_ids) > 0:
                    self._reset_idx(reset_ids)
            return {}, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

        self._update_hits_post_step()
        self._update_approach_state()
        self._update_return_history()
        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        reward_0 = self.reward_manager.compute(dt=self.step_dt)
        reward_1 = self.player_1_reward_manager.compute(dt=self.step_dt)
        self.approach_reward_event.zero_()
        self.agent_reward_buf = torch.stack((reward_0, reward_1), dim=1)
        self.reward_buf = self.agent_reward_buf.mean(dim=1)
        reset_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_ids) > 0 and not self.defer_reset:
            self.recorder_manager.record_pre_reset(reset_ids)
            self._reset_idx(reset_ids)
            self.recorder_manager.record_post_reset(reset_ids)
        self.command_manager.compute(dt=self.step_dt)
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def _apply_shuttle_forces(self):
        """Apply aerodynamic drag and gravity to the shuttlecock via public permanent_wrench_composer."""
        force_b = _fused_dual_shuttle_force_b(
            self._shuttle.data.root_lin_vel_w,
            self._shuttle.data.root_quat_w,
            self._drag_k,
            self._mass_g,
        )
        self._shuttle.permanent_wrench_composer.set_forces_and_torques(
            forces=force_b, torques=self._zero_shuttle_t, is_global=False
        )

    def _update_hits_post_step(self):
        """Update agent states and return-history bookkeeping once per 50 Hz policy step."""
        self.agent_state[self.just_hit[:, 1], 0] = self.READY
        self.agent_state[self.just_hit[:, 0], 1] = self.READY
        self.agent_state[self.just_hit] = self.RECOVER

        for side in range(2):
            ready_ids = self.just_hit[:, 1 - side].nonzero(as_tuple=False).flatten()
            if ready_ids.numel() > 0:
                self.approach_reward_pending[ready_ids, side] = True
                self.approach_min_distance[ready_ids, side] = torch.inf
                slots = self.return_history_next[ready_ids, side]
                self.return_history[ready_ids, side, slots] = False
                self.return_history_next[ready_ids, side] = (slots + 1) % self.return_history_window
                self.return_opportunity_slot[ready_ids, side] = slots
                self.return_opportunity_pending[ready_ids, side] = True
                self.return_hit_pending[ready_ids, side] = False

    def _update_approach_state(self) -> None:
        """Track minimum racket distance while a READY agent receives the shuttlecock."""
        local = self.curr_shuttle_pos_w - self.scene.env_origins
        previous_local = self.prev_shuttle_pos_w - self.scene.env_origins
        for side, robot in enumerate(self._robots):
            reward_cfg = self.cfg.rewards if side == 0 else self.cfg.player_1_rewards
            params = reward_cfg.interval_approach.params
            sign = 1.0 if side == 0 else -1.0
            min_height = float(params["min_height"])
            max_height = float(params["max_height"])
            canonical_x = sign * local[:, 0]
            in_window = (local[:, 2] >= min_height) & (local[:, 2] <= max_height)
            tracking = (
                (self.agent_state[:, side] == self.READY)
                & self.approach_reward_pending[:, side]
                & in_window
                & (canonical_x < 0.0)
            )
            sweet_pos = robot.data.body_pos_w[:, self._sweet_spot_ids[side]]
            distance = torch.linalg.norm(self._shuttle.data.root_pos_w - sweet_pos, dim=-1)
            self.approach_min_distance[:, side] = torch.where(
                tracking,
                torch.minimum(self.approach_min_distance[:, side], distance),
                self.approach_min_distance[:, side],
            )

            hit = self.just_hit[:, side]
            crossed_interval = (previous_local[:, 2] >= max_height) & (local[:, 2] < min_height)
            missed = (
                (self.agent_state[:, side] == self.READY)
                & self.approach_reward_pending[:, side]
                & (previous_local[:, 2] >= min_height)
                & (local[:, 2] < min_height)
                & ((self.approach_min_distance[:, side] < torch.inf) | crossed_interval)
                & (canonical_x < 0.0)
            )
            completed = self.approach_reward_pending[:, side] & (hit | missed)
            event_distance = torch.where(
                self.approach_min_distance[:, side] < torch.inf,
                self.approach_min_distance[:, side],
                distance,
            )
            self.approach_event_distance[completed, side] = event_distance[completed]
            self.approach_reward_event[completed, side] = True
            self.approach_reward_pending[completed, side] = False
            self.approach_min_distance[completed, side] = torch.inf

    def _update_return_history(self) -> None:
        """Record whether each receive opportunity produces a successful return."""
        local = self.curr_shuttle_pos_w - self.scene.env_origins
        previous_local = self.prev_shuttle_pos_w - self.scene.env_origins
        for side in range(2):
            self.return_hit_pending[self.just_hit[:, side], side] = True
            if side == 0:
                crossed = (previous_local[:, 0] <= 0.0) & (local[:, 0] > 0.0)
            else:
                crossed = (previous_local[:, 0] >= 0.0) & (local[:, 0] < 0.0)
            successful_cross = crossed & (~self.net_fault) & (self.last_hitter == side)
            success = successful_cross & self.return_opportunity_pending[:, side] & self.return_hit_pending[:, side]
            success_ids = success.nonzero(as_tuple=False).squeeze(-1)
            if len(success_ids):
                slots = self.return_opportunity_slot[success_ids, side]
                self.return_history[success_ids, side, slots] = True
                self.return_opportunity_pending[success_ids, side] = False
                self.return_hit_pending[success_ids, side] = False
                self.return_opportunity_slot[success_ids, side] = -1

            resolved = self.rally_just_resolved & self.return_opportunity_pending[:, side]
            resolved_ids = resolved.nonzero(as_tuple=False).squeeze(-1)
            if len(resolved_ids):
                self.return_opportunity_pending[resolved_ids, side] = False
                self.return_hit_pending[resolved_ids, side] = False
                self.return_opportunity_slot[resolved_ids, side] = -1

    def _reset_idx(self, env_ids: Sequence[int]):
        """Log episode statistics and reset all per-environment event state."""
        player_0_hits = self.hit_count[env_ids, 0].float().mean()
        player_1_hits = self.hit_count[env_ids, 1].float().mean()
        player_0_opening_rate = (self.initial_hitter[env_ids] == 0).float().mean()
        player_0_return_rate = self.return_history[env_ids, 0].float().mean()
        player_1_return_rate = self.return_history[env_ids, 1].float().mean()
        super()._reset_idx(env_ids)
        for key in list(self.extras["log"]):
            if key.startswith("Episode_Reward/"):
                self.extras["log"][f"Player0/{key}"] = self.extras["log"].pop(key)
        player_1_info = self.player_1_reward_manager.reset(env_ids)
        self.extras["log"].update({f"Player1/{key}": value for key, value in player_1_info.items()})
        self.extras["log"]["Metrics/Rally/player_0_mean_hits"] = player_0_hits
        self.extras["log"]["Metrics/Rally/player_1_mean_hits"] = player_1_hits
        self.extras["log"]["Metrics/Rally/player_0_opening_rate"] = player_0_opening_rate
        self.extras["log"]["Metrics/Rally/player_0_return_rate"] = player_0_return_rate
        self.extras["log"]["Metrics/Rally/player_1_return_rate"] = player_1_return_rate
        opening_hitter = self.initial_hitter[env_ids]
        self.just_hit[env_ids] = False
        self.next_hitter[env_ids] = opening_hitter
        self.hit_count[env_ids] = 0
        self.last_hitter[env_ids] = -1
        self.rally_resolved[env_ids] = False
        self.rally_just_resolved[env_ids] = False
        self.rally_loser[env_ids] = -1
        self._in_contact[env_ids] = False
        self.serve_height_fault[env_ids] = False
        self.serve_contact[env_ids] = False
        self.serve_legal[env_ids] = False
        self.double_hit_fault[env_ids] = False
        self.shuttle_landed[env_ids] = False
        self.net_fault[env_ids] = False
        self.out_fault[env_ids] = False
        self.outgoing_eval_step[env_ids] = -1
        self.approach_min_distance[env_ids] = torch.inf
        self.approach_event_distance[env_ids] = 0.0
        self.approach_reward_event[env_ids] = False
        self.approach_reward_pending[env_ids] = False
        self.approach_reward_pending[env_ids, opening_hitter] = True
        self.return_opportunity_slot[env_ids] = -1
        self.return_opportunity_pending[env_ids] = False
        self.return_hit_pending[env_ids] = False
        opening_slots = self.return_history_next[env_ids, opening_hitter]
        self.return_history[env_ids, opening_hitter, opening_slots] = False
        self.return_history_next[env_ids, opening_hitter] = (opening_slots + 1) % self.return_history_window
        self.return_opportunity_slot[env_ids, opening_hitter] = opening_slots
        self.return_opportunity_pending[env_ids, opening_hitter] = True
        self.agent_state[env_ids] = self.READY
        new_pos = self._shuttle.data.root_pos_w[env_ids]
        self.prev_shuttle_pos_w[env_ids] = new_pos
        self.curr_shuttle_pos_w[env_ids] = new_pos
