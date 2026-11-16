"""Single-learner training environment with exactly the play-branch rules.

``DualAgentBadmintonEnv`` (play) keeps all rules, physics and observations. This subclass changes only who acts:

* Player 0 is the learner. Player 1 never acts (zero action, the same as the ``zero`` policy in evaluation).
* Each episode is one rally and is either a **serve** (the evaluation's own opening: the shuttle drops on the
  learner's side and the learner must hit it over) or a **feed** (the shuttle is launched from the opponent's half
  toward the learner as if the opponent had just hit it).

Player 0 does not see the shuttle. Its observation is ``command_player_cfg``: own state, racket state and a command
(stand position, strike point, time left, velocity change for the shuttle, require_hit) that a planner derives from
the shuttle's flight. On top of the rules this environment rewards carrying the command out, adds per-rally statistics
with the cause of each end, and a safety timeout.
"""

from __future__ import annotations

import hashlib

import torch
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse

from badmintonlab_game.assets.court import is_net_fault, is_out_of_bounds

from . import command_player_cfg
from .command_player_cfg import PLAN_LEAVES, PLAN_NO_LEGAL, PLAN_NONE, PLAN_OK, PLAN_UNREACHABLE
from .dual_agent_env import DualAgentBadmintonEnv
from .dual_agent_env_cfg import DualAgentBadmintonEnvCfg
from .feeding import build_feed_bank

# How a rally ended, seen from the learner. ``miss``: landed on the learner's half and the learner never hit it.
# ``landed_own``: landed on the learner's half after the learner hit it. ``landed_other``: landed on the other half.
CAUSES = ("serve_high", "double_hit", "net", "out", "miss", "landed_own", "landed_other", "timeout")
SERVE_HIGH, DOUBLE_HIT, NET, OUT, MISS, LANDED_OWN, LANDED_OTHER, TIMEOUT = range(len(CAUSES))
LEARNER, OPPONENT = 0, 1
MEASURE_STEPS = 10  # physics steps after a contact begins at which the outgoing shuttle velocity is read
# The parts the reward is paid in. Every payment goes through ``_pay``, so the parts always add up to the reward.
REWARD_TERMS = ("touch", "quality", "approach", "win", "loss", "action_rate", "tilt")
# Verdicts of the planner for a rally (see ``command_player_cfg.plan_return``).
PLAN_REASONS = (
    ("plan_ok", PLAN_OK),
    ("plan_unreachable", PLAN_UNREACHABLE),
    ("plan_leaves_court", PLAN_LEAVES),
    ("plan_no_legal_return", PLAN_NO_LEGAL),
    ("plan_never", PLAN_NONE),
)


@configclass
class DualAgentBadmintonTrainEnvCfg(DualAgentBadmintonEnvCfg):
    win_reward: float = 10.0
    """Paid when the learner wins a rally in which it hit the shuttle."""
    loss_reward: float = 10.0
    hit_reward: float = 1.0
    """Paid for every valid learner hit (right turn, not a fault)."""
    action_rate_weight: float = 0.01
    orientation_weight: float = 1.0
    max_rally_steps: int = 1500
    """Safety timeout in control steps (30 s). The play rules have none; a timed-out rally is truncated."""

    command_mode: str = "impulse"
    """``impulse``: the command carries the velocity change dv. ``racket``: it carries the racket face normal and speed."""
    approach_weight: float = 1.0
    """Racket sweet spot closing in on the commanded strike point while a hit command is live (v4's shaping)."""
    quality_weight: float = 5.0
    """Paid once per planned hit: how well the measured velocity change and the hit time match the command."""
    quality_dv_scale: float = 0.5
    """Relative dv error (|measured - commanded| / max(|commanded|, 1 m/s)) at which the dv score drops to 1/e."""
    quality_time_scale: float = 0.1
    """Hit time error in seconds at which the timing score drops to 1/e."""

    feed_probability: float = 0.5
    """Fraction of episodes that start with a feed; the rest are serves."""
    feed_bank_size: int = 100_000
    feed_launch_x: tuple = (4.3, 5.8)
    feed_launch_y: tuple = (-1.2, 1.2)
    feed_launch_z: tuple = (2.4, 3.2)
    feed_speed: tuple = (6.0, 20.0)
    feed_elevation_deg: tuple = (-25.0, 60.0)
    feed_target_x: tuple = (-4.5, -2.2)
    feed_target_y: tuple = (-0.9, 0.9)
    feed_net_clearance: float = 1.65
    feed_opponent_clearance: float = 2.3
    feed_idle_steps: tuple = (0, 50)
    """A feed is released after this many control steps (uniform), as if the opponent were still preparing; until then
    the shuttle hangs at its launch point, nobody has the turn and the learner's command is empty (0-1 s)."""

    def __post_init__(self):
        super().__post_init__()
        command_player_cfg.install(self, LEARNER)
        # 4096 courts need 176k contact patches (PhysX default: 164k); an overflow silently drops contacts. Training
        # only: the play environment is not touched.
        self.sim.physx.gpu_max_rigid_patch_count = 2**19


class DualAgentBadmintonTrainEnv(DualAgentBadmintonEnv):
    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        n, device = self.num_envs, self.device
        self.max_episode_length = cfg.max_rally_steps
        self.single_agent_action_dim = self.action_manager.total_action_dim // 2

        bank = build_feed_bank(cfg, cfg.feed_bank_size, device)
        self.feed_position, self.feed_velocity, self.feed_landing, accept = bank
        # Two runs with the same seed and bank size must print the same digest: that is "the same feed set".
        digest = hashlib.sha1(torch.cat((self.feed_position, self.feed_velocity), -1).cpu().numpy().tobytes())
        self.feed_bank_digest = digest.hexdigest()[:12]
        print(
            f"[feed] bank of {cfg.feed_bank_size} feeds, candidate acceptance {accept:.1%}, "
            f"digest {self.feed_bank_digest}",
            flush=True,
        )
        self._serve_position = torch.tensor(cfg.events.reset_shuttle_pose.params["canonical_position"], device=device)

        self.is_feed = torch.zeros(n, dtype=torch.bool, device=device)
        self.idle_left = torch.zeros(n, dtype=torch.long, device=device)
        self.held_velocity = torch.zeros((n, 3), device=device)
        self.feed_landing_pred = torch.zeros((n, 2), device=device)
        self.hits_by = torch.zeros((n, 2), dtype=torch.long, device=device)
        self.rally_steps = torch.zeros(n, dtype=torch.long, device=device)
        self.reward_buf = torch.zeros(n, device=device)
        self.reward_terms = torch.zeros((n, len(REWARD_TERMS)), device=device)
        self.end_mask = torch.zeros(n, dtype=torch.bool, device=device)
        self.end_cause = torch.zeros(n, dtype=torch.long, device=device)
        self.end_hits = torch.zeros((n, 2), dtype=torch.long, device=device)
        self.end_steps = torch.zeros(n, dtype=torch.long, device=device)
        self.end_feed = torch.zeros(n, dtype=torch.bool, device=device)
        self.end_won = torch.zeros(n, dtype=torch.bool, device=device)
        self.end_land_error = torch.full((n,), float("nan"), device=device)
        self.end_planned = torch.zeros(n, dtype=torch.bool, device=device)
        self.end_plan_reason = torch.full((n,), PLAN_NONE, dtype=torch.long, device=device)
        self.end_plan_slack = torch.full((n,), float("nan"), device=device)
        self._resolved_before = torch.zeros(n, dtype=torch.bool, device=device)
        # A rally is reset inside the step that ends it, which clears the action history and the pose. The penalty of
        # that last step is read just before the reset and kept here (see ``_reset_idx``): (action rate, tilt).
        self.reset_in_step = torch.zeros(n, dtype=torch.bool, device=device)
        self.reset_step_penalty = torch.zeros((n, 2), device=device)

        # Command execution. The command term (command_player_cfg) is created with the observation manager.
        self.sweet_id = self.scene["robot_0"].find_bodies("racket_sweet_spot")[0][0]
        self.prev_active = torch.zeros(n, dtype=torch.bool, device=device)
        self.prev_distance = torch.zeros(n, device=device)
        self.prev_substep_velocity = torch.zeros((n, 3), device=device)
        self.measure_left = torch.zeros(n, dtype=torch.long, device=device)
        self.measure_before = torch.zeros((n, 3), device=device)
        self.measure_target = torch.zeros((n, 3), device=device)
        self.measure_planned = torch.zeros(n, dtype=torch.bool, device=device)
        self.measure_time_error = torch.zeros(n, device=device)
        self._measured: list[tuple[torch.Tensor, torch.Tensor]] = []

    @property
    def command(self):
        return self.command_terms[LEARNER]

    def step(self, action: torch.Tensor):
        """``action`` is the learner's (n, 23) command; the opponent gets zeros."""
        action = torch.cat((action, torch.zeros_like(action)), dim=-1)
        self._release_held()
        self.reward_buf.zero_()
        self.reward_terms.zero_()
        self.end_mask.zero_()
        self.reset_in_step.zero_()
        self.rally_steps += 1
        self.extras["log"] = {}
        self.extras.pop("final_obs", None)
        obs, extras = super().step(action)

        self._pay("approach", self._approach_reward(extras["rally_resolved"]))
        timeout = (self.rally_steps >= self.cfg.max_rally_steps) & ~extras["rally_resolved"]
        extras["time_out"] = timeout
        ids = timeout.nonzero(as_tuple=False).flatten()
        if ids.numel() > 0:
            # A truncated rally is not reset by the play environment, so ``obs`` is still its true final observation.
            # The adapter bootstraps the value of this state; the observation returned below is the next rally's.
            extras["final_obs"] = obs["player_0"].clone()
            self._snapshot_end(ids, TIMEOUT, won=torch.zeros(ids.numel(), dtype=torch.bool, device=self.device))
            self._reset_idx(ids)
            self.scene.write_data_to_sim()
            self.sim.forward()
            obs = self.obs_buf = self.observation_manager.compute(update_history=True)

        # A rally reset in this step (ended by the rules or by the timeout) is charged what it did before the reset.
        penalty = torch.where(self.reset_in_step[:, None], self.reset_step_penalty, self._regularization_parts())
        self._pay("action_rate", penalty[:, 0])
        self._pay("tilt", penalty[:, 1])
        self.extras["log"].update(self._reward_log())
        self.extras["log"].update(self._rally_log())
        return obs, extras

    def _pay(self, term: str, value: torch.Tensor, ids: torch.Tensor | None = None):
        """Add ``value`` to the reward and to its part ``term``, for all courts or for the courts ``ids``."""
        column = REWARD_TERMS.index(term)
        if ids is None:
            self.reward_buf += value
            self.reward_terms[:, column] += value
        else:
            self.reward_buf[ids] += value
            self.reward_terms[ids, column] += value

    def _release_held(self):
        """Count down the idle phase of feeds; when it ends the shuttle gets its velocity and the learner the turn."""
        held = self.idle_left > 0
        if not bool(held.any()):
            return
        self.idle_left[held] -= 1
        ids = (held & (self.idle_left == 0)).nonzero(as_tuple=False).flatten()
        if ids.numel() == 0:
            return
        state = torch.zeros((ids.numel(), 13), device=self.device)
        state[:, :3] = self._shuttle.data.root_pos_w[ids]
        state[:, 3] = 1.0
        state[:, 7:10] = self.held_velocity[ids]
        self._shuttle.write_root_state_to_sim(state, env_ids=ids)
        self.next_hitter[ids] = LEARNER
        self.last_hitter[ids] = OPPONENT

    def _apply_shuttle_forces(self):
        """The play environment's drag and gravity, except that a held shuttle (idle phase) feels no force."""
        velocity = self._shuttle.data.root_lin_vel_w
        speed = torch.linalg.norm(velocity, dim=-1, keepdim=True)
        force = -self._drag_k * speed * velocity + self._mass * self._g_vec
        force = force * (self.idle_left == 0).float()[:, None]
        force_b = quat_apply_inverse(self._shuttle.data.root_quat_w, force)
        self._shuttle.permanent_wrench_composer.set_forces_and_torques(
            forces=force_b.unsqueeze(1), torques=torch.zeros_like(force_b).unsqueeze(1), is_global=False
        )

    def _regularization_parts(self) -> torch.Tensor:
        """(n, 2): the action-rate and the tilt penalty of the current state, both <= 0."""
        cfg = self.cfg
        delta = (self.action_manager.action - self.action_manager.prev_action)[:, : self.single_agent_action_dim]
        tilt = self.scene["robot_0"].data.projected_gravity_b[:, :2].square().sum(-1)
        return torch.stack((-cfg.action_rate_weight * delta.square().sum(-1), -cfg.orientation_weight * tilt), dim=-1)

    def _regularization(self) -> torch.Tensor:
        return self._regularization_parts().sum(-1)

    def _approach_reward(self, resolved: torch.Tensor) -> torch.Tensor:
        """Racket sweet spot towards the strike point while a hit command is live (v4's approach shaping)."""
        command = self.command
        sweet = self.scene["robot_0"].data.body_pos_w[:, self.sweet_id] - self.scene.env_origins
        distance = (sweet - command.strike).norm(dim=-1)
        active = command.active
        valid = active & self.prev_active & ~resolved
        reward = 4 * (self.prev_distance - distance) + 2 * self.step_dt / (1 + (distance / 0.4).square())
        # A rally that just ended was reset inside the step; its state now belongs to the next rally.
        self.prev_active.copy_(active)
        self.prev_distance.copy_(distance)
        return self.cfg.approach_weight * reward * valid

    def _update_hits(self):
        self._resolved_before.copy_(self.rally_resolved)
        # just_hit stays True for the rest of the control step once set, so count only new hits.
        before = self.just_hit.clone()
        velocity_before_contact = self.prev_substep_velocity.clone()
        super()._update_hits()
        new_hits = self.just_hit & ~before
        self.hits_by += new_hits.long()
        self._pay("touch", self.cfg.hit_reward * new_hits[:, LEARNER].float())
        self._start_measure(new_hits[:, LEARNER], velocity_before_contact)
        self._finish_measure()
        self.prev_substep_velocity.copy_(self._shuttle.data.root_lin_vel_w)

    def _start_measure(self, hit: torch.Tensor, velocity_before: torch.Tensor):
        """A learner contact began: remember the command it was answering and read the outgoing velocity later."""
        ids = hit.nonzero(as_tuple=False).flatten()
        if ids.numel() == 0:
            return
        command = self.command
        # Control time of the contact: the clock at the last observation plus the physics steps since then.
        elapsed = (self._sim_step_counter - command._step) * self.physics_dt
        self.measure_left[ids] = MEASURE_STEPS
        self.measure_before[ids] = velocity_before[ids]
        self.measure_target[ids] = command.delta_v[ids]
        self.measure_planned[ids] = command.active[ids]
        self.measure_time_error[ids] = command.clock[ids] + elapsed - command.deadline[ids]

    def _finish_measure(self):
        waiting = self.measure_left > 0
        if not bool(waiting.any()):
            return
        self.measure_left[waiting] -= 1
        ids = (waiting & (self.measure_left == 0)).nonzero(as_tuple=False).flatten()
        if ids.numel() == 0:
            return
        after = self._shuttle.data.root_lin_vel_w[ids]
        accel = -self._drag_k / self._mass * after.norm(dim=-1, keepdim=True) * after + self._g_vec
        # Remove what drag and gravity did during the wait; the rest is the contact's velocity change.
        measured = after - accel * (MEASURE_STEPS * self.physics_dt) - self.measure_before[ids]
        target = self.measure_target[ids]
        error = (measured - target).norm(dim=-1) / target.norm(dim=-1).clamp_min(1.0)
        time_error = self.measure_time_error[ids]
        cfg = self.cfg
        dv_score = torch.exp(-(error / cfg.quality_dv_scale).square())
        time_score = torch.exp(-(time_error / cfg.quality_time_scale).square())
        planned = self.measure_planned[ids]
        self._pay("quality", cfg.quality_weight * planned * dv_score * (0.5 + 0.5 * time_score), ids)
        self._measured.append((error[planned], time_error[planned]))

    def _update_rally_result(self):
        super()._update_rally_result()
        newly = self.rally_resolved & ~self._resolved_before
        if not bool(newly.any()):
            return
        cfg = self.cfg
        local = self.curr_shuttle_pos_w - self.scene.env_origins
        prev_local = self.prev_shuttle_pos_w - self.scene.env_origins
        net = is_net_fault(prev_local, local, cfg.court)
        out = is_out_of_bounds(local, cfg.court) & (self.last_hitter >= 0)
        learner_side = (local[:, 0] >= cfg.court.net_x).long() == LEARNER  # landed on the learner's half
        learner_hit = self.hits_by[:, LEARNER] > 0

        cause = torch.where(learner_side, torch.where(learner_hit, LANDED_OWN, MISS), LANDED_OTHER)
        cause = torch.where(out, OUT, cause)
        cause = torch.where(net, NET, cause)
        cause = torch.where(self.double_hit_fault, DOUBLE_HIT, cause)
        cause = torch.where(self.serve_height_fault, SERVE_HIGH, cause)
        ids = newly.nonzero(as_tuple=False).flatten()
        won = self.rally_winner == LEARNER
        self._snapshot_end(ids, cause[ids], won[ids])
        # How far the simulated landing is from the one predicted when the feed was launched (untouched feeds only).
        untouched = self.is_feed & (self.hits_by.sum(-1) == 0) & (cause == MISS)
        error = (local[:, :2] - self.feed_landing_pred).norm(dim=-1)
        self.end_land_error[ids] = torch.where(untouched[ids], error[ids], torch.full_like(error[ids], float("nan")))

        w = newly & won & learner_hit
        lost = newly & (self.rally_winner == OPPONENT)
        self._pay("win", cfg.win_reward * w.float())
        self._pay("loss", -cfg.loss_reward * lost.float())

    def _snapshot_end(self, ids, cause, won):
        self.end_planned[ids] = self.command.plan_made[ids]
        self.end_plan_reason[ids] = self.command.plan_reason[ids]
        self.end_plan_slack[ids] = self.command.plan_slack[ids]
        self.end_mask[ids] = True
        self.end_cause[ids] = cause
        self.end_hits[ids] = self.hits_by[ids]
        self.end_steps[ids] = self.rally_steps[ids]
        self.end_feed[ids] = self.is_feed[ids]
        self.end_won[ids] = won
        self.end_land_error[ids] = float("nan")

    def _reset_idx(self, env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        # Before the reset wipes the action history and the pose: this is still the state of the step that ended it.
        self.reset_step_penalty[ids] = self._regularization_parts()[ids]
        self.reset_in_step[ids] = True
        super()._reset_idx(env_ids)
        self.hits_by[ids] = 0
        self.rally_steps[ids] = 0
        self.measure_left[ids] = 0
        self.prev_active[ids] = False

        feed = torch.rand(len(ids), device=self.device) < self.cfg.feed_probability
        pick = torch.randint(0, self.feed_position.shape[0], (len(ids),), device=self.device)
        position = torch.where(feed[:, None], self.feed_position[pick], self._serve_position.expand(len(ids), 3))
        velocity = torch.where(feed[:, None], self.feed_velocity[pick], torch.zeros_like(position))
        low, high = self.cfg.feed_idle_steps
        idle = torch.randint(low, high + 1, (len(ids),), device=self.device) * feed.long()
        hold = idle > 0
        self.idle_left[ids] = idle
        self.held_velocity[ids] = velocity
        state = torch.zeros((len(ids), 13), device=self.device)
        state[:, :3] = position + self.scene.env_origins[ids]
        state[:, 3] = 1.0
        state[:, 7:10] = torch.where(hold[:, None], torch.zeros_like(velocity), velocity)
        self._shuttle.write_root_state_to_sim(state, env_ids=ids)
        self.prev_shuttle_pos_w[ids] = state[:, :3]
        self.curr_shuttle_pos_w[ids] = state[:, :3]
        # The learner always receives: a feed is "just hit by the opponent", a serve has no previous hitter. While a
        # feed is held back it looks like an opponent serve that has not happened yet.
        self.next_hitter[ids] = torch.where(hold, OPPONENT, LEARNER)
        self.last_hitter[ids] = torch.where(feed & ~hold, OPPONENT, -1)
        self.is_feed[ids] = feed
        self.feed_landing_pred[ids] = torch.where(
            feed[:, None], self.feed_landing[pick], torch.zeros_like(position[:, :2])
        )

    def _reward_log(self) -> dict[str, torch.Tensor]:
        """Per court and control step: each reward part, their sum and the difference to the reward handed out.

        The runner averages these over the iteration, so ``Reward/<part>`` is the part's mean payment per court-step
        and the parts add up to ``Reward/total``. The value bootstrap of truncated rallies is not in here (it is added
        by ``LearnerPPO`` and logged as ``Bootstrap/*``).

        ``reward_terms`` and ``reward_buf`` are zeroed in place at the start of the next step, and the runner keeps these
        tensors for a whole rollout, so they are copied here: a view would show every logged step the last step's values.
        """
        terms = self.reward_terms.clone()
        log = {f"Reward/{name}": terms[:, i] for i, name in enumerate(REWARD_TERMS)}
        log["Reward/total"] = self.reward_buf.clone()
        log["Reward/residual_abs"] = (self.reward_buf - terms.sum(-1)).abs()
        return log

    def _rally_log(self) -> dict[str, torch.Tensor]:
        """One value per finished rally; the runner averages them over the whole iteration.

        The runner only reports keys present in the first log of an iteration, so every key is always emitted,
        with an empty tensor when no rally of that kind ended in this control step. ``LearnerRunner`` drops the keys
        that stayed empty for a whole iteration instead of logging their mean (NaN) and logs how many samples there were.
        """
        mask = self.end_mask
        log = {"Rally/length_s": self.end_steps[mask].float() * self.step_dt}
        for kind, selected in (("serve", mask & ~self.end_feed), ("feed", mask & self.end_feed)):
            log[f"Rally/{kind}_hit"] = (self.end_hits[selected, LEARNER] >= 1).float()
            log[f"Rally/{kind}_hits"] = self.end_hits[selected, LEARNER].float()
            log[f"Rally/{kind}_won"] = self.end_won[selected].float()
            for index, name in enumerate(CAUSES):
                log[f"Rally/{kind}_end_{name}"] = (self.end_cause[selected] == index).float()
        error = self.end_land_error[mask]
        log["Rally/feed_land_error_m"] = error[~error.isnan()]
        for kind, selected in (("serve", mask & ~self.end_feed), ("feed", mask & self.end_feed)):
            log[f"Cmd/{kind}_planned"] = self.end_planned[selected].float()
            reason = self.end_plan_reason[selected]
            # Why a rally had no hit command: the planner's verdict, or "never planned" (the rally ended first).
            for name, code in PLAN_REASONS:
                log[f"Plan/{kind}_{name}"] = (reason == code).float()
            slack = self.end_plan_slack[selected][reason == PLAN_OK]
            log[f"Plan/{kind}_slack_s"] = slack
            log[f"Plan/{kind}_slack_negative"] = (slack < 0).float()
        errors, times = (
            (torch.cat(part) for part in zip(*self._measured))
            if self._measured
            else (
                torch.zeros(0, device=self.device),
                torch.zeros(0, device=self.device),
            )
        )
        self._measured.clear()
        log["Cmd/dv_relative_error"] = errors
        log["Cmd/hit_time_error_s"] = times.abs()
        return log
