"""Training environment with exactly the play-branch rules.

``DualAgentBadmintonEnv`` (play) keeps all rules, physics and observations. This subclass only adds what
training needs on top: per-player rewards, per-rally statistics with the cause of each rally end, and a
safety timeout for rallies that never resolve (for example a shuttle resting on the net).
"""

from __future__ import annotations

import torch
from isaaclab.utils import configclass

from badmintonlab_game.assets.court import is_net_fault, is_out_of_bounds

from .dual_agent_env import DualAgentBadmintonEnv
from .dual_agent_env_cfg import DualAgentBadmintonEnvCfg

# How a rally ended. ``landed_own``: the shuttle came down on the half of the player who hit it last.
CAUSES = ("serve_high", "double_hit", "net", "out", "no_hit", "landed_own", "landed_other", "timeout")
SERVE_HIGH, DOUBLE_HIT, NET, OUT, NO_HIT, LANDED_OWN, LANDED_OTHER, TIMEOUT = range(len(CAUSES))


@configclass
class DualAgentBadmintonTrainEnvCfg(DualAgentBadmintonEnvCfg):
    win_reward: float = 10.0
    """Paid to the rally winner, only if the winner made a valid hit in that rally."""
    loss_reward: float = 10.0
    """Charged to the rally loser."""
    hit_reward: float = 1.0
    """Paid for every valid hit (right turn, not a fault)."""
    action_rate_weight: float = 0.01
    orientation_weight: float = 1.0
    max_rally_steps: int = 1500
    """Safety timeout in control steps (30 s). The play rules have none; a timed-out rally is truncated."""


class DualAgentBadmintonTrainEnv(DualAgentBadmintonEnv):
    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        n, device = self.num_envs, self.device
        self.max_episode_length = cfg.max_rally_steps
        self.single_agent_action_dim = self.action_manager.total_action_dim // 2
        self.hits_by = torch.zeros((n, 2), dtype=torch.long, device=device)
        self.rally_steps = torch.zeros(n, dtype=torch.long, device=device)
        # Per-control-step buffers, valid for the step that just finished.
        self.agent_reward_buf = torch.zeros((n, 2), device=device)
        self.end_mask = torch.zeros(n, dtype=torch.bool, device=device)
        self.end_cause = torch.zeros(n, dtype=torch.long, device=device)
        self.end_hits = torch.zeros(n, dtype=torch.long, device=device)
        self.end_steps = torch.zeros(n, dtype=torch.long, device=device)
        self._resolved_before = torch.zeros(n, dtype=torch.bool, device=device)
        self._sides = torch.arange(2, device=device)

    def step(self, action: torch.Tensor):
        self.agent_reward_buf.zero_()
        self.end_mask.zero_()
        self.rally_steps += 1
        self.extras["log"] = {}
        obs, extras = super().step(action)

        timeout = (self.rally_steps >= self.cfg.max_rally_steps) & ~extras["rally_resolved"]
        extras["time_out"] = timeout
        ids = timeout.nonzero(as_tuple=False).flatten()
        if ids.numel() > 0:
            self.end_mask[ids] = True
            self.end_cause[ids] = TIMEOUT
            self.end_hits[ids] = self.hits_by[ids].sum(-1)
            self.end_steps[ids] = self.rally_steps[ids]
            self._reset_idx(ids)
            self.scene.write_data_to_sim()
            self.sim.forward()
            obs = self.obs_buf = self.observation_manager.compute(update_history=True)

        self.agent_reward_buf += self._regularization()
        extras["agent_reward"] = self.agent_reward_buf
        self.extras["log"].update(self._rally_log())
        return obs, extras

    def _regularization(self) -> torch.Tensor:
        cfg = self.cfg
        n = self.num_envs
        delta = (self.action_manager.action - self.action_manager.prev_action).view(n, 2, -1)
        tilt = torch.stack(
            [self.scene[f"robot_{side}"].data.projected_gravity_b[:, :2].square().sum(-1) for side in range(2)], dim=1
        )
        return -cfg.action_rate_weight * delta.square().sum(-1) - cfg.orientation_weight * tilt

    def _update_hits(self):
        self._resolved_before.copy_(self.rally_resolved)
        # just_hit stays True for the rest of the control step once set, so count only new hits.
        before = self.just_hit.clone()
        super()._update_hits()
        new_hits = self.just_hit & ~before
        self.hits_by += new_hits.long()
        self.agent_reward_buf += self.cfg.hit_reward * new_hits.float()

    def _update_rally_result(self):
        super()._update_rally_result()
        newly = self.rally_resolved & ~self._resolved_before
        cfg = self.cfg
        local = self.curr_shuttle_pos_w - self.scene.env_origins
        prev_local = self.prev_shuttle_pos_w - self.scene.env_origins
        net = is_net_fault(prev_local, local, cfg.court)
        out = is_out_of_bounds(local, cfg.court) & (self.last_hitter >= 0)
        hitter = torch.where(self.last_hitter >= 0, self.last_hitter, self.next_hitter)
        landing_side = (local[:, 0] >= cfg.court.net_x).long()

        cause = torch.where(landing_side == hitter, LANDED_OWN, LANDED_OTHER)
        cause = torch.where(self.last_hitter < 0, NO_HIT, cause)
        cause = torch.where(out, OUT, cause)
        cause = torch.where(net, NET, cause)
        cause = torch.where(self.double_hit_fault, DOUBLE_HIT, cause)
        cause = torch.where(self.serve_height_fault, SERVE_HIGH, cause)
        self.end_cause = torch.where(newly, cause, self.end_cause)
        self.end_hits = torch.where(newly, self.hits_by.sum(-1), self.end_hits)
        self.end_steps = torch.where(newly, self.rally_steps, self.end_steps)
        self.end_mask |= newly

        winner = self.rally_winner[:, None]
        won = newly[:, None] & (winner == self._sides) & (self.hits_by > 0)
        lost = newly[:, None] & (winner == 1 - self._sides)
        self.agent_reward_buf += cfg.win_reward * won.float() - cfg.loss_reward * lost.float()

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self.hits_by[env_ids] = 0
        self.rally_steps[env_ids] = 0

    def _rally_log(self) -> dict[str, torch.Tensor]:
        """One value per finished rally; the runner averages them over the whole iteration."""
        mask = self.end_mask
        cause = self.end_cause[mask]
        hits = self.end_hits[mask].float()
        log = {
            "Rally/hits": hits,
            "Rally/length_s": self.end_steps[mask].float() * self.step_dt,
            "Rally/hit_once": (hits >= 1).float(),
            "Rally/returned": (hits >= 2).float(),
        }
        for index, name in enumerate(CAUSES):
            log[f"Rally/end_{name}"] = (cause == index).float()
        return log
