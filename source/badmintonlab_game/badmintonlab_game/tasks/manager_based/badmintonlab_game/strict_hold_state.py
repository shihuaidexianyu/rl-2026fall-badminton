"""S0c站稳训练的逐环境状态与奖励。"""
import math

import torch

PRE, WAIT, HOLD, COMPLETE, FAIL = range(5)
DT = .02
PRE_TICKS = 500
CONFIRM_TICKS = 50
WINDOWS = (6, 20, 60, 120)
WINDOW_TICKS = tuple(50*w for w in WINDOWS)
WINDOW_WEIGHTS = (.4, .3, .2, .1)
REPLAY_WEIGHTS = (.10, .20, .70)
FOOT_MARGIN_N = .1*31.83*9.81


def strict_signals(drift, height, speed, vertical, angular, tilt, feet_force, racket_force, fell):
    feet = feet_force > 3.
    racket = racket_force > 3.
    conditions = dict(drift=drift <= .2, height=height <= .1,
        horizontal_speed=speed <= .1, vertical_speed=vertical <= .1,
        angular_speed=angular <= .2, tilt=tilt <= math.pi/36,
        both_feet=feet.all(-1), racket_clear=~racket, not_fallen=~fell)
    stable = torch.stack(list(conditions.values()), -1).all(-1)
    pieces = [(1-value/limit).clamp(0., 1.) for value, limit in
        ((drift, .2), (height, .1), (speed, .1), (vertical, .1), (angular, .2), (tilt, math.pi/36))]
    quality = (sum(pieces)+feet.float().mean(-1)+(~racket).float())/8.
    margin = quality*torch.exp(-(tilt/(math.pi/60)).square())*(feet_force.amin(-1)/FOOT_MARGIN_N).clamp(0., 1.)
    rate = quality+stable.float()-.5*(1-torch.exp(-(angular/.5).square()))-.5*racket.float()
    rate = torch.where(stable, rate, rate.clamp_max(0.))
    return dict(stable=stable, quality=quality, margin_quality=margin, hold_rate=rate)


class StrictHoldState:
    def __init__(self, num_envs, device, gamma=.999):
        if type(num_envs) is not int or num_envs < 1 or not math.isfinite(gamma) or not 0 < gamma <= 1:
            raise ValueError('环境数必须为正整数，gamma必须在(0,1]')
        self.gamma = gamma
        for name in ('phase', 'tick', 'streak', 'wait_ticks', 'due_tick', 'window_ticks', 'hold_steps', 'bad_ticks'):
            setattr(self, name, torch.zeros(num_envs, device=device, dtype=torch.long))
        self.potential = torch.zeros(num_envs, device=device)
        self.success = torch.zeros(num_envs, device=device, dtype=torch.bool)

    def reset(self, ids, wait_ticks, window_ticks):
        for values, low, high, label in ((wait_ticks, 25, 75, '等待'), (window_ticks, 300, 6000, '保持窗')):
            values = torch.as_tensor(values, device=self.phase.device)
            if values.dtype not in (torch.int, torch.long) or values.ndim > 1:
                raise ValueError(label+'必须为逐环境整数tick')
            if values.ndim == 1 and len(values) != len(ids):
                raise ValueError(label+'必须为逐环境整数tick')
            if not torch.all((values >= low) & (values <= high)):
                raise ValueError(label+'越出冻结范围')
            if label == '保持窗' and not torch.isin(values, torch.tensor(WINDOW_TICKS, device=values.device)).all():
                raise ValueError('保持窗必须为6/20/60/120秒')
        for value in (self.phase, self.tick, self.streak, self.due_tick, self.window_ticks,
                      self.hold_steps, self.bad_ticks, self.potential, self.success):
            value[ids] = 0
        self.wait_ticks[ids] = torch.as_tensor(wait_ticks, device=self.phase.device)
        self.window_ticks[ids] = torch.as_tensor(window_ticks, device=self.phase.device)

    def advance(self, stable, margin_quality, hold_rate, fell, drift, *, enabled=None):
        old = self.phase.clone()
        enabled = torch.ones_like(stable) if enabled is None else enabled
        active = enabled & (old != COMPLETE) & (old != FAIL)
        old_potential = self.potential.clone()
        self.tick += active.long()
        pre = active & (old == PRE)
        waiting = active & (old == WAIT)
        holding = active & (old == HOLD)
        self.streak = torch.where(pre & stable, self.streak+1, torch.where(active, 0, self.streak))
        ready = pre & (self.streak >= CONFIRM_TICKS)
        self.phase[ready] = WAIT
        self.due_tick[ready] = self.tick[ready]+self.wait_ticks[ready]
        start = waiting & stable & (self.tick >= self.due_tick)
        self.phase[start] = HOLD
        self.hold_steps += holding.long()
        self.bad_ticks = torch.where(holding & ~stable, self.bad_ticks+1,
                                     torch.where(active, 0, self.bad_ticks))
        failed = ((pre & ~ready & (self.tick >= PRE_TICKS)) | (waiting & ~stable)
                  | (holding & ((self.bad_ticks > 10) | (drift > .30))) | (active & fell))
        complete = holding & (self.hold_steps >= self.window_ticks) & ~failed
        self.phase[failed] = FAIL
        self.phase[complete] = COMPLETE
        self.success |= complete
        terminal = failed | complete
        self.potential = torch.where(active & ~terminal, margin_quality, torch.where(active, 0., self.potential))
        shaping = torch.where(active, 4*(self.gamma*self.potential-old_potential), 0.)
        base = torch.where(active, hold_rate*DT, 0.)
        penalty = -4*(failed & ~fell).float()-40*(failed & fell).float()
        return base+shaping+penalty, complete
