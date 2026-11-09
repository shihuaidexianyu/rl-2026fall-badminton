"""S0c内部严格稳态准备：纯torch状态机，保持父观测和物理定义。"""
import math

import torch

PRE, WAIT, HOLD, COMPLETE, FAIL, TRUNCATED = range(6)
DT = .02
PRE_TICKS = 500
CONFIRM_TICKS = 50
WINDOWS = (6, 20, 60, 120)
WINDOW_TICKS = tuple(50*w for w in WINDOWS)
WINDOW_WEIGHTS = (.4, .3, .2, .1)
REPLAY_WEIGHTS = (.10, .20, .70)
MARGIN_MASS_KG = 31.83
FOOT_MARGIN_N = .1*MARGIN_MASS_KG*9.81
VERSION = 'strict_hold_warmup_v1'


def strict_signals(drift, height, speed, vertical, angular, tilt, feet_force, racket_force, fell):
    """与S0c同阈值；新增连续margin只进入奖励，不改变通过判据。"""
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
    margin = (quality*torch.exp(-(tilt/(math.pi/60)).square())
        *(feet_force.amin(-1)/FOOT_MARGIN_N).clamp(0., 1.))
    rate = quality+stable.float()-.5*(1-torch.exp(-(angular/.5).square()))-.5*racket.float()
    rate = torch.where(stable, rate, rate.clamp_max(0.))
    return dict(stable=stable, quality=quality, margin_quality=margin,
                hold_rate=rate, conditions=conditions)


class StrictHoldState:
    """PRE连续50步→WAIT25–75步→完整保持窗；无施扰或恢复事件。"""

    def __init__(self, n, device, gamma=.999):
        if type(n) is not int or n < 1 or not math.isfinite(gamma) or not 0 < gamma <= 1:
            raise ValueError('环境数必须为正整数，gamma必须在(0,1]')
        self.device, self.gamma = device, gamma
        for name in ('phase', 'tick', 'streak', 'wait_ticks', 'due_tick', 'hold_start_tick',
                     'window_ticks', 'hold_steps', 'good_steps', 'bad_ticks', 'max_bad_ticks', 'reason'):
            setattr(self, name, torch.zeros(n, device=device, dtype=torch.long))
        for name in ('success', 'fall', 'administrative', 'sent'):
            setattr(self, name, torch.zeros(n, device=device, dtype=torch.bool))
        for name in ('potential', 'max_hold_drift'):
            setattr(self, name, torch.zeros(n, device=device))
        self.last_reward_components = {name: torch.zeros(n, device=device)
                                       for name in ('hold', 'potential', 'failure')}
        self.hold_start_tick.fill_(-1)

    def reset(self, ids, wait_ticks, window_ticks):
        for value, low, high, label in ((wait_ticks, 25, 75, '等待'), (window_ticks, 300, 6000, '保持窗')):
            array = torch.as_tensor(value, device=self.device)
            if array.dtype not in (torch.int, torch.long) or array.ndim > 1 or (array.ndim == 1 and len(array) != len(ids)):
                raise ValueError(label+'必须为逐环境整数tick')
            if not torch.all((array >= low) & (array <= high)):
                raise ValueError(label+'越出冻结范围')
            if label == '保持窗' and not torch.isin(array, torch.tensor(WINDOW_TICKS, device=self.device)).all():
                raise ValueError('保持窗必须为6/20/60/120秒')
        for value in vars(self).values():
            if isinstance(value, torch.Tensor):
                value[ids] = 0
        for value in self.last_reward_components.values():
            value[ids] = 0
        self.wait_ticks[ids] = torch.as_tensor(wait_ticks, device=self.device)
        self.window_ticks[ids] = torch.as_tensor(window_ticks, device=self.device)
        self.hold_start_tick[ids] = -1

    def advance(self, stable, margin_quality, hold_rate, fell, drift, *, enabled=None, administrative=None):
        """控制步终点更新；所有终态flush势函数，重复调用不重复支付奖励。"""
        old = self.phase.clone()
        enabled = torch.ones_like(stable) if enabled is None else enabled
        active = enabled & (old != COMPLETE) & (old != FAIL) & (old != TRUNCATED)
        administrative = torch.zeros_like(stable) if administrative is None else administrative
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
        self.hold_start_tick[start] = self.tick[start]
        self.hold_steps += holding.long()
        self.good_steps += (holding & stable).long()
        self.bad_ticks = torch.where(holding & ~stable, self.bad_ticks+1,
                                     torch.where(active, 0, self.bad_ticks))
        self.max_bad_ticks = torch.maximum(self.max_bad_ticks, self.bad_ticks)
        self.max_hold_drift = torch.maximum(self.max_hold_drift, torch.where(holding, drift, 0.))
        failure = torch.zeros_like(self.reason)
        failure[pre & ~ready & (self.tick >= PRE_TICKS)] = 1
        failure[waiting & ~stable] = 2
        failure[holding & ((self.bad_ticks > 10) | (drift > .30))] = 6
        failure[active & fell] = 3
        failed = active & (failure > 0)
        complete = holding & (self.hold_steps >= self.window_ticks) & ~failed
        truncated = active & administrative & ~failed & ~complete
        self.phase[failed] = FAIL
        self.reason[failed] = failure[failed]
        self.fall |= active & fell
        self.phase[complete] = COMPLETE
        self.success |= complete
        self.phase[truncated] = TRUNCATED
        self.administrative |= truncated
        terminal = failed | complete | truncated
        self.potential = torch.where(active & ~terminal, margin_quality, torch.where(active, 0., self.potential))
        shaping = torch.where(active, 4*(self.gamma*self.potential-old_potential), 0.)
        # PRE/WAIT也支付严格保持回报；保持窗分母仅从HOLD开始。
        base = torch.where(active, hold_rate*DT, 0.)
        penalty = -4*(failed & ~fell).float()-40*(failed & fell).float()
        self.last_reward_components = dict(hold=base, potential=shaping, failure=penalty)
        done = enabled & ((self.phase == COMPLETE) | (self.phase == FAIL) | (self.phase == TRUNCATED))
        return base+shaping+penalty, done, complete

    def rows(self, ids):
        output = []
        for i in ids.detach().cpu().tolist():
            phase = int(self.phase[i])
            output.append(dict(id=i, success=bool(self.success[i]), fall=bool(self.fall[i]),
                unfinished=phase not in (COMPLETE, FAIL), administrative_truncation=bool(self.administrative[i]),
                reason=int(self.reason[i]), elapsed_s=int(self.tick[i])*DT,
                phase=phase, hold_start_tick=int(self.hold_start_tick[i]), hold_steps=int(self.hold_steps[i]),
                hold_good_steps=int(self.good_steps[i]), hold_denominator=int(self.window_ticks[i]),
                max_nonrecovery_bad_ticks=int(self.max_bad_ticks[i]),
                max_nonrecovery_drift=float(self.max_hold_drift[i]), events=[], sent=False,
                physical_ticks=0, perturbation_count=0, recovery_event_count=0,
                recovery_reward=0., curriculum_passed=False, safe_promotion_allowed=False))
        return output
