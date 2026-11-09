"""50Hz恢复状态机：纯torch，可离线测试；不改变父观测缓冲。"""
import torch
from .recovery_spec import PRE_TICKS, CONFIRM_TICKS, RECOVERY_TICKS

PRE, WAIT, PULSE, RECOVER, CONFIRM, HOLD, COMPLETE, FAIL = range(8)
# 0无失败，1预稳定超时，2等待失稳，3摔倒，4恢复超时，5恢复漂移，6保持失稳


class RecoveryState:
    def __init__(self, n, device):
        self.device = device
        for name in ('phase', 'tick', 'streak', 'wait_ticks', 'due_tick', 'push_end',
                     'recovered_tick', 'window_ticks', 'bad_ticks', 'max_bad_ticks',
                     'good_steps', 'reason', 'recovery_steps'):
            setattr(self, name, torch.zeros(n, device=device, dtype=torch.long))
        for name in ('event_success', 'sent', 'fall', 'administrative', 'success'):
            setattr(self, name, torch.zeros(n, device=device, dtype=torch.bool))
        for name in ('potential', 'max_recovery_drift', 'max_nonrecovery_drift'):
            setattr(self, name, torch.zeros(n, device=device))

    def reset(self, ids, wait_ticks, window_ticks):
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor):
                value[ids] = 0
        self.wait_ticks[ids] = wait_ticks
        self.window_ticks[ids] = window_ticks
        self.push_end[ids] = -1
        self.recovered_tick[ids] = -1

    def prepare(self):
        pulse = (self.phase == WAIT) & (self.tick >= self.due_tick)
        self.phase[pulse] = PULSE
        self.sent |= pulse
        return pulse

    def advance(self, stable, quality, fell, drift, height_drift, gamma=.999):
        """输入本控制步终点状态；返回任务奖励、终态、观察窗完成。"""
        old = self.phase.clone()
        old_potential = self.potential.clone()
        self.tick += 1
        recovering = (old == RECOVER) | (old == CONFIRM)
        observing = (self.push_end >= 0) & (old != PULSE)
        post = old == HOLD
        recovery_boundary = recovering | (old == PULSE)
        self.good_steps += (post & stable).long()
        self.bad_ticks = torch.where(post & ~stable, self.bad_ticks+1, 0)
        self.max_bad_ticks = torch.maximum(self.max_bad_ticks, self.bad_ticks)
        self.max_recovery_drift = torch.maximum(self.max_recovery_drift, drift*recovery_boundary)
        self.max_nonrecovery_drift = torch.maximum(self.max_nonrecovery_drift, drift*post)
        eligible = (old == PRE) | recovering
        self.streak = torch.where(eligible & stable, self.streak+1, 0)
        ready = (old == PRE) & (self.streak >= CONFIRM_TICKS)
        self.phase[ready] = WAIT
        self.due_tick[ready] = self.tick[ready]+self.wait_ticks[ready]
        pulse = old == PULSE
        self.push_end[pulse] = self.tick[pulse]
        self.phase[pulse] = RECOVER
        # PULSE结束后进入潜势区；进入/离开使用同一潜势定义。
        self.potential = torch.where(pulse | recovering, quality, 0.)
        restored = recovering & (self.streak >= CONFIRM_TICKS)
        elapsed = self.tick-self.push_end
        restored &= elapsed <= RECOVERY_TICKS
        self.event_success |= restored
        self.recovered_tick[restored] = self.tick[restored]
        self.recovery_steps[restored] = elapsed[restored]
        self.phase[recovering] = torch.where(stable[recovering], CONFIRM, RECOVER)
        self.phase[restored] = HOLD
        self.potential[restored] = 0
        failure = torch.zeros_like(self.reason)
        failure[(old == PRE) & ~ready & (self.tick >= PRE_TICKS)] = 1
        failure[(old == WAIT) & ~stable] = 2
        failure[recovering & ~restored & (elapsed >= RECOVERY_TICKS)] = 4
        failure[recovery_boundary & ((drift > .5) | (height_drift > .2))] = 5
        failure[post & ((self.bad_ticks > 10) | (drift > .30))] = 6
        failure[fell] = 3
        failed = (failure > 0) & (old != FAIL) & (old != COMPLETE)
        # 同步边界失败优先；不能先成功再保留一个漂移越界的成功事件。
        self.event_success[failed & recovering] = False
        self.recovered_tick[failed & recovering] = -1
        self.recovery_steps[failed & recovering] = 0
        self.phase[failed] = FAIL
        self.reason[failed] = failure[failed]
        self.fall |= fell
        self.potential[failed] = 0
        complete = observing & (elapsed >= self.window_ticks) & (self.phase == HOLD)
        self.phase[complete] = COMPLETE
        self.success |= complete
        shaping = 4*(gamma*self.potential-old_potential)
        event = restored.float()*~failed*8*(1-.5*(elapsed.float()/RECOVERY_TICKS).clamp(0,1))
        penalty = -4*(failed & ~fell).float()-40*(failed & fell).float()
        self.last_reward_components=dict(potential=shaping,event=event,failure=penalty)
        reward = shaping+event+penalty
        done = (self.phase == COMPLETE) | (self.phase == FAIL)
        return reward, done, complete

    def rows(self, ids):
        output = []
        for i in ids.detach().cpu().tolist():
            event = bool(self.event_success[i])
            done = int(self.phase[i]) in (COMPLETE, FAIL)
            output.append(dict(id=i, success=bool(self.success[i]), fall=bool(self.fall[i]),
                unfinished=not done, administrative_truncation=bool(self.administrative[i]),
                reason=int(self.reason[i]), elapsed_s=float(self.tick[i])*.02,
                sent=bool(self.sent[i]), events=[dict(success=event,
                    recovery_time_s=float(self.recovery_steps[i])*.02 if event else 3.)],
                hold_good_steps=int(self.good_steps[i]),
                hold_denominator=int(self.window_ticks[i]-self.recovery_steps[i]),
                max_nonrecovery_bad_ticks=int(self.max_bad_ticks[i]),
                max_nonrecovery_drift=float(self.max_nonrecovery_drift[i]),
                max_recovery_drift=float(self.max_recovery_drift[i])))
        return output
