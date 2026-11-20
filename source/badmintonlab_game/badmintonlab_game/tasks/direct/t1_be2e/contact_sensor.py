"""Contact sampling for sensors that capture every physics substep."""

from __future__ import annotations

from collections.abc import Sequence

from isaaclab.sensors import ContactSensor


class Be2eContactSensor(ContactSensor):
    """Skip CUDA index discovery when every environment is due for a sample."""

    def _initialize_impl(self):
        super()._initialize_impl()
        self._buffers_outdated = True

    def reset(self, env_ids: Sequence[int] | None = None):
        super().reset(env_ids)
        self._buffers_outdated = True

    def update(self, dt: float, force_recompute: bool = False):
        if self.cfg.update_period == 0.0 and (force_recompute or self._is_visualizing or self.cfg.history_length > 0):
            # ContactSensor treats a full set of IDs as slice(None). Keep its
            # sampling, force histories and contact timers on the native path.
            self._timestamp += dt
            self._update_buffers_impl(range(self._num_envs))
            self._timestamp_last_update.copy_(self._timestamp)
            self._is_outdated.zero_()
            self._buffers_outdated = False
        else:
            self._buffers_outdated = True
            super().update(dt, force_recompute=force_recompute)

    def _update_outdated_buffers(self):
        # A read between reset and the next physics step can refresh only a subset.
        if self._buffers_outdated:
            super()._update_outdated_buffers()
            self._buffers_outdated = False
