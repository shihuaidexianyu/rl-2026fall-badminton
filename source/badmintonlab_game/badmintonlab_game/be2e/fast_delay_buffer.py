"""Zero-sync pure-GPU ring delay buffer bit-equivalent to Isaac Lab's ``DelayBuffer``.

Pure PyTorch (zero Isaac imports) so unit tests verify parity without starting Isaac Sim.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


class FastDelayBuffer:
    """Zero-sync pure-GPU ring delay buffer bit-equivalent to Isaac Lab's ``DelayBuffer``.

    Isaac Lab's stock ``CircularBuffer`` calls ``self._max_len[0].item()`` twice and
    ``torch.any(...)`` twice on every ``compute()``, triggering ~1,200 CUDA-CPU syncs
    per 50 Hz policy step (5 actuator groups x 3 buffers x 20 substeps x 4 syncs).
    This implementation stores ``max_len`` as a Python ``int`` and relies strictly on
    clamped lag indexing ``minimum(lag, num_pushes - 1)``, which is mathematically
    identical without any host synchronization.
    """

    def __init__(self, history_length: int, batch_size: int, device: str | torch.device):
        self._history_length = max(0, int(history_length))
        self._max_len = self._history_length + 1
        self._batch_size = int(batch_size)
        self._device = device
        self._all_indices = torch.arange(self._batch_size, dtype=torch.long, device=device)
        self._time_lags = torch.zeros(self._batch_size, dtype=torch.long, device=device)
        self._num_pushes = torch.zeros(self._batch_size, dtype=torch.long, device=device)
        self._pointer: int = -1
        self._buffer: torch.Tensor | None = None

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def device(self):
        return self._device

    @property
    def history_length(self) -> int:
        return self._history_length

    @property
    def time_lags(self) -> torch.Tensor:
        return self._time_lags

    def set_time_lag(self, time_lag: int | torch.Tensor, batch_ids: Sequence[int] | None = None) -> None:
        if batch_ids is None:
            batch_ids = slice(None)
        if isinstance(time_lag, int):
            self._time_lags[batch_ids] = max(0, min(time_lag, self._history_length))
        elif isinstance(time_lag, torch.Tensor):
            self._time_lags[batch_ids] = time_lag.to(device=self._device, dtype=torch.long).clamp(
                0, self._history_length
            )
        else:
            raise TypeError(f"Invalid type for time_lag: {type(time_lag)}")

    def reset(self, batch_ids: Sequence[int] | None = None) -> None:
        if batch_ids is None:
            self._num_pushes.zero_()
            if self._buffer is not None:
                self._buffer.zero_()
        else:
            self._num_pushes[batch_ids] = 0
            if self._buffer is not None:
                self._buffer[:, batch_ids] = 0.0

    def compute(self, data: torch.Tensor) -> torch.Tensor:
        if data.device != self._device:
            data = data.to(self._device)
        if self._buffer is None:
            self._pointer = -1
            self._buffer = torch.empty((self._max_len, *data.shape), dtype=data.dtype, device=self._device)
        self._pointer = (self._pointer + 1) % self._max_len
        self._buffer[self._pointer] = data
        self._num_pushes += 1
        valid_lags = torch.minimum(self._time_lags, self._num_pushes - 1)
        idx = torch.remainder(self._pointer - valid_lags, self._max_len)
        return self._buffer[idx, self._all_indices].clone()
