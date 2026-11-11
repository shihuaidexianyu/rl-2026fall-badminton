"""执行器专用环形缓冲：保持Isaac Lab读取语义，移除逐tick的GPU标量同步。"""
from collections.abc import Sequence

import torch
from isaaclab.utils.buffers import CircularBuffer


class ActuatorCircularBuffer(CircularBuffer):
    """reset 只在 CPU 上登记待填充的环境，下一次 append 用新数据填满它们的历史；读取语义与原 CircularBuffer 一致。"""

    def __init__(self, max_len: int, batch_size: int, device: str):
        super().__init__(max_len, batch_size, device)
        self._capacity = max_len
        self._pending_reset_batches: list = [slice(None)]

    @property
    def max_length(self) -> int:
        return self._capacity

    def reset(self, batch_ids: Sequence[int] | slice | None = None):
        super().reset(batch_ids)
        if batch_ids is None or isinstance(batch_ids, slice):
            self._pending_reset_batches.append(slice(None) if batch_ids is None else batch_ids)
        elif len(batch_ids):
            self._pending_reset_batches.append(
                batch_ids.clone() if isinstance(batch_ids, torch.Tensor) else list(batch_ids))

    def append(self, data: torch.Tensor):
        data = data.to(self._device)
        if self._buffer is None:
            self._buffer = torch.empty((self._capacity, *data.shape), dtype=data.dtype, device=self._device)
        self._pointer = (self._pointer + 1) % self._capacity
        self._buffer[self._pointer] = data
        for ids in self._pending_reset_batches:
            self._buffer[:, ids] = data[ids]
        self._pending_reset_batches.clear()
        self._num_pushes += 1

    def __getitem__(self, key: torch.Tensor) -> torch.Tensor:
        valid_keys = torch.minimum(key, self._num_pushes - 1)
        indices = torch.remainder(self._pointer - valid_keys, self._capacity)
        return self._buffer[indices, self._ALL_INDICES]
