"""执行器专用环形缓冲：保持Isaac Lab读取语义，移除逐tick的GPU标量同步。"""
from collections.abc import Sequence

import torch
from isaaclab.utils.buffers import CircularBuffer


class ActuatorCircularBuffer(CircularBuffer):
    """reset在CPU登记待填充组；append首次填充全部历史，与原实现一致。

    继承原buffer/current_length接口供冻结初态与诊断读取。仅支持通过reset
    改变空状态，调用方不得直接修改私有_num_pushes。
    """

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
        if data.shape[0] != self.batch_size:
            raise ValueError(f'Expected batch size {self.batch_size}, received {data.shape[0]}')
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
        if len(key) != self.batch_size:
            raise ValueError(f'Expected {self.batch_size} lag indices, received {len(key)}')
        if self._buffer is None or self._pending_reset_batches:
            raise RuntimeError('Attempting to retrieve data on an empty circular buffer. Please append data first.')
        valid_keys = torch.minimum(key, self._num_pushes - 1)
        indices = torch.remainder(self._pointer - valid_keys, self._capacity)
        return self._buffer[indices, self._ALL_INDICES]
