"""Research-only two-input V8 policy. The receive command changes only the action head."""
import torch
from torch import nn
from badmintonlab_game.be2e_v3.e2e_gru_policy import V3EndToEndGRUPolicyExport


class CommandFusion(nn.Module):
    def __init__(self, fusion):
        super().__init__()
        self.first = fusion[0]
        self.tail = fusion[1:]
        self.register_buffer("shift", torch.zeros(1, self.first.out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.tail(self.first(x) + self.shift)


class ReceiveCommandPolicy(nn.Module):
    def __init__(self, core, column):
        super().__init__()
        self.actor = V3EndToEndGRUPolicyExport(core)
        self.actor.fusion_head = CommandFusion(self.actor.fusion_head)
        self.register_buffer("column", column)

    def forward(self, raw: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        # c=0 is native, c=1 asks for an earlier contact. A batch of columns
        # allows independent parameter-space exploration on parallel courts.
        self.actor.fusion_head.shift = command.reshape(-1, 1) * self.column
        return self.actor(raw)
