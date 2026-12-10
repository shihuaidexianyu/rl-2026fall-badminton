"""Trainable state-dependent joint residual on top of a frozen recurrent V8 actor."""
import torch
from torch import nn

from badmintonlab_game.be2e_v2.ready_anchor import HEAD_JOINT_INDICES, UPPER_JOINT_INDICES
from badmintonlab_game.be2e_v3.e2e_gru_policy import V3EndToEndGRUPolicyExport


class ReceiveResidual(nn.Module):
    def __init__(self, input_dim=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 32), nn.Tanh(), nn.Linear(32, 23))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        scale = torch.full((23,), 0.09)
        scale[list(UPPER_JOINT_INDICES)] = 0.14
        scale[list(HEAD_JOINT_INDICES)] = 0
        self.register_buffer("scale", scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).tanh() * self.scale


class ResidualFusion(nn.Module):
    def __init__(self, native, residual):
        super().__init__()
        self.native = native
        self.residual = residual
        self.register_buffer("command", torch.zeros(1, 1))
        self.register_buffer("noise", torch.zeros(1, 23))
        self.register_buffer("state", torch.zeros(1, 512))
        self.register_buffer("mean", torch.zeros(1, 23))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.state = x
        self.mean = self.residual(x)
        return self.native(x) + self.command * (self.mean + self.noise)


class StateReceivePolicy(nn.Module):
    def __init__(self, core, residual):
        super().__init__()
        self.actor = V3EndToEndGRUPolicyExport(core)
        self.actor.fusion_head = ResidualFusion(self.actor.fusion_head, residual)

    @torch.jit.export
    def explore(self, raw: torch.Tensor, command: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        self.actor.fusion_head.command = command.reshape(-1, 1)
        self.actor.fusion_head.noise = noise
        return self.actor(raw)

    def forward(self, raw: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        return self.explore(raw, command, raw.new_zeros((1, 23)))
