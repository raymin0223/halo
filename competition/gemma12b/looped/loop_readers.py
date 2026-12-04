"""Token-local readers shared by the training and serving implementations."""

import torch
from torch import nn
from torch.nn import functional as F


def dory_unit(x):
    """Normalize each recurrent state in FP32 before returning it to the model dtype."""
    return F.normalize(x.float(), dim=-1, eps=1e-12).to(x.dtype)


def dory_loop_input(anchor, previous, *, unit_boundary, first):
    if unit_boundary:
        return dory_unit(anchor.float() + previous.float()).to(anchor.dtype)
    if first:
        return anchor
    return _legacy_dory_input(anchor, previous)


def _legacy_dory_input(anchor, previous):
    """Inject the anchor and previous-state directions at the native Gemma residual scale."""
    x = anchor.float()
    radius = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    # Both inputs have unit length in Dory's nGPT. Gemma stores unconstrained residuals.
    direction = x / radius.clamp_min(1e-12) + F.normalize(previous.float(), dim=-1, eps=1e-12)
    return (radius * F.normalize(direction, dim=-1, eps=1e-12)).to(anchor.dtype)


class _FloatLinear(nn.Linear):
    def forward(self, x):
        return F.linear(x.float(), self.weight.float(), self.bias.float() if self.bias is not None else None)


class MessageReader(nn.Module):
    def __init__(self, hidden_size, rank=64, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.query = nn.Parameter(torch.zeros(hidden_size))
        self.down = _FloatLinear(2 * hidden_size, rank, bias=False)
        self.gain = _FloatLinear(rank, hidden_size)
        self.forget = _FloatLinear(rank, hidden_size)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.zeros_(self.query)
        nn.init.xavier_uniform_(self.down.weight)
        for head in (self.gain, self.forget):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, u, messages):
        with torch.autocast(device_type=u.device.type, enabled=False):
            values = torch.stack(messages, dim=-2).float()
            width = (u.shape[-1],)
            keys = F.rms_norm(values, width, eps=self.eps)
            weights = ((keys @ self.query.float()) * width[0] ** -0.5).softmax(dim=-1)
            m = (values * weights.unsqueeze(-1)).sum(dim=-2)
            features = torch.cat((F.rms_norm(u.float(), width, eps=self.eps), F.rms_norm(m, width, eps=self.eps)), -1)
            z = self.down(features)
            mixed = (1 - self.forget(z).tanh()) * u.float() + self.gain(z).tanh() * m
            return mixed.to(u.dtype)
