"""Token-local readers shared by the training and serving implementations."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def interleave_queries(query, reference):
    """Keep each (new, reference) pair in the same contiguous GQA group."""
    return torch.stack((query, reference), dim=-2).flatten(-3, -2)


def differential_output(context, logits, *, paired=True):
    """Combine adjacent query heads in FP32 before the single output projection."""
    gain = torch.sigmoid(logits.float() - math.log(3.0)).unsqueeze(-1)
    if paired:
        new = context[..., 0::2, :].float()
        reference = context[..., 1::2, :].float()
    else:
        new = reference = context.float()
    if context.dtype == torch.float32:
        # Write the same fixed-denominator formula as a correction so that
        # equal FP32 inputs at the prior survive without a multiply/divide round trip.
        return new + torch.addcmul(0.25 * new, gain, reference, value=-1) / 0.75
    return (torch.addcmul(new, gain, reference, value=-1) / 0.75).to(context.dtype)


def _dory_unit(x):
    """Normalize each recurrent state in FP32 before returning it to the model dtype."""
    return F.normalize(x.float(), dim=-1, eps=1e-12).to(x.dtype)


def dory_gated_input(anchor, previous, gate):
    """Mix the previous pass into the next input at the anchor's per-token scale."""
    x = anchor.float()
    radius = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    carry = _dory_unit(previous.float())
    mixed = x + (0.5 * gate.float().tanh()) * radius * carry
    # Cancel the anchor's FP32 normalization round-trip error at zero gate.
    displacement = radius * _dory_unit(mixed) - radius * _dory_unit(x)
    return (x + displacement).to(anchor.dtype)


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


class PackedMessageReaders(nn.Module):
    """Independent token-local message readers with a leading attention-stream axis."""

    def __init__(self, hidden_size, streams, rank=64, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.query = nn.Parameter(torch.zeros(streams, hidden_size))
        self.down_weight = nn.Parameter(torch.empty(streams, rank, 2 * hidden_size))
        self.up_weight = nn.Parameter(torch.zeros(streams, 2 * hidden_size, rank))
        self.up_bias = nn.Parameter(torch.zeros(streams, 2 * hidden_size))
        with torch.no_grad():
            for weight in self.down_weight.unbind():
                nn.init.xavier_uniform_(weight)

    def forward(self, u, messages):
        streams, width = self.query.shape
        with torch.autocast(device_type=u.device.type, enabled=False):
            values = torch.stack(messages, dim=-2).reshape(-1, 2, width).float()
            keys = F.rms_norm(values, (width,), eps=self.eps)
            logits = F.linear(keys, self.query.float()).permute(2, 0, 1)
            probs = (logits * width**-0.5).softmax(-1)
            msg = probs[:, :, :1] * values[:, 0] + probs[:, :, 1:] * values[:, 1]
            state = u.reshape(-1, width).float()
            dest_norm = F.rms_norm(state, (width,), eps=self.eps).expand(streams, -1, -1)
            msg_norm = F.rms_norm(msg, (width,), eps=self.eps)
            pair = torch.cat((dest_norm, msg_norm), dim=-1)
            hidden = torch.bmm(pair, self.down_weight.float().transpose(1, 2))
            heads = torch.bmm(hidden, self.up_weight.float().transpose(1, 2)) + self.up_bias.float()[:, None]
            gain, forget = heads.tanh().chunk(2, dim=-1)
            result = (1 - forget) * state + gain * msg
        return result.reshape(streams, *u.shape).to(u.dtype)
