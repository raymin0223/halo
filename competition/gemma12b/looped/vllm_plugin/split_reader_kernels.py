"""Batched Inkling message reads and controller gates for Gemma attention inputs."""

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _differential_heads(CONTEXT, LOGITS, OUTPUT, DIM: tl.constexpr, PRIOR: tl.constexpr):
    head = tl.program_id(0)
    channels = tl.arange(0, DIM)
    start = head * 2 * DIM
    new = tl.load(CONTEXT + start + channels).to(tl.float32)
    reference = tl.load(CONTEXT + start + DIM + channels).to(tl.float32)
    # Match the FP32 sigmoid and separate multiply/subtract rounding in HF.
    logit = tl.load(LOGITS + head).to(tl.float32)
    gain = libdevice.rcp_rn(1.0 + libdevice.exp(PRIOR - logit))
    tl.store(OUTPUT + head * DIM + channels, (new - gain * reference) / 0.75)


def serve_differential_output(context, logits, head_dim):
    """Fuse the sigmoid and FP32 difference directly into WO's native-width input."""
    result = context.new_empty((context.shape[0], logits.shape[-1] * head_dim))
    _differential_heads[(logits.numel(),)](
        context.contiguous(), logits.contiguous(), result, head_dim, math.log(3.0), enable_fp_fusion=False
    )
    return result


@triton.jit(do_not_specialize=["rows"], do_not_specialize_on_alignment=["rows"])
def _read_pair(U, B, C, QUERY, PAIR, MSG, rows, WIDTH: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    stream = tl.program_id(1)
    d = tl.arange(0, BLOCK)
    valid = d < WIDTH
    u = tl.load(U + row * WIDTH + d, valid, 0).to(tl.float32)
    b = tl.load(B + row * WIDTH + d, valid, 0).to(tl.float32)
    c = tl.load(C + row * WIDTH + d, valid, 0).to(tl.float32)
    query = tl.load(QUERY + stream * WIDTH + d, valid, 0).to(tl.float32)
    b_key = b * tl.rsqrt(tl.sum(b * b, 0) / WIDTH + EPS)
    c_key = c * tl.rsqrt(tl.sum(c * c, 0) / WIDTH + EPS)
    b_score = tl.sum(b_key * query, 0) * (WIDTH**-0.5)
    c_score = tl.sum(c_key * query, 0) * (WIDTH**-0.5)
    peak = tl.maximum(b_score, c_score)
    b_exp = tl.exp(b_score - peak)
    c_exp = tl.exp(c_score - peak)
    total = b_exp + c_exp
    message = (b_exp / total) * b + (c_exp / total) * c
    out = stream * rows + row
    tl.store(MSG + out * WIDTH + d, message, valid)
    u_norm = u * tl.rsqrt(tl.sum(u * u, 0) / WIDTH + EPS)
    m_norm = message * tl.rsqrt(tl.sum(message * message, 0) / WIDTH + EPS)
    tl.store(PAIR + out * (2 * WIDTH) + d, u_norm, valid)
    tl.store(PAIR + out * (2 * WIDTH) + WIDTH + d, m_norm, valid)


@triton.jit(do_not_specialize=["rows"], do_not_specialize_on_alignment=["rows"])
def _blend(U, MSG, HEADS, BIAS, MIXED, rows, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    stream = tl.program_id(1)
    d = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    valid = d < WIDTH
    out = stream * rows + row
    gain = tl.load(HEADS + out * (2 * WIDTH) + d, valid, 0) + tl.load(BIAS + stream * (2 * WIDTH) + d, valid, 0)
    forget = tl.load(HEADS + out * (2 * WIDTH) + WIDTH + d, valid, 0) + tl.load(
        BIAS + stream * (2 * WIDTH) + WIDTH + d, valid, 0
    )
    dest = tl.load(U + row * WIDTH + d, valid, 0).to(tl.float32)
    msg = tl.load(MSG + out * WIDTH + d, valid, 0)
    value = (1.0 - libdevice.tanh(forget)) * dest + libdevice.tanh(gain) * msg
    tl.store(MIXED + out * WIDTH + d, value, valid)


def serve_reader_inputs(bank, u, messages, norm):
    """Return [stream, ..., hidden] using one native Gemma input norm over all streams."""
    streams, width = bank.query.shape
    rows = u.numel() // width
    u = u.contiguous()
    pair = u.new_empty((streams, rows, 2 * width), dtype=torch.float32)
    message = u.new_empty((streams, rows, width), dtype=torch.float32)
    _read_pair[(rows, streams)](
        u,
        messages[0].contiguous(),
        messages[1].contiguous(),
        bank.query,
        pair,
        message,
        rows,
        width,
        bank.eps,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    hidden = torch.bmm(pair, bank.down_weight.float().transpose(1, 2))
    heads = torch.bmm(hidden, bank.up_weight.float().transpose(1, 2))
    mixed = torch.empty_like(message, dtype=u.dtype)
    _blend[(rows, streams, triton.cdiv(width, 256))](
        u,
        message,
        heads,
        bank.up_bias,
        mixed,
        rows,
        width,
        256,
        enable_fp_fusion=False,
    )
    # Match the installed attention backend's weight precision and reduction order.
    return norm(mixed.view(-1, width)).view(streams, *u.shape)
