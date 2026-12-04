"""Compare independent readers with packed training weights and the serving kernels."""

# The serving kernel uses Triton only on GPU installations.
# ruff: noqa: PLC0415
import pytest
import torch
from torch import nn

from competition.gemma12b.looped.loop_readers import MessageReader, PackedMessageReaders


def readers(streams, width, rank, device, dtype):
    bank = PackedMessageReaders(width, streams, rank).to(device, dtype)
    refs = nn.ModuleList(MessageReader(width, rank) for _ in range(streams)).to(device, dtype)
    with torch.no_grad():
        bank.query.normal_(std=0.7)
        bank.up_bias.normal_(std=0.1)
        bank.up_weight.normal_(std=0.07)
        for i, reader in enumerate(refs):
            reader.query.copy_(bank.query[i])
            reader.down.weight.copy_(bank.down_weight[i])
            reader.gain.weight.copy_(bank.up_weight[i, :width])
            reader.forget.weight.copy_(bank.up_weight[i, width:])
            reader.gain.bias.copy_(bank.up_bias[i, :width])
            reader.forget.bias.copy_(bank.up_bias[i, width:])
    return bank, refs


@pytest.mark.parametrize("streams", [2, 3])
def test_packed_forward_and_credit_match_independent_readers(streams):
    torch.manual_seed(7)
    width, rank = 40, 8
    bank, refs = readers(streams, width, rank, "cpu", torch.float32)
    inputs = [torch.randn(2, 5, width, requires_grad=True) for _ in range(3)]
    separate = [x.detach().clone().requires_grad_() for x in inputs]
    y = bank(inputs[0], inputs[1:])
    ref = torch.stack([reader(separate[0], separate[1:]) for reader in refs])
    torch.testing.assert_close(y, ref)
    grad = torch.randn_like(y)
    ref.backward(grad)
    y.backward(grad)
    for x, x_ref in zip(inputs, separate, strict=True):
        torch.testing.assert_close(x.grad, x_ref.grad)
    for i, reader in enumerate(refs):
        torch.testing.assert_close(bank.query.grad[i], reader.query.grad)
        torch.testing.assert_close(bank.down_weight.grad[i], reader.down.weight.grad)
        torch.testing.assert_close(bank.up_weight.grad[i, :width], reader.gain.weight.grad)
        torch.testing.assert_close(bank.up_weight.grad[i, width:], reader.forget.weight.grad)
        torch.testing.assert_close(bank.up_bias.grad[i, :width], reader.gain.bias.grad)
        torch.testing.assert_close(bank.up_bias.grad[i, width:], reader.forget.bias.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA serving kernels")
@pytest.mark.parametrize("streams", [2, 3])
@torch.inference_mode()
def test_serving_readers_use_actual_open_gates(streams):
    from competition.gemma12b.looped.vllm_plugin.split_reader_kernels import serve_reader_inputs

    torch.manual_seed(51)
    width, rank = 3840, 64
    bank, refs = readers(streams, width, rank, "cuda", torch.bfloat16)
    norm = nn.RMSNorm(width, eps=1e-6).to("cuda", torch.bfloat16)
    msg = [torch.randn(15, width, device="cuda") for _ in range(2)]
    u = torch.randn(15, width, device="cuda", dtype=torch.bfloat16)
    actual = serve_reader_inputs(bank, u, msg, norm)
    reference = torch.stack([norm(reader(u, msg)) for reader in refs])
    torch.testing.assert_close(actual, reference, rtol=0.016, atol=0.008)
    assert (actual[0] - actual[-1]).abs().amax() > 0.1
    bank.up_weight.zero_()
    bank.up_bias.zero_()
    torch.testing.assert_close(serve_reader_inputs(bank, u, msg, norm), norm(u).expand_as(actual), rtol=0, atol=0)
