"""Check v6 against two independent reads sharing the same K/V."""

import math
from unittest.mock import Mock

import pytest
import torch
from torch.nn import functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

from competition.gemma12b.looped.loop_readers import differential_output, interleave_queries
from competition.gemma12b.looped.modeling_looped_e4b import LoopedGemma4E4BForConditionalGeneration
from competition.gemma12b.looped.test_e4b_cache import tiny_config


def v6_model():
    config = tiny_config("inkling")
    config.inkling_arch_version = "6.0"
    config.loop_num_passes = 2
    config.text_config.num_attention_heads = 8
    config.text_config.num_key_value_heads = 2
    config.text_config.sliding_window = 512
    return LoopedGemma4E4BForConditionalGeneration(config).eval()


@pytest.mark.parametrize("index", [6, 11])
def test_one_call_matches_two_reads_and_gradients(index, monkeypatch):
    torch.manual_seed(410)
    text = v6_model().model.language_model
    layer = text.layers[index]
    attention = layer.self_attn
    second = attention.second_pass_projections
    norm2 = layer.second_pass_norms.input_layernorm
    with torch.no_grad():
        layer.attention_readers.up_weight.normal_(std=0.1)
        second.q_proj.weight.normal_(std=0.04)
        second.lambda_proj.weight.normal_(std=0.2)
        norm2.weight.uniform_(0.75, 1.25)
    state = torch.randn(2, 7, 32, requires_grad=True)
    messages = [torch.randn_like(state, requires_grad=True) for _ in range(2)]
    positions = torch.arange(7).unsqueeze(0)
    rope = text.rotary_emb(state, positions, attention.layer_type)
    mask = torch.ones(2, 1, 7, 7, dtype=torch.bool).tril()
    mask[0, :, 2:, 0] = False
    backend = Mock(wraps=ALL_ATTENTION_FUNCTIONS["sdpa"])
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "sdpa", backend)
    cache = Mock()
    cache.update.side_effect = lambda k, v, *args, **kwargs: (k, v)
    # A combined [3, B, T, H] reduction can change BF16 rounding on short prompts.
    norm_shapes = []
    with norm2.register_forward_pre_hook(lambda _, args: norm_shapes.append(args[0].shape)):
        inputs = layer._read_attention(state, messages, norm2)
    assert norm_shapes == [state.shape] * 4
    actual, _ = attention(inputs, rope, mask, {}, cache=cache)
    backend.assert_called_once()
    cache.update.assert_called_once()
    _, q, k, v, _ = backend.call_args.args
    assert (q.shape[1], k.shape[1], v.shape[1]) == (16, 2, 2)

    def rotate(x):
        return apply_rotary_pos_emb(x, *rope, unsqueeze_dim=2).transpose(1, 2)

    def heads(x):
        return x.unflatten(-1, (-1, attention.head_dim))

    xq, xk, xv = layer.attention_readers(state, messages)
    query = rotate(second.q_norm(heads(second.q_proj(norm2(xq)))))
    ref = rotate(attention.q_norm(heads(attention.q_proj(layer.input_layernorm(state)))))
    key = rotate(second.k_norm(heads(second.k_proj(norm2(xk)))))
    value = attention.v_norm(heads(second.v_proj(norm2(xv)))).transpose(1, 2)

    def read(q):
        return F.scaled_dot_product_attention(q, key, value, attn_mask=mask, scale=1.0, enable_gqa=True).transpose(
            1, 2
        )

    gain = torch.sigmoid(second.lambda_proj(norm2(state)).float() - math.log(3)).unsqueeze(-1)
    expected = second.o_proj(((read(query) - gain * read(ref)) / 0.75).flatten(-2))
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    params = [
        state,
        *messages,
        layer.input_layernorm.weight,
        norm2.weight,
        attention.q_proj.weight,
        attention.q_norm.weight,
        *second.parameters(),
        layer.attention_readers.up_weight,
    ]
    upstream = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, params, upstream)
    baseline = torch.autograd.grad(expected, params, upstream)
    for grad, expected_grad in zip(grads, baseline, strict=True):
        assert grad.norm() > 0
        torch.testing.assert_close(grad, expected_grad, rtol=2e-4, atol=3e-5)


@pytest.mark.parametrize("dim", [256, 512])
def test_initial_local_derivatives(dim):
    torch.manual_seed(46)
    # Use FP64 for the attention Jacobian: the first causal row has an exactly
    # zero query gradient, sensitive to cancellation across 512 channels.
    q = torch.randn(1, 5, 8, dim, dtype=torch.float64, requires_grad=True) * 0.05
    ref = q.detach().clone().requires_grad_()
    k, v = [torch.randn(1, 5, 2, dim, dtype=q.dtype, requires_grad=True) for _ in range(2)]

    def attend(query):
        return F.scaled_dot_product_attention(
            query.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=1.0, is_causal=True, enable_gqa=True
        ).transpose(1, 2)

    original = attend(q)
    paired = differential_output(attend(interleave_queries(q, ref)), torch.zeros(1, 5, 8))
    torch.testing.assert_close(original, paired, rtol=1e-6, atol=1e-6)
    upstream = torch.randn_like(original)
    dq, dk, dv = torch.autograd.grad(original, (q, k, v), upstream)
    actual = torch.autograd.grad(paired, (q, ref, k, v), upstream)
    for grad, target in zip(actual, (4 * dq / 3, -dq / 3, dk, dv), strict=True):
        torch.testing.assert_close(grad, target, rtol=1e-4, atol=3e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Flash SDPA split-KV scheduling")
def test_equal_prefill_preserves_native_rounding_and_both_gradients(monkeypatch):
    torch.manual_seed(16)
    config = tiny_config("inkling")
    config.inkling_arch_version = "6.0"
    config.loop_num_passes = 2
    config.text_config.num_attention_heads = 8
    config.text_config.num_key_value_heads = 2
    config.text_config.head_dim = 256
    config.text_config.sliding_window = 512
    text = LoopedGemma4E4BForConditionalGeneration(config).model.language_model
    layer = text.layers[6].to("cuda", torch.bfloat16)
    attention = layer.self_attn
    bank = attention.second_pass_projections
    state = torch.randn(1, 283, 32, device="cuda", dtype=torch.bfloat16)
    angle = torch.randn(1, 283, 256, device="cuda", dtype=torch.bfloat16)
    rope = angle.cos(), angle.sin()
    backend = Mock(wraps=ALL_ATTENTION_FUNCTIONS["sdpa"])
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "sdpa", backend)
    inputs = layer._read_attention(state, (state, state), layer.second_pass_norms.input_layernorm)
    native = attention(layer.input_layernorm(state), rope, None, {})[0]
    paired = attention(inputs, rope, None, {})[0]
    torch.testing.assert_close(paired, native, rtol=0, atol=0)
    assert [c.args[1].size(1) for c in backend.call_args_list] == [8, 8]
    paired.float().square().mean().backward()
    for weight in (attention.q_proj.weight, bank.q_proj.weight, bank.lambda_proj.weight):
        assert weight.grad.norm().isfinite() and weight.grad.norm() > 0
    with torch.no_grad():
        bank.q_proj.weight.normal_(std=0.01)
        attention(inputs, rope, None, {})
    assert backend.call_count == 3 and backend.call_args.args[1].size(1) == 16


@torch.no_grad()
def test_live_readers_across_real_window():
    torch.manual_seed(17)
    model = v6_model()
    for layer in model.model.language_model.layers[6:24]:
        layer.attention_readers.up_weight.normal_(std=0.01)
        layer.self_attn.second_pass_projections.lambda_proj.weight.normal_(std=0.1)
    tokens = torch.randint(2, 100, (1, 515))
    full = model(input_ids=tokens, use_cache=False).logits
    cache = model(input_ids=tokens[:, :513], use_cache=True).cache
    for i in (513, 514):
        step = model(input_ids=tokens[:, i : i + 1], cache=cache, use_cache=True)
        torch.testing.assert_close(full[:, i], step.logits[:, 0], rtol=1e-4, atol=1e-5)
        cache = step.cache
    assert len(cache.layers) == 60
    active = {i for i, layer in enumerate(cache.layers) if layer.keys is not None}
    assert active == set(range(24)) | set(range(42, 60))
    for i in active:
        layer = cache.layers[i]
        assert layer.keys.shape[-2] == (511 if layer.is_sliding else 515)
    with pytest.raises(ValueError, match="fresh cache"):
        model(input_ids=tokens[:, -1:], cache=cache, use_cache=True, loop_num_passes=1)
