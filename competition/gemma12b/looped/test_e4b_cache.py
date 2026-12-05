"""Check pretrained-compatible E4B depth overrides and open-reader decoding across a sliding boundary."""

import pytest
import torch
from transformers import Gemma4Config, Gemma4TextConfig

from competition.gemma12b.looped.modeling_looped_e4b import LoopedGemma4E4BForConditionalGeneration


@pytest.fixture(scope="module")
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        text = Gemma4TextConfig(
            hidden_size=32,
            head_dim=16,
            global_head_dim=16,
            num_hidden_layers=42,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=64,
            vocab_size=128,
            vocab_size_per_layer_input=128,
            hidden_size_per_layer_input=8,
            num_kv_shared_layers=18,
            layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 7,
            sliding_window=4,
            attention_k_eq_v=False,
        )
        config = Gemma4Config(text_config=text, loop_num_passes=3, loop_gate_rank=4)
        net = LoopedGemma4E4BForConditionalGeneration(config).eval()
        for layer in net.model.language_model.layers[12:24]:
            torch.nn.init.normal_(layer.attention_readers.up_weight, std=0.015)
            torch.nn.init.normal_(layer.mlp_reader.gain.weight, std=0.015)
        return net


@torch.no_grad()
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_cached_continuation_after_sliding_window(model, depth):
    tokens = torch.tensor([[2, 3, 12, 4, 22, 7, 8, 10, 14]])
    full = model(input_ids=tokens, use_cache=False, loop_num_passes=depth).logits
    prefill = model(input_ids=tokens[:, :6], use_cache=True, loop_num_passes=depth)
    cache = prefill.cache
    for i in range(6, tokens.size(1)):
        out = model(input_ids=tokens[:, i : i + 1], cache=cache, loop_num_passes=depth, use_cache=True)
        torch.testing.assert_close(out.logits[:, 0], full[:, i], rtol=1e-4, atol=1e-5)
        cache = out.cache
    assert len(cache.layers) == 42 + (depth - 1) * 12
    for i, layer in enumerate(cache.layers):
        if 24 <= i < 42:
            assert layer.keys is None
        else:
            assert layer.keys.shape[-2] == (3 if layer.is_sliding else tokens.size(1))
    continuation = model.generate(
        tokens[:, :6],
        loop_num_passes=depth,
        max_new_tokens=2,
        do_sample=False,
        eos_token_id=None,
        return_dict_in_generate=True,
    )
    assert len(continuation.cache.layers) == len(cache.layers)
    assert model.config.loop_num_passes == 3
    with pytest.raises(ValueError):
        model(input_ids=tokens[:, :1], cache=cache, use_cache=True, loop_num_passes=(depth % 3) + 1)


def test_activation_checkpointing_preserves_shared_kv_gradients(model):
    tokens = torch.tensor([[2, 3, 12, 4, 22, 7, 8]])
    layers = model.model.language_model.layers
    parameters = [
        layers[22].self_attn.k_proj.weight,
        layers[23].self_attn.v_proj.weight,
        layers[12].attention_readers.up_weight,
        layers[0].per_layer_projection.weight,
    ]
    try:
        model.train()
        model.zero_grad(set_to_none=True)
        model(input_ids=tokens, labels=tokens, use_cache=False).loss.backward()
        expected = [p.grad.clone() for p in parameters]
        assert all(grad.abs().max() > 0 for grad in expected)
        model.zero_grad(set_to_none=True)
        model.activation_checkpointing_enable()
        model(input_ids=tokens, labels=tokens, use_cache=False).loss.backward()
        for reference, p in zip(expected, parameters, strict=True):
            torch.testing.assert_close(p.grad, reference, atol=1e-6, rtol=1e-5)
        with pytest.raises(ValueError, match="non-reentrant"):
            model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": True})
    finally:
        model.activation_checkpointing_disable()
        model.zero_grad(set_to_none=True)
        model.eval()
