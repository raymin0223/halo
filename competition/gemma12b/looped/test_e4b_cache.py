"""Check pretrained-compatible E4B depth overrides and recurrent cached decoding."""

from contextlib import ExitStack
from copy import deepcopy

import pytest
import torch
from transformers import Gemma4Config, Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

from competition.gemma12b.looped.modeling_looped_e4b import LoopedGemma4E4BForConditionalGeneration


def tiny_config(variant):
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
    return Gemma4Config(text_config=text, loop_num_passes=3, loop_variant=variant, loop_gate_rank=4)


@pytest.fixture(scope="module")
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        config = tiny_config("inkling")
        net = LoopedGemma4E4BForConditionalGeneration(config).eval()
        for layer in net.model.language_model.layers[12:24]:
            torch.nn.init.normal_(layer.attention_readers.up_weight, std=0.015)
            torch.nn.init.normal_(layer.mlp_reader.gain.weight, std=0.015)
        return net


@pytest.fixture(scope="module")
def dory_model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        return LoopedGemma4E4BForConditionalGeneration(tiny_config("dory")).eval()


@pytest.fixture(scope="module")
def open_dory(dory_model):
    model = deepcopy(dory_model)
    with torch.no_grad():
        model.model.language_model.loop_gate.fill_(0.8)
    return model


@torch.no_grad()
@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("fixture", ["model", "open_dory"])
def test_cached_continuation_after_sliding_window(request, fixture, depth):
    model = request.getfixturevalue(fixture)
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


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dory_zero_gate_matches_stock_at_all_depths(dory_model, dtype):
    model = deepcopy(dory_model).to(dtype)
    base = Gemma4ForConditionalGeneration(deepcopy(model.config)).to(dtype).eval()
    dory_weights = dict(model.state_dict())
    assert dory_weights.pop("model.language_model.loop_gate").item() == 0
    base.load_state_dict(dory_weights, strict=True)
    tokens = torch.tensor([[2, 3, 12, 4, 22]])
    expected = base(input_ids=tokens, use_cache=False).logits
    for depth in (1, 2, 3):
        actual = model(input_ids=tokens, use_cache=False, loop_num_passes=depth).logits
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_dory_gate_receives_gradient_at_zero_and_changes_next_inputs(dory_model, open_dory):
    tokens = torch.tensor([[2, 3, 12, 4, 22]])
    gate = dory_model.model.language_model.loop_gate
    assert gate.item() == 0
    loss = dory_model(input_ids=tokens, labels=tokens, use_cache=False, loop_num_passes=3).loss
    (gradient,) = torch.autograd.grad(loss, gate)
    assert gradient.isfinite() and gradient.abs() > 0

    layers = open_dory.model.language_model.layers
    starts, ends, suffix = [], [], []
    with ExitStack() as hooks:
        hooks.enter_context(layers[12].register_forward_pre_hook(lambda _, args: starts.append(args[0])))
        hooks.enter_context(layers[23].register_forward_hook(lambda _, args, out: ends.append(out)))
        hooks.enter_context(layers[24].register_forward_pre_hook(lambda _, args: suffix.append(args[0])))
        with torch.no_grad():
            open_dory(input_ids=tokens, use_cache=False, loop_num_passes=3)
    assert len(starts) == len(ends) == 3
    anchor = starts[0]
    radius = anchor.norm(dim=-1, keepdim=True)
    strength = 0.5 * torch.tanh(open_dory.model.language_model.loop_gate)
    for start, previous in zip(starts[1:], ends[:-1], strict=True):
        expected = radius * torch.nn.functional.normalize(
            anchor + strength * radius * torch.nn.functional.normalize(previous, dim=-1), dim=-1
        )
        torch.testing.assert_close(start, expected)
        torch.testing.assert_close(start.norm(dim=-1, keepdim=True), radius)
        assert not torch.equal(start, anchor)
    assert torch.equal(suffix[0], ends[-1])


@pytest.mark.parametrize("checkpointing", [False, True])
def test_dory_last_pass_backprop_preserves_forward_and_live_anchor(open_dory, checkpointing):
    model = deepcopy(open_dory).train()
    tokens = torch.tensor([[2, 3, 12, 4, 22, 7]])
    text = model.model.language_model
    layers = text.layers
    if checkpointing:
        model.activation_checkpointing_enable()
    assert model.config.loop_backprop_passes == 0
    with torch.no_grad():
        full = model(input_ids=tokens, use_cache=False).logits

    anchors, core_outputs = [], []
    with ExitStack() as hooks:
        hooks.enter_context(layers[11].register_forward_hook(lambda _, args, out: anchors.append(out)))
        hooks.enter_context(layers[23].register_forward_hook(lambda _, args, out: core_outputs.append(out)))
        out = model(input_ids=tokens, labels=tokens, use_cache=False, loop_backprop_passes=1)

    torch.testing.assert_close(out.logits, full, rtol=0, atol=0)
    assert model.config.loop_backprop_passes == 0
    assert [h.requires_grad for h in core_outputs] == [False, False, True]
    gradients = torch.autograd.grad(
        out.loss,
        (
            anchors[0],
            layers[12].self_attn.q_proj.weight,
            layers[23].self_attn.k_proj.weight,
            layers[24].self_attn.q_proj.weight,
            text.per_layer_model_projection.weight,
            text.loop_gate,
        ),
    )
    assert all(g.isfinite().all() and g.abs().max() > 0 for g in gradients)


def test_dory_backprop_budget_survives_saving_and_can_be_overridden(open_dory, tmp_path):
    model = deepcopy(open_dory)
    model.set_loop_backprop_passes(1)
    model.save_pretrained(tmp_path)
    loaded = LoopedGemma4E4BForConditionalGeneration.from_pretrained(tmp_path)
    assert loaded.config.loop_backprop_passes == 1
    tokens = torch.tensor([[2, 3, 12, 4, 22]])
    layer = loaded.model.language_model.layers[23]
    tracked = []
    with layer.register_forward_hook(lambda _, args, out: tracked.append(out.requires_grad)):
        loaded(input_ids=tokens, use_cache=False)
        assert tracked == [False, False, True]
        tracked.clear()
        loaded(input_ids=tokens, use_cache=False, loop_backprop_passes=2)
        assert tracked == [False, True, True]
        tracked.clear()
        loaded(input_ids=tokens, use_cache=False, loop_num_passes=1)
        assert tracked == [True]


@pytest.mark.parametrize("checkpointing", [False, True])
def test_inkling_last_pass_reads_detached_messages_with_live_readers(model, checkpointing):
    model = deepcopy(model).train()
    layers = model.model.language_model.layers
    tokens = torch.tensor([[2, 3, 12, 4, 22, 7]])
    if checkpointing:
        model.activation_checkpointing_enable()
    with torch.no_grad():
        full = model(input_ids=tokens, use_cache=False).logits

    anchors, states, messages = [], [], []
    with ExitStack() as hooks:
        hooks.enter_context(layers[11].register_forward_hook(lambda _, args, out: anchors.append(out)))
        hooks.enter_context(layers[12].register_forward_pre_hook(lambda _, args: messages.append(args[2:])))
        hooks.enter_context(layers[23].register_forward_hook(lambda _, args, out: states.append(out[0])))
        out = model(input_ids=tokens, labels=tokens, use_cache=False, loop_backprop_passes=1)

    torch.testing.assert_close(out.logits, full, rtol=0, atol=0)
    assert [state.requires_grad for state in states] == [False, False, True]
    assert all(value.norm() > 0 and not value.requires_grad for value in messages[-1])
    gradients = torch.autograd.grad(
        out.loss,
        (
            anchors[0],
            layers[12].attention_readers.up_weight,
            layers[12].mlp_reader.gain.weight,
            layers[23].self_attn.k_proj.weight,
            layers[24].self_attn.q_proj.weight,
        ),
    )
    assert all(g.isfinite().all() and g.abs().max() > 0 for g in gradients)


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
