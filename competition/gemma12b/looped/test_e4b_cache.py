"""Check pretrained-compatible E4B depth overrides and recurrent cached decoding."""

from contextlib import ExitStack
from copy import deepcopy

import pytest
import torch
from transformers import Gemma4Config, Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

from competition.gemma12b.looped.inkling_layout import (
    ATTENTION_NORMS,
    ATTENTION_PROJECTIONS,
    BLOCK_NORMS,
    PLE_LAYER_MODULES,
)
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
def inkling_v2(model):
    config = deepcopy(model.config)
    config.inkling_arch_version = "2.0"
    config.loop_num_passes = 2
    net = LoopedGemma4E4BForConditionalGeneration(config).eval()
    result = net.load_state_dict(model.state_dict(), strict=False)
    added_layers = tuple(f"model.language_model.layers.{i}." for i in range(6, 12))
    new_readers = {
        name
        for name in net.state_dict()
        if name.startswith(added_layers) and (".attention_readers." in name or ".mlp_reader." in name)
    }
    assert result.unexpected_keys == []
    assert set(result.missing_keys) == new_readers and len(new_readers) == 60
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
@pytest.mark.parametrize(
    ("fixture", "depth"),
    [(name, passes) for name in ("model", "open_dory") for passes in (1, 2, 3)]
    + [("inkling_v2", 1), ("inkling_v2", 2)],
)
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
    recurrent = 18 if fixture == "inkling_v2" else 12
    assert len(cache.layers) == 42 + (depth - 1) * recurrent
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
    assert model.config.loop_num_passes == (2 if fixture == "inkling_v2" else 3)
    with pytest.raises(ValueError):
        model(input_ids=tokens[:, :1], cache=cache, use_cache=True, loop_num_passes=1 if depth > 1 else 2)


@pytest.mark.parametrize(("fixture", "core_start"), [("model", 12), ("inkling_v2", 6)])
def test_all_inkling_core_layers_write_then_read_messages(request, fixture, core_start):
    model = request.getfixturevalue(fixture)
    tokens = torch.tensor([[2, 3, 12, 4, 22, 7]])
    visits, writers, readers = [], {}, {}
    layers = model.model.language_model.layers

    def record(index, args, output):
        visits.append(index)
        if core_start <= index < 24:
            delta = output[1]
            if delta is None:
                readers[index] = args[2:]
            else:
                writers[index] = delta

    with ExitStack() as hooks, torch.no_grad():
        for i, layer in enumerate(layers):
            hooks.enter_context(layer.register_forward_hook(lambda _, args, out, i=i: record(i, args, out)))
        model(input_ids=tokens, use_cache=False, loop_num_passes=2)
    core = list(range(core_start, 24))
    assert visits == list(range(core_start)) + core * 2 + list(range(24, 42))
    assert list(writers) == list(readers) == core
    midpoint = len(core) // 2
    expected = (sum(writers[i] for i in core[:midpoint]), sum(writers[i] for i in core[midpoint:]))
    for messages in readers.values():
        torch.testing.assert_close(messages, expected, rtol=0, atol=0)


def test_inkling_v2_rejects_third_pass(inkling_v2):
    with pytest.raises(ValueError, match="between 1 and 2"):
        inkling_v2.set_loop_passes(3)


@pytest.mark.parametrize("version", ["3.0", "4.0", "5.0", "6.0"])
def test_separate_second_pass_attention_learns_independently(tmp_path, monkeypatch, version):
    config = tiny_config("inkling")
    config.inkling_arch_version = version
    config.loop_num_passes = 2
    model = LoopedGemma4E4BForConditionalGeneration(config)
    model.activation_checkpointing_enable()
    text = model.model.language_model
    layers = text.layers
    core = layers[6:24]
    separate_norms = version in ("4.0", "5.0", "6.0")
    if version in ("5.0", "6.0"):
        assert not getattr(model.config, "inkling_pass_specific_ple", False)
        assert not hasattr(text, "second_pass_embed_tokens_per_layer")
        assert not hasattr(text, "second_pass_per_layer_model_projection")
        assert not hasattr(text, "second_pass_per_layer_projection_norm")
        assert all(not hasattr(layer, "second_pass_ple") for layer in layers)
    if separate_norms:
        monkeypatch.setattr("competition.gemma12b.looped.modeling_looped_e4b.READER_CHECKPOINT_TOKENS", 0)
    pairs = []
    for layer in core:
        attn = layer.self_attn
        pairs.extend((getattr(attn, name).weight, attn.second_pass_projections[name].weight) for name in ATTENTION_PROJECTIONS)
        if separate_norms:
            pairs.extend((getattr(attn, name).weight, attn.second_pass_projections[name].weight) for name in ATTENTION_NORMS)
            pairs.extend((getattr(layer, name).weight, layer.second_pass_norms[name].weight) for name in BLOCK_NORMS)
    for first, second in pairs:
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        assert first.data_ptr() != second.data_ptr()
    second_pass_params = [second for _, second in pairs]
    assert len(second_pass_params) == (180 if separate_norms else 72)
    if version == "6.0":
        for layer in core:
            weight = layer.self_attn.second_pass_projections.lambda_proj.weight
            assert not weight.count_nonzero()
            second_pass_params.append(weight)
        with pytest.raises(ValueError, match="loop_backprop_passes=0"):
            model.set_loop_backprop_passes(1)
    assert all(not hasattr(layer.self_attn, "second_pass_projections") for layer in (*layers[:6], *layers[24:]))
    assert all(not hasattr(layer, "second_pass_norms") for layer in (*layers[:6], *layers[24:]))

    tokens = torch.tensor([[2, 3, 12, 4, 22, 7, 8, 10]])
    first = model(input_ids=tokens, loop_num_passes=1, use_cache=False).logits
    first.square().mean().backward()
    assert all(param.grad is None for param in second_pass_params)
    model.zero_grad(set_to_none=True)

    second = model(input_ids=tokens, loop_num_passes=2, use_cache=False).logits
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    second.square().mean().backward()
    assert all(param.grad is not None and param.grad.norm() > 0 for param in second_pass_params)
    torch.optim.SGD(second_pass_params, lr=1.0).step()

    model.eval()
    with torch.no_grad():
        after_first = model(input_ids=tokens, loop_num_passes=1, use_cache=False).logits
        after_second = model(input_ids=tokens, loop_num_passes=2, use_cache=False).logits
        prefill = model(input_ids=tokens[:, :-1], loop_num_passes=2, use_cache=True)
        decode = model(input_ids=tokens[:, -1:], loop_num_passes=2, cache=prefill.cache, use_cache=True)
    torch.testing.assert_close(after_first, first, rtol=0, atol=0)
    assert not torch.equal(after_second, second)
    torch.testing.assert_close(decode.logits[:, 0], after_second[:, -1], rtol=1e-4, atol=1e-5)

    model.save_pretrained(tmp_path)
    restored = LoopedGemma4E4BForConditionalGeneration.from_pretrained(tmp_path)
    with torch.no_grad():
        logits = restored(input_ids=tokens, loop_num_passes=2, use_cache=False).logits
    torch.testing.assert_close(logits, after_second, rtol=0, atol=0)


def test_inkling_v3_pass_specific_ple_initialization_gradients_and_cache(tmp_path):
    config = tiny_config("inkling")
    config.inkling_arch_version = "3.0"
    config.inkling_pass_specific_ple = True
    config.loop_num_passes = 2
    model = LoopedGemma4E4BForConditionalGeneration(config)
    model.activation_checkpointing_enable()
    text = model.model.language_model
    width = text.hidden_size_per_layer_input
    core = slice(6 * width, 24 * width)
    pairs = [
        (text.embed_tokens_per_layer.weight[:, core], text.second_pass_embed_tokens_per_layer.weight),
        (text.per_layer_model_projection.weight[core], text.second_pass_per_layer_model_projection.weight),
        (text.per_layer_projection_norm.weight, text.second_pass_per_layer_projection_norm.weight),
    ]
    for i, layer in enumerate(text.layers):
        assert not hasattr(layer.self_attn, "second_pass_projections")
        assert hasattr(layer, "second_pass_ple") == (6 <= i < 24)
        if 6 <= i < 24:
            pairs.extend((getattr(layer, name).weight, layer.second_pass_ple[name].weight) for name in PLE_LAYER_MODULES)
    assert len(pairs) == 57
    for first, second in pairs:
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        assert first.untyped_storage().data_ptr() != second.untyped_storage().data_ptr()

    shared_config = deepcopy(config)
    shared_config.inkling_arch_version = "2.0"
    del shared_config.inkling_pass_specific_ple
    shared = LoopedGemma4E4BForConditionalGeneration(shared_config).eval()
    shared.load_state_dict({key: value for key, value in model.state_dict().items() if ".second_pass_" not in key})
    params = [second for _, second in pairs]
    tokens = torch.tensor([[2, 3, 12, 4, 22, 7, 8, 10]])

    first = model(input_ids=tokens, use_cache=False, loop_num_passes=1).logits
    first.square().mean().backward()
    assert all(param.grad is None for param in params)
    model.zero_grad(set_to_none=True)

    second = model(input_ids=tokens, use_cache=False, loop_num_passes=2).logits
    with torch.no_grad():
        for depth, actual in ((1, first), (2, second)):
            expected = shared(input_ids=tokens, use_cache=False, loop_num_passes=depth).logits
            torch.testing.assert_close(actual, expected)
    second.square().mean().backward()
    assert all(param.grad is not None and param.grad.norm() > 0 for param in params)
    assert text.layers[6].attention_readers.up_weight.grad.norm() > 0
    torch.optim.SGD(params, lr=0.1).step()

    model.eval()
    with torch.no_grad():
        after_first = model(input_ids=tokens, use_cache=False, loop_num_passes=1).logits
        after_second = model(input_ids=tokens, use_cache=False, loop_num_passes=2).logits
        prefill = model(input_ids=tokens[:, :-1], use_cache=True, loop_num_passes=2)
        decode = model(input_ids=tokens[:, -1:], cache=prefill.cache, use_cache=True, loop_num_passes=2)
    torch.testing.assert_close(after_first, first, rtol=0, atol=0)
    assert not torch.equal(after_second, second)
    torch.testing.assert_close(decode.logits[:, 0], after_second[:, -1], rtol=1e-4, atol=1e-5)

    model.save_pretrained(tmp_path)
    restored = LoopedGemma4E4BForConditionalGeneration.from_pretrained(tmp_path)
    with torch.no_grad():
        logits = restored(input_ids=tokens, use_cache=False, loop_num_passes=2).logits
    torch.testing.assert_close(logits, after_second, rtol=0, atol=0)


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


def test_dory_rejects_unsupported_boundary():
    config = tiny_config("dory")
    config.loop_boundary = "anchor_unit_sum"
    with pytest.raises(ValueError, match="requires the anchor_gated loop boundary"):
        LoopedGemma4E4BForConditionalGeneration(config)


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
    targets = (
        anchors[0],
        layers[12].self_attn.q_proj.weight,
        layers[23].self_attn.k_proj.weight,
        layers[24].self_attn.q_proj.weight,
        text.per_layer_model_projection.weight,
        text.loop_gate,
    )
    gradients = torch.autograd.grad(out.loss, targets)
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


@pytest.mark.parametrize("backprop_passes", [0, 1])
def test_long_reader_checkpointing_preserves_inkling_gradients(model, monkeypatch, backprop_passes):
    model = deepcopy(model).train()
    model.set_loop_backprop_passes(backprop_passes)
    model.activation_checkpointing_enable()
    tokens = torch.tensor([[2, 3, 12, 4, 22, 7]])

    def forward_backward():
        model.zero_grad(set_to_none=True)
        output = model(input_ids=tokens, labels=tokens, use_cache=False, loop_num_passes=2)
        output.loss.backward()
        gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        return output.logits.detach(), gradients

    expected_logits, expected_gradients = forward_backward()
    monkeypatch.setattr("competition.gemma12b.looped.modeling_looped_e4b.READER_CHECKPOINT_TOKENS", 4)
    logits, gradients = forward_backward()

    torch.testing.assert_close(logits, expected_logits, rtol=0, atol=0)
    torch.testing.assert_close(gradients, expected_gradients, rtol=1e-5, atol=1e-6)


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
