"""CPU coverage of loop truncation, checkpoint recomputation and depth overrides."""

import pytest
import torch
from transformers import Gemma4UnifiedConfig, Gemma4UnifiedTextConfig

from competition.gemma12b.looped.modeling_looped_gemma import LoopedGemmaForConditionalGeneration


@pytest.fixture(params=["inkling", "dory", "split_qkv"])
def model(request):
    torch.manual_seed(42)
    text = Gemma4UnifiedTextConfig(
        hidden_size=32,
        head_dim=16,
        global_head_dim=16,
        num_hidden_layers=48,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_global_key_value_heads=1,
        intermediate_size=64,
        vocab_size=128,
        sliding_window=4,
        layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 8,
        hidden_size_per_layer_input=0,
        attention_k_eq_v=True,
        enable_moe_block=False,
    )
    cfg = Gemma4UnifiedConfig(
        text_config=text,
        vision_config=None,
        audio_config=None,
        loop_num_passes=3,
        loop_variant="inkling" if request.param == "split_qkv" else request.param,
        loop_reader_layout="split_qkv" if request.param == "split_qkv" else "shared",
        loop_boundary="l2",
        loop_gate_rank=4,
    )
    net = LoopedGemmaForConditionalGeneration(cfg)
    # Open the gates so earlier Inkling messages have a measurable influence on the loss.
    if request.param != "dory":
        for block in net.model.language_model.layers[12:36]:
            if block.split_readers:
                torch.nn.init.normal_(block.attention_readers.up_weight, std=0.05)
                readers = (block.mlp_reader,)
            else:
                readers = (block.attention_reader, block.mlp_reader)
            for reader in readers:
                for head in (reader.gain, reader.forget):
                    torch.nn.init.normal_(head.weight, std=0.05)
    return net


def test_truncation_preserves_forward_and_trains_last_n_invocations(model):
    tokens = torch.tensor([[2, 9, 5, 2, 17, 3, 18]])
    layers = model.model.language_model.layers
    probe = layers[12].self_attn.o_proj
    flags = []
    hook = probe.register_forward_hook(lambda _, __, y: flags.append(y.requires_grad))
    gradients = {}
    try:
        for budget in (0, 1, 2):
            model.zero_grad()
            flags.clear()
            out = model(input_ids=tokens, labels=tokens, use_cache=False, loop_backprop_passes=budget)
            assert flags == [i >= 3 - (budget or 3) for i in range(3)]
            if budget == 0:
                reference = out.logits.detach()
            else:
                torch.testing.assert_close(out.logits, reference, rtol=0, atol=0)
            out.loss.backward()
            for i in (11, 12, 36):
                grad = layers[i].self_attn.o_proj.weight.grad
                assert grad is not None and torch.isfinite(grad).all() and grad.abs().max() > 0
            gradients[budget] = probe.weight.grad.clone()
        assert not torch.equal(gradients[0], gradients[1])
        assert not torch.equal(gradients[1], gradients[2])
    finally:
        hook.remove()

    for reentrant in (False, True):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": reentrant})
        model.zero_grad()
        out = model(input_ids=tokens, labels=tokens, use_cache=False, loop_backprop_passes=2)
        out.loss.backward()
        torch.testing.assert_close(probe.weight.grad, gradients[2], rtol=1e-4, atol=1e-6)
        model.activation_checkpointing_disable()


@torch.no_grad()
def test_depth_override_in_generation_and_cache(model):
    model.eval()
    tokens = torch.tensor([[2, 9, 5, 2, 17, 3, 18]])
    for depth in (1, 2, 3):
        out = model(input_ids=tokens, use_cache=False, loop_num_passes=depth)
        cached = model(input_ids=tokens[:, :-1], use_cache=True, loop_num_passes=depth)
        suffix = model(input_ids=tokens[:, -1:], cache=cached.cache, use_cache=True, loop_num_passes=depth)
        assert len(suffix.cache.layers) == 48 + 24 * (depth - 1)
        torch.testing.assert_close(out.logits[:, -1], suffix.logits[:, -1], rtol=2e-4, atol=5e-5)
        generated = model.generate(
            tokens, max_new_tokens=2, do_sample=False, loop_num_passes=depth, return_dict_in_generate=True
        )
        assert len(generated.cache.layers) == len(suffix.cache.layers)
        assert model.config.loop_num_passes == 3


@pytest.mark.parametrize("model", ["inkling"], indirect=True)
def test_inkling_can_assign_credit_to_the_prior_reader_invocation(model):
    reader = model.model.language_model.layers[12].attention_reader
    outputs = []

    def observe(_module, _args, output):
        if output.requires_grad:
            output.retain_grad()
        outputs.append(output)

    hook = reader.register_forward_hook(observe)
    tokens = torch.tensor([[2, 5, 7, 11]])
    try:
        for budget in (0, 2, 1):
            outputs.clear()
            model.zero_grad(set_to_none=True)
            model(
                input_ids=tokens, labels=tokens, loop_num_passes=3, loop_backprop_passes=budget, use_cache=False
            ).loss.backward()
            assert len(outputs) == 2  # Readers run on passes two and three.
            assert outputs[1].grad.abs().max() > 0
            if budget == 1:
                assert not outputs[0].requires_grad
            else:
                assert outputs[0].grad.abs().max() > 0
            assert reader.gain.weight.grad.abs().max() > 0
    finally:
        hook.remove()


@pytest.mark.parametrize("model", ["dory"], indirect=True)
@torch.no_grad()
def test_dory_normalizes_every_core_boundary(model):
    layers = model.model.language_model.layers
    starts, ends, anchors, suffixes = [], [], [], []
    handles = [
        layers[11].register_forward_hook(lambda _, args, out: anchors.append(out)),
        layers[12].register_forward_pre_hook(lambda _, args: starts.append(args[0])),
        layers[35].register_forward_hook(lambda _, args, out: ends.append(out)),
        layers[36].register_forward_pre_hook(lambda _, args: suffixes.append(args[0])),
    ]
    try:
        for passes in (1, 2, 3):
            model(input_ids=torch.tensor([[2, 9, 5]]), loop_num_passes=passes, use_cache=False)
            anchor = anchors.pop()
            state = anchor
            assert len(starts) == len(ends) == passes
            for start, end in zip(starts, ends, strict=True):
                target = torch.nn.functional.normalize(anchor + state, dim=-1)
                torch.testing.assert_close(start, target)
                state = torch.nn.functional.normalize(end, dim=-1)
            torch.testing.assert_close(suffixes.pop(), state)
            starts.clear()
            ends.clear()
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize("model", ["split_qkv"], indirect=True)
@pytest.mark.parametrize("index,streams", [(12, 3), (17, 2)])
def test_split_inputs_are_routed_to_native_projections(model, index, streams):
    layer = model.model.language_model.layers[index]
    attention = layer.self_attn
    assert layer.attention_readers.query.shape[0] == streams
    assert (attention.v_proj is None) == (streams == 2)
    u, b, c = torch.randn(3, 2, 4, model.config.text_config.hidden_size)
    rope = model.model.language_model.rotary_emb(u, torch.arange(4)[None], attention.layer_type)
    observed = {}
    hooks = []
    for key in ("q_proj", "k_proj", "v_proj"):
        projection = getattr(attention, key)
        if projection is not None:
            hooks.append(
                projection.register_forward_pre_hook(
                    lambda _module, args, name=key: observed.update({name: args[0].detach()})
                )
            )
    try:
        expected = [layer.input_layernorm(stream).detach() for stream in layer.attention_readers(u, (b, c))]
        output, _ = layer(u, b, c, position_embeddings=rope, attention_mask=None, shared_kv_states={})
    finally:
        for hook in hooks:
            hook.remove()
    for stream, key in enumerate(("q_proj", "k_proj", "v_proj")[:streams]):
        torch.testing.assert_close(observed[key], expected[stream], rtol=0, atol=0)
        if stream:
            assert not torch.equal(observed[key], expected[0])
    output.square().mean().backward()
    for parameter in layer.attention_readers.parameters():
        assert parameter.grad is not None and (parameter.grad.flatten(1).abs().amax(dim=1) > 0).all()


@pytest.mark.parametrize("model", ["split_qkv"], indirect=True)
def test_open_split_readers_survive_hf_save_reload(model, tmp_path):
    tokens = torch.tensor([[2, 5, 17]])
    model.eval().save_pretrained(tmp_path)
    restored = LoopedGemmaForConditionalGeneration.from_pretrained(tmp_path).eval()
    assert restored.config.loop_reader_layout == "split_qkv"
    with torch.no_grad():
        for depth in (1, 2, 3):
            args = {"input_ids": tokens, "loop_num_passes": depth, "use_cache": False}
            torch.testing.assert_close(restored(**args).logits, model(**args).logits, atol=0, rtol=0)
