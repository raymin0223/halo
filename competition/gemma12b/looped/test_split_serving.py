"""Check native projection routing and the full-vocabulary rollout contract."""

# ruff: noqa: PLC0415
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from competition.gemma12b.looped.loop_readers import differential_output


@pytest.fixture
def serving(monkeypatch):
    pytest.importorskip("vllm")
    here = Path(__file__).resolve().parent
    monkeypatch.syspath_prepend(str(here))
    monkeypatch.syspath_prepend(str(here / "vllm_plugin"))
    import vllm_looped_gemma

    return vllm_looped_gemma


@pytest.mark.parametrize(("sliding", "tied_kv"), [(True, False), (False, True), (False, False)])
@pytest.mark.parametrize(("separate", "specialize_norms"), [(False, False), (True, False), (True, True)])
def test_split_native_projections(serving, sliding, tied_kv, separate, specialize_norms):
    torch.manual_seed(503)
    q_size, kv_size, width, dim = 8, 4, 6, 2
    qkv = nn.Linear(width, q_size + 2 * kv_size, bias=False)
    attention = SimpleNamespace(
        qkv_proj=qkv,
        is_sliding=sliding,
        q_size=q_size,
        kv_size=kv_size,
        num_heads=q_size // dim,
        num_kv_heads=kv_size // dim,
        head_dim=dim,
        q_norm=nn.Identity(),
        k_norm=nn.Identity(),
        v_norm=nn.Identity(),
        rotary_emb=lambda _, q, k: (q, k),
        attn=lambda q, k, v: torch.cat((q, k, v), dim=-1),
        o_proj=lambda y: (y, None),
    )
    x = torch.randn(2 if tied_kv else 3, 7, width)
    projections = (
        SimpleNamespace(
            qkv_proj=nn.Linear(width, q_size + 2 * kv_size, bias=False),
            o_proj=lambda y: (y * 2, None),
        )
        if separate
        else None
    )
    weight_source = attention if projections is None else projections
    qw, kw, vw = weight_source.qkv_proj.weight.split((q_size, kv_size, kv_size))
    q, k = F.linear(x[0], qw), F.linear(x[1], kw)
    v = k if tied_kv else F.linear(x[2], vw)
    if specialize_norms:
        projections.q_norm = lambda y: y + 1
        projections.k_norm = lambda y: y * 2
        q, k = q + 1, k * 2
    expected, _ = weight_source.o_proj(torch.cat((q, k, v), dim=-1))
    torch.testing.assert_close(serving._split_attention(attention, None, x, projections=projections), expected)


@pytest.mark.parametrize("dim", [256, 512])
def test_v6_paged_attention_reads_once(serving, monkeypatch, dim):
    torch.manual_seed(616)
    tokens, width, heads, kv_heads = 5, 32, 8, 2
    q_size, kv_size = heads * dim, kv_heads * dim

    def linear(size):
        return nn.Linear(width, size, bias=False)

    first = linear(q_size + 2 * kv_size)
    second = linear(q_size + 2 * kv_size)
    output = nn.Linear(q_size, width, bias=False)
    calls = []

    def read(q, k, v):
        def split(x):
            return x.view(tokens, -1, dim).transpose(0, 1)

        result = F.scaled_dot_product_attention(
            split(q), split(k), split(v), scale=1.0, is_causal=True, enable_gqa=True
        )
        return result.transpose(0, 1).reshape(tokens, -1)

    def paged(q, k, v):
        calls.append((q.shape[1], k.shape[1], v.shape[1]))
        return read(q, k, v)

    def combine(context, logits, head_dim):
        return differential_output(context.unflatten(-1, (2 * heads, head_dim)), logits).flatten(-2)

    monkeypatch.setattr(serving, "serve_differential_output", combine)
    attention = SimpleNamespace(
        q_size=q_size,
        kv_size=kv_size,
        head_dim=dim,
        num_heads=heads,
        num_kv_heads=kv_heads,
        qkv_proj=first,
        q_norm=nn.Identity(),
        k_norm=nn.Identity(),
        v_norm=nn.Identity(),
        rotary_emb=lambda positions, q, k: (q, k),
        attn=paged,
    )
    bank = SimpleNamespace(qkv_proj=second, lambda_proj=linear(heads), o_proj=lambda x: (output(x), None))
    inputs = torch.randn(3, tokens, width)
    ref_input, gate_input = torch.randn(2, tokens, width)
    actual = serving._split_attention(
        attention, None, inputs, projections=bank, reference_input=ref_input, gate_input=gate_input
    )
    assert calls == [(2 * q_size, kv_size, kv_size)]
    q = second(inputs[0])[:, :q_size]
    k = second(inputs[1])[:, q_size : q_size + kv_size]
    v = second(inputs[2])[:, -kv_size:]
    reference = first(ref_input)[:, :q_size]
    gain = (bank.lambda_proj(gate_input) - torch.log(torch.tensor(3.0))).sigmoid().repeat_interleave(dim, dim=-1)
    expected = output((read(q, k, v) - gain * read(reference, k, v)) / 0.75)
    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA differential attention kernel")
@pytest.mark.parametrize("dim", [256, 512])
def test_v6_fused_output(serving, dim):
    torch.manual_seed(616)
    context = torch.randn(128, 16, dim, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(128, 8, device="cuda", dtype=torch.bfloat16)
    actual = serving.serve_differential_output(context.flatten(1), logits, dim)
    expected = differential_output(context, logits).flatten(1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    context[:, 1::2].copy_(context[:, 0::2])
    initial = serving.serve_differential_output(context.flatten(1), logits.zero_(), dim)
    torch.testing.assert_close(initial, context[:, 0::2].flatten(1), rtol=0, atol=0)


@pytest.mark.parametrize("full_vocabulary", [True, False])
def test_explicit_training_override_disables_native_special_token_mask(serving, monkeypatch, full_vocabulary):
    # Native Gemma reads two suppressed IDs directly from its stock checkpoint at construction.
    def initialize_stock(model, *, vllm_config, prefix):
        nn.Module.__init__(model)
        text = SimpleNamespace(
            num_hidden_layers=48, num_kv_shared_layers=0, hidden_size_per_layer_input=0, enable_moe_block=False
        )
        model.config = SimpleNamespace(text_config=text, loop_num_passes=1, loop_variant="inkling")
        decoder = SimpleNamespace(fast_prefill_enabled=False, layers=[nn.Module() for _ in range(48)])
        model.language_model = SimpleNamespace(model=decoder, compute_logits=torch.clone)
        model._full_attn_layer_idxs = frozenset()
        model._suppress_token_ids = [2, 3]

    monkeypatch.setattr(serving.Gemma4UnifiedForConditionalGeneration, "__init__", initialize_stock)
    monkeypatch.setattr(serving, "_install_core", lambda *args, **kwargs: None)
    overrides = {"suppress_tokens": []} if full_vocabulary else {}
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=1, tensor_parallel_size=1),
        model_config=SimpleNamespace(override_generation_config=overrides),
        quant_config=None,
    )
    net = serving.LoopedGemmaForConditionalGeneration(vllm_config=config)
    logits = net.compute_logits(torch.zeros(1, 5))
    assert torch.isneginf(logits).tolist() == [[False, False, not full_vocabulary, not full_vocabulary, False]]


@pytest.mark.parametrize(
    ("passes", "variant", "gate", "version"),
    [(p, v, g, "1.0") for p in (1, 2, 3) for v, g in (("inkling", 0.0), ("dory", 0.0), ("dory", 0.75))]
    + [(2, "inkling", 0.0, "2.0")]
    + [(p, "inkling", 0.0, v) for v in ("3.0", "4.0", "5.0", "6.0") for p in (1, 2)],
)
def test_e4b_last_pass_writes_native_cache(serving, monkeypatch, passes, variant, gate, version):
    # The suffix consumes the native producer slots (cache_visit 0). Store the
    # visit number, not a constant, so a stale first-pass value fails this check.
    state = torch.zeros(3, 4)
    ple = torch.arange(42).expand(3, 42).unsqueeze(-1)
    visits = {}
    used_slots = []
    core_outputs = []
    layers = list(range(42))
    layout = serving.e4b_loop_layout(version, variant)
    expected_start = 12 if version == "1.0" else 6
    prefix_output = torch.tensor([1.13, -1.2, 0.17, 1.9]).expand_as(state)
    text = SimpleNamespace(
        layers=layers,
        embed_input_ids=lambda ids: state,
        get_per_layer_inputs=lambda ids: ple,
        project_per_layer_inputs=lambda state, raw: raw,
        loop_gate=torch.tensor(gate),
        norm=nn.Identity(),
    )

    def run_layers(layers, start, positions, h, ple_inputs):
        assert ple_inputs is ple
        if start == 0:
            assert layers == list(range(expected_start))
            return h + prefix_output
        assert layers == list(range(24, 42))
        assert visits[0] == (positions[0].item(), passes)
        return h

    def core(layers, positions, anchor, previous, cache_visit, collect, kwargs, *, core_start, block_size, ple):
        p = len(used_slots) + 1
        assert core_start == expected_start
        if variant == "inkling" or p == 1 or gate == 0:
            assert torch.equal(anchor, prefix_output)
        else:
            radius = prefix_output.norm(dim=-1, keepdim=True)
            feedback = 0.5 * text.loop_gate.tanh() * radius * F.normalize(core_outputs[-1], dim=-1)
            torch.testing.assert_close(anchor, radius * F.normalize(prefix_output + feedback, dim=-1))
            assert not torch.equal(anchor, prefix_output)
        assert previous == (p - 1 if variant == "inkling" and p > 1 else None)
        assert collect == (variant == "inkling" and p < passes) and block_size == (24 - expected_start) // 2
        used_slots.append(cache_visit)
        visits[cache_visit] = (positions[0].item(), p)
        output = anchor + p * torch.tensor([-2, 0, 1, 3])
        core_outputs.append(output)
        return output, p if collect else None

    monkeypatch.setattr(serving, "_run_decoder_layers", run_layers)
    monkeypatch.setattr(serving, "_core_pass", core)
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=text),
        num_passes=passes,
        variant=variant,
        loop_layout=layout,
        _clear_mm_prefix_for_full_attn_layers=lambda: None,
    )
    if layout.pass_specific_ple:
        text.second_pass_per_layer_model_projection = lambda _: ple.squeeze(-1)
        text.second_pass_per_layer_projection_norm = nn.Identity()
        text.per_layer_projection_scale = 1.0
        text.per_layer_input_scale = 1.0
        model.config = SimpleNamespace(
            text_config=SimpleNamespace(num_hidden_layers=42, hidden_size_per_layer_input=1)
        )
        model._second_pass_token_ple = lambda _: torch.zeros_like(ple[:, 6:24, :])
    for offset in (0, 3):
        used_slots.clear()
        core_outputs.clear()
        result = serving.LoopedGemma4E4BForConditionalGeneration.forward(
            model, torch.arange(3), torch.arange(3) + offset
        )
        assert used_slots == [*range(1, passes), 0]
        assert torch.equal(result, core_outputs[-1])


def test_e4b_core_uses_second_pass_projections_in_native_cache_slot(serving, monkeypatch):
    depth_weights = object()
    slots = []

    def first(_, x):
        return x

    second = SimpleNamespace(second_pass_projections=depth_weights)
    layers = [
        SimpleNamespace(
            self_attn=second,
            repeat_attention=[first],
            attention_readers=object(),
            mlp_reader=lambda state, _: state,
            input_layernorm=nn.Identity(),
            post_attention_layernorm=nn.Identity(),
            mlp=torch.zeros_like,
            pre_feedforward_layernorm=nn.Identity(),
            post_feedforward_layernorm=nn.Identity(),
            layer_scalar=1,
        )
        for _ in range(2)
    ]

    def split_attention(attention, positions, inputs, *, projections):
        assert attention is second
        assert projections is depth_weights
        slots.append(attention)
        return inputs

    monkeypatch.setattr(serving, "serve_reader_inputs", lambda _, state, messages, norm: norm(state))
    monkeypatch.setattr(serving, "_split_attention", split_attention)
    anchor = torch.ones(1, 4)
    _, messages = serving._core_pass(layers, None, anchor, None, 1, True, {}, core_start=0, block_size=1)
    assert slots == []
    serving._core_pass(layers, None, anchor, messages, 0, False, {}, core_start=0, block_size=1)
    assert slots == [second, second]


def test_e4b_v4_uses_second_pass_norms_with_shared_mlp_and_readers(serving, monkeypatch):
    def attention(_, state):
        return state

    layers = [
        SimpleNamespace(
            self_attn=attention,
            repeat_attention=[attention],
            attention_readers=object(),
            mlp_reader=lambda state, _: state,
            input_layernorm=nn.Identity(),
            post_attention_layernorm=nn.Identity(),
            mlp=nn.Identity(),
            pre_feedforward_layernorm=nn.Identity(),
            post_feedforward_layernorm=nn.Identity(),
            second_pass_norms=SimpleNamespace(
                input_layernorm=lambda x: x * 2,
                post_attention_layernorm=lambda x: x * 3,
                pre_feedforward_layernorm=lambda x: x * 5,
                post_feedforward_layernorm=lambda x: x * 7,
            ),
            layer_scalar=1,
        )
        for _ in range(2)
    ]
    monkeypatch.setattr(serving, "serve_reader_inputs", lambda _, state, messages, norm: norm(state))
    monkeypatch.setattr(serving, "_split_attention", lambda _, positions, state, **kwargs: state)
    anchor = torch.ones(1, 1)
    first, messages = serving._core_pass(layers, None, anchor, None, 1, True, {}, core_start=0, block_size=1)
    second, _ = serving._core_pass(layers, None, anchor, messages, 0, False, {}, core_start=0, block_size=1)
    torch.testing.assert_close(first, anchor * 16)
    torch.testing.assert_close(second, anchor * 252**2)


@pytest.mark.parametrize(("version", "expected"), [("1.0", (93, 129)), ("2.0", (99, 180))])
def test_e4b_serving_pools_all_core_residuals(serving, version, expected):
    layers = [
        SimpleNamespace(
            self_attn=lambda _, state, i=i: torch.full_like(state, i + 1),
            input_layernorm=nn.Identity(),
            post_attention_layernorm=nn.Identity(),
            mlp=torch.zeros_like,
            pre_feedforward_layernorm=nn.Identity(),
            post_feedforward_layernorm=nn.Identity(),
            layer_scalar=1,
        )
        for i in range(42)
    ]
    layout = serving.e4b_loop_layout(version, "inkling")
    _, messages = serving._core_pass(
        layers,
        None,
        torch.zeros(2, 4),
        None,
        0,
        True,
        {},
        core_start=layout.core_start,
        block_size=layout.message_block_size,
    )
    torch.testing.assert_close(messages, tuple(torch.full((2, 4), float(value)) for value in expected))


@pytest.mark.parametrize("variant", ["inkling", "dory"])
def test_e4b_only_requires_k_norm_weights_for_kv_producers(serving, monkeypatch, variant):
    from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM, Gemma4Model

    def initialize_stock(model, *, vllm_config, prefix):
        nn.Module.__init__(model)
        text = SimpleNamespace(
            num_hidden_layers=42,
            num_kv_shared_layers=18,
            hidden_size_per_layer_input=256,
            attention_bias=False,
            attention_k_eq_v=False,
            enable_moe_block=False,
            tie_word_embeddings=True,
        )
        model.config = SimpleNamespace(text_config=text, loop_num_passes=1, loop_variant=variant)
        if variant == "inkling":
            model.config.loop_reader_layout = "split_qkv"
        else:
            model.config.loop_boundary = "anchor_gated"
        model.audio_tower = None
        model.language_model = nn.Module()
        model.language_model.config = text
        model.language_model.load_weights = MethodType(Gemma4ForCausalLM.load_weights, model.language_model)
        model.language_model.model = nn.Module()
        decoder = model.language_model.model
        decoder.config = text
        decoder.load_weights = MethodType(Gemma4Model.load_weights, decoder)
        decoder.fast_prefill_enabled = False
        decoder.layers = nn.ModuleList()
        for index in range(42):
            layer = nn.Module()
            layer.self_attn = nn.Module()
            layer.self_attn.is_kv_shared_layer = index >= 24
            layer.self_attn.k_norm = nn.RMSNorm(4)
            decoder.layers.append(layer)

    monkeypatch.setattr(serving.Gemma4ForConditionalGeneration, "__init__", initialize_stock)
    monkeypatch.setattr(serving, "_install_core", lambda *args, **kwargs: None)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=1, tensor_parallel_size=1),
        model_config=SimpleNamespace(override_generation_config={}),
        quant_config=None,
    )
    net = serving.LoopedGemma4E4BForConditionalGeneration(vllm_config=config)
    prefix = "language_model.model.layers."
    name = ".self_attn.k_norm.weight"
    params = dict(net.named_parameters())
    required = {f"{prefix}{i}{name}" for i in range(24)}
    if variant == "dory":
        gate = "language_model.model.loop_gate"
        required.add(gate)
        assert params[gate].shape == () and params[gate].item() == 0
        learned = torch.tensor(0.75)
        assert net.load_weights([("model.language_model.loop_gate", learned)]) == {gate}
        torch.testing.assert_close(params[gate], learned)
    assert set(params) == required
    assert set(dict(net.named_buffers())) == {f"{prefix}{i}{name}" for i in range(24, 42)}
    assert len(net.state_dict()) == 42 + (variant == "dory")


def _e4b_serving_model(serving, monkeypatch, passes, *, version="3.0", pass_specific_ple=False):
    from vllm.distributed import parallel_state
    from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM, Gemma4Model

    def initialize_stock(model, *, vllm_config, prefix):
        nn.Module.__init__(model)
        text = SimpleNamespace(
            num_hidden_layers=42,
            num_kv_shared_layers=18,
            hidden_size=6,
            hidden_size_per_layer_input=256,
            vocab_size_per_layer_input=64,
            attention_bias=False,
            attention_k_eq_v=False,
            enable_moe_block=False,
            tie_word_embeddings=True,
            rms_norm_eps=1e-6,
        )
        model.config = SimpleNamespace(
            text_config=text,
            loop_num_passes=passes,
            loop_variant="inkling",
            loop_reader_layout="split_qkv",
            inkling_arch_version=version,
            inkling_pass_specific_ple=pass_specific_ple,
        )
        model.audio_tower = None
        model._full_attn_layer_idxs = frozenset()
        model.per_layer_embeddings = torch.zeros(4, text.num_hidden_layers, text.hidden_size_per_layer_input)
        model.language_model = nn.Module()
        model.language_model.config = text
        model.language_model.load_weights = MethodType(Gemma4ForCausalLM.load_weights, model.language_model)
        model.language_model.model = nn.Module()
        decoder = model.language_model.model
        decoder.config = text
        decoder.load_weights = MethodType(Gemma4Model.load_weights, decoder)
        decoder.fast_prefill_enabled = False
        decoder.vocab_size_per_layer_input = text.vocab_size_per_layer_input
        decoder.per_layer_model_projection = SimpleNamespace(prefix="language_model.model.per_layer_model_projection")
        decoder.layers = nn.ModuleList()
        for index in range(42):
            layer = nn.Module()
            layer.self_attn = nn.Module()
            attention = layer.self_attn
            attention.is_kv_shared_layer = index >= 24
            attention.k_norm = nn.RMSNorm(4)
            attention.use_k_eq_v = False
            attention.hidden_size = text.hidden_size
            attention.head_dim = 2
            attention.num_heads = 2
            attention.num_kv_heads = 1
            attention.q_size = 4
            attention.attn = SimpleNamespace(layer_name=f"language_model.model.layers.{index}.self_attn.attn")
            vllm_config.compilation_config.static_forward_context[attention.attn.layer_name] = attention.attn
            decoder.layers.append(layer)

    monkeypatch.setattr(serving.Gemma4ForConditionalGeneration, "__init__", initialize_stock)
    monkeypatch.setattr(serving, "_attention_for_pass", lambda *args: nn.Module())

    def paged_attention(physical, cache_config, name, heads):
        slot = SimpleNamespace(layer_name=name, num_heads=heads, num_kv_heads=physical.num_kv_heads)
        config.compilation_config.static_forward_context[name] = slot
        return slot

    monkeypatch.setattr(serving, "_paged_attention", paged_attention)
    monkeypatch.setattr(serving, "RMSNorm", nn.RMSNorm)
    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(rank_in_group=0, world_size=1))
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=1, tensor_parallel_size=1),
        model_config=SimpleNamespace(override_generation_config={}),
        compilation_config=SimpleNamespace(static_forward_context={}),
        cache_config=None,
        quant_config=None,
    )
    return serving.LoopedGemma4E4BForConditionalGeneration(vllm_config=config)


@pytest.mark.parametrize("passes", [1, 2])
def test_e4b_legacy_v3_loads_only_active_projection_banks(serving, monkeypatch, passes):
    net = _e4b_serving_model(serving, monkeypatch, passes)
    weights = []
    sizes = ((4, 6), (2, 6), (2, 6), (6, 4))
    for index in range(6, 24):
        prefix = f"model.language_model.layers.{index}.self_attn.second_pass_projections"
        for shard, (projection, size) in enumerate(zip(serving.ATTENTION_PROJECTIONS, sizes, strict=True)):
            weights.append((f"{prefix}.{projection}.weight", torch.full(size, float(4 * index + shard))))

    loaded = net.load_weights(weights)
    bank_params = {name for name, _ in net.named_parameters() if "second_pass_projections" in name}
    if passes == 1:
        assert not loaded
        assert not bank_params
        return

    assert len(bank_params) == 36
    assert bank_params <= loaded
    for index in range(6, 24):
        projections = net.language_model.model.layers[index].self_attn.second_pass_projections
        expected = [weight for _, weight in weights[4 * (index - 6) : 4 * (index - 5)]]
        torch.testing.assert_close(projections.qkv_proj.weight, torch.cat(expected[:3]))
        torch.testing.assert_close(projections.o_proj.weight, expected[3])

    with pytest.raises(ValueError, match=r"Missing second-pass attention weights: .*v_proj.weight"):
        net.load_weights(weights[:2] + weights[3:])


def _second_pass_ple_checkpoint_weights(serving):
    sizes = ((64, 18 * 256), (18 * 256, 6), (256,))
    weights = [
        (f"model.language_model.{name}.weight", torch.full(size, float(i + 1)))
        for i, (name, size) in enumerate(zip(serving.PLE_INPUT_MODULES, sizes, strict=True))
    ]
    for index in range(6, 24):
        prefix = f"model.language_model.layers.{index}.second_pass_ple"
        sizes = ((256, 6), (6, 256), (6,))
        for i, (name, size) in enumerate(zip(serving.PLE_LAYER_MODULES, sizes, strict=True)):
            weights.append((f"{prefix}.{name}.weight", torch.full(size, float(3 * index + i))))
    return weights


@pytest.mark.parametrize("passes", [1, 2])
def test_e4b_v3_loads_only_active_ple_weights(serving, monkeypatch, passes):
    net = _e4b_serving_model(serving, monkeypatch, passes, pass_specific_ple=True)
    weights = _second_pass_ple_checkpoint_weights(serving)
    loaded = net.load_weights(weights)
    second_pass = {name: value for name, value in net.named_parameters() if "second_pass_" in name}
    if passes == 1:
        assert not loaded
        assert not second_pass
        return

    assert len(second_pass) == 57
    assert set(second_pass) == loaded
    for name, value in weights:
        served_name = name.replace("model.language_model.", "language_model.model.", 1)
        if name.endswith(".second_pass_per_layer_model_projection.weight"):
            value = F.pad(value, (0, 0, 6 * 256, 18 * 256))
        torch.testing.assert_close(second_pass[served_name], value)
    with pytest.raises(ValueError, match=r"Missing second-pass PLE weights: .*post_per_layer_input_norm.weight"):
        net.load_weights(weights[:-1])


@pytest.mark.parametrize("passes", [1, 2])
@pytest.mark.parametrize(("version", "separate_ple"), [("4.0", True), ("5.0", False), ("6.0", False)])
def test_e4b_loads_second_pass_attention_and_norms(serving, monkeypatch, passes, version, separate_ple):
    net = _e4b_serving_model(serving, monkeypatch, passes, version=version)
    weights = _second_pass_ple_checkpoint_weights(serving) if separate_ple else []
    packed = {}
    for index in range(6, 24):
        prefix = f"model.language_model.layers.{index}"
        names = (*serving.ATTENTION_PROJECTIONS, *serving.ATTENTION_NORMS)
        sizes = ((4, 6), (2, 6), (2, 6), (6, 4), (2,), (2,))
        attention = f"{prefix}.self_attn.second_pass_projections"
        projections = [torch.full(size, float(10 * index + i)) for i, size in enumerate(sizes)]
        weights.extend((f"{attention}.{name}.weight", value) for name, value in zip(names, projections, strict=True))
        packed[f"{attention}.qkv_proj.weight"] = torch.cat(projections[:3])
        if version == "6.0":
            weights.append((f"{attention}.lambda_proj.weight", torch.randn(2, 6)))
            if passes == 2:
                physical = net.language_model.model.layers[index].self_attn
                assert physical.attn.num_heads == 2 * physical.num_heads
                assert physical.attn.num_kv_heads == physical.num_kv_heads
                assert physical.attn.layer_name == f"language_model.model.layers.{index}.self_attn.attn"
        weights.extend(
            (f"{prefix}.second_pass_norms.{name}.weight", torch.full((6,), float(10 * index + i)))
            for i, name in enumerate(serving.BLOCK_NORMS)
        )
    loaded = net.load_weights(weights)
    params = {name: value for name, value in net.named_parameters() if "second_pass_" in name}
    if passes == 1:
        assert not loaded
        assert not params
        return

    assert len(params) == {"4.0": 201, "5.0": 144, "6.0": 162}[version] and params.keys() <= loaded
    for name, value in (*weights, *packed.items()):
        if name.endswith((".q_proj.weight", ".k_proj.weight", ".v_proj.weight")):
            continue
        served_name = name.replace("model.language_model.", "language_model.model.", 1)
        if name.endswith(".second_pass_per_layer_model_projection.weight"):
            value = F.pad(value, (0, 0, 6 * 256, 18 * 256))
        torch.testing.assert_close(params[served_name], value)
    required = (".q_norm.weight", ".k_norm.weight", ".post_attention_layernorm.weight")
    if version == "6.0":
        required += (".lambda_proj.weight",)
    banks = "attention/norm"
    if separate_ple:
        required += (".per_layer_input_gate.weight",)
        banks = "PLE/attention/norm"
    for suffix in required:
        missing = next(name for name, _ in weights if name.endswith(suffix))
        with pytest.raises(ValueError, match=f"Missing second-pass {banks} weights") as error:
            net.load_weights((name, value) for name, value in weights if name != missing)
        assert missing in str(error.value)


@pytest.mark.parametrize("multimodal", [False, True])
def test_e4b_v3_second_pass_ple_uses_token_ids_and_merged_state(serving, monkeypatch, multimodal):
    net = serving.LoopedGemma4E4BForConditionalGeneration.__new__(serving.LoopedGemma4E4BForConditionalGeneration)
    nn.Module.__init__(net)
    net.config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=42, hidden_size_per_layer_input=2))
    net.loop_layout = serving.e4b_loop_layout("3.0", "inkling", pass_specific_ple=True)
    net.num_passes = 2
    net.variant = "inkling"
    net._clear_mm_prefix_for_full_attn_layers = lambda: None
    net.per_layer_embeddings = torch.zeros(4, 42, 2)
    net.second_pass_per_layer_embeddings = torch.zeros(4, 18, 2)
    ids = torch.tensor([2, 5, 999])
    state = torch.tensor([[9.0, 3.0], [6.0, 4.0], [2.0, 3.0]])
    first = torch.ones(3, 42, 2)
    second_states = []
    ple_seen = []
    text = SimpleNamespace(
        layers=tuple(range(42)),
        vocab_size_per_layer_input=64,
        embed_scale_per_layer=2.0,
        per_layer_projection_scale=0.5,
        per_layer_input_scale=0.25,
        embed_input_ids=lambda _: state,
        get_per_layer_inputs=lambda _: torch.zeros_like(first),
        project_per_layer_inputs=lambda *_: first,
        second_pass_embed_tokens_per_layer=lambda x: x[:, None].expand(-1, 36).float(),
        second_pass_per_layer_projection_norm=nn.Identity(),
        norm=nn.Identity(),
    )

    def second_pass_projection(value):
        second_states.append(value)
        return F.pad(value.repeat(1, 18), (6 * 2, 18 * 2))

    text.second_pass_per_layer_model_projection = second_pass_projection
    net.language_model = SimpleNamespace(model=text)

    def run_layers(layers, start, positions, hidden, ple, **kwargs):
        assert ple is first
        return hidden

    def core(layers, positions, hidden, previous, cache_visit, collect, kwargs, *, core_start, block_size, ple):
        ple_seen.append(ple)
        return hidden, (0, 1) if collect else None

    monkeypatch.setattr(serving, "_run_decoder_layers", run_layers)
    monkeypatch.setattr(serving, "_core_pass", core)
    monkeypatch.setattr(serving.Gemma4ForConditionalGeneration, "embed_input_ids", lambda *args, **kwargs: state)
    if multimodal:
        merged = net.embed_input_ids(ids, is_multimodal=torch.tensor([False, True, False]))
        net.forward(None, torch.arange(3), inputs_embeds=merged)
    else:
        net.forward(ids, torch.arange(3))

    assert ple_seen[0] is first and second_states[0] is state
    safe = torch.tensor([2, 0 if multimodal else 5, 0])
    expected = (0.5 * state[:, None, :] + 2 * safe[:, None, None]).expand(-1, 18, -1) * 0.25
    torch.testing.assert_close(ple_seen[1], expected)


def test_e4b_v3_specializes_ple_injection_only_on_second_pass(serving, monkeypatch):
    def ident_attention(_, state):
        return torch.zeros_like(state)

    layers = [None] * 6 + [
        SimpleNamespace(
            self_attn=ident_attention,
            repeat_attention=[ident_attention],
            attention_readers=object(),
            mlp_reader=lambda state, _: state,
            input_layernorm=nn.Identity(),
            post_attention_layernorm=nn.Identity(),
            mlp=torch.zeros_like,
            pre_feedforward_layernorm=nn.Identity(),
            post_feedforward_layernorm=nn.Identity(),
            per_layer_input_gate=torch.ones_like,
            per_layer_projection=nn.Identity(),
            post_per_layer_input_norm=nn.Identity(),
            second_pass_ple=SimpleNamespace(
                per_layer_input_gate=torch.ones_like,
                per_layer_projection=lambda value: value * 2,
                post_per_layer_input_norm=nn.Identity(),
            ),
            layer_scalar=1,
        )
        for _ in range(2)
    ]
    monkeypatch.setattr(serving, "serve_reader_inputs", lambda _, state, messages, norm: state)
    monkeypatch.setattr(serving, "_split_attention", lambda _, positions, state, **kwargs: torch.zeros_like(state))
    anchor = torch.zeros(1, 1)
    first_ple = torch.arange(8.0).reshape(1, 8, 1)
    second_ple = torch.arange(2.0, 4.0).reshape(1, 2, 1)
    first, messages = serving._core_pass(
        layers, None, anchor, None, 1, True, {}, core_start=6, block_size=1, ple=first_ple
    )
    second, _ = serving._core_pass(
        layers, None, anchor, messages, 0, False, {}, core_start=6, block_size=1, ple=second_ple
    )
    coef = F.gelu(torch.ones_like(anchor), approximate="tanh")
    torch.testing.assert_close(first, coef * 13)
    torch.testing.assert_close(second, coef * 10)
