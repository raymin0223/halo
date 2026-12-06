"""Check native projection routing and the full-vocabulary rollout contract."""

# ruff: noqa: PLC0415
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F


@pytest.fixture
def serving(monkeypatch):
    pytest.importorskip("vllm")
    here = Path(__file__).resolve().parent
    monkeypatch.syspath_prepend(str(here))
    monkeypatch.syspath_prepend(str(here / "vllm_plugin"))
    import vllm_looped_gemma

    return vllm_looped_gemma


@pytest.mark.parametrize(("sliding", "tied_kv"), [(True, False), (False, True), (False, False)])
def test_split_native_projections(serving, sliding, tied_kv):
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
    qw, kw, vw = qkv.weight.split((q_size, kv_size, kv_size))
    q, k = F.linear(x[0], qw), F.linear(x[1], kw)
    expected = torch.cat((q, k, k if tied_kv else F.linear(x[2], vw)), dim=-1)
    torch.testing.assert_close(serving._split_attention(attention, None, x), expected)


@pytest.mark.parametrize("full_vocabulary", [True, False])
def test_explicit_training_override_disables_native_special_token_mask(serving, monkeypatch, full_vocabulary):
    # Native Gemma reads two suppressed IDs directly from its stock checkpoint at construction.
    def initialize_stock(model, *, vllm_config, prefix):
        nn.Module.__init__(model)
        text = SimpleNamespace(
            num_hidden_layers=48, num_kv_shared_layers=0, hidden_size_per_layer_input=0, enable_moe_block=False
        )
        model.config = SimpleNamespace(text_config=text, loop_num_passes=1, loop_variant="dory")
        decoder = SimpleNamespace(fast_prefill_enabled=False, layers=[nn.Module() for _ in range(48)])
        model.language_model = SimpleNamespace(model=decoder, compute_logits=torch.clone)
        model._full_attn_layer_idxs = frozenset()
        model._suppress_token_ids = [2, 3]

    monkeypatch.setattr(serving.Gemma4UnifiedForConditionalGeneration, "__init__", initialize_stock)
    overrides = {"suppress_tokens": []} if full_vocabulary else {}
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=1, tensor_parallel_size=1),
        model_config=SimpleNamespace(override_generation_config=overrides),
        quant_config=None,
    )
    net = serving.LoopedGemmaForConditionalGeneration(vllm_config=config)
    logits = net.compute_logits(torch.zeros(1, 5))
    assert torch.isneginf(logits).tolist() == [[False, False, not full_vocabulary, not full_vocabulary, False]]


@pytest.mark.parametrize("passes", [1, 2, 3])
@pytest.mark.parametrize(("variant", "gate"), [("inkling", 0.0), ("dory", 0.0), ("dory", 0.75)])
def test_e4b_last_pass_writes_native_cache(serving, monkeypatch, passes, variant, gate):
    # The suffix consumes the native producer slots (cache_visit 0). Store the
    # visit number, not a constant, so a stale first-pass value fails this check.
    state = torch.zeros(3, 4)
    ple = torch.arange(42).expand(3, 42).unsqueeze(-1)
    visits = {}
    used_slots = []
    core_outputs = []
    layers = list(range(42))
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
            return h + prefix_output
        assert layers == list(range(24, 42))
        assert visits[0] == (positions[0].item(), passes)
        return h

    def core(layers, positions, anchor, previous, cache_visit, collect, kwargs, *, block_size, ple):
        p = len(used_slots) + 1
        if variant == "inkling" or p == 1 or gate == 0:
            assert torch.equal(anchor, prefix_output)
        else:
            radius = prefix_output.norm(dim=-1, keepdim=True)
            feedback = 0.5 * text.loop_gate.tanh() * radius * F.normalize(core_outputs[-1], dim=-1)
            torch.testing.assert_close(anchor, radius * F.normalize(prefix_output + feedback, dim=-1))
            assert not torch.equal(anchor, prefix_output)
        assert previous == (p - 1 if variant == "inkling" and p > 1 else None)
        assert collect == (variant == "inkling" and p < passes) and block_size == 6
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
        _clear_mm_prefix_for_full_attn_layers=lambda: None,
    )
    for offset in (0, 3):
        used_slots.clear()
        core_outputs.clear()
        result = serving.LoopedGemma4E4BForConditionalGeneration.forward(
            model, torch.arange(3), torch.arange(3) + offset
        )
        assert used_slots == [*range(1, passes), 0]
        assert torch.equal(result, core_outputs[-1])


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
