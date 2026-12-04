"""Check native projection routing and the full-vocabulary rollout contract."""

# ruff: noqa: PLC0415
from pathlib import Path
from types import SimpleNamespace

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


@pytest.mark.parametrize("sliding", [True, False])
def test_split_native_projections(serving, sliding):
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
    x = torch.randn(3 if sliding else 2, 7, width)
    qw, kw, vw = qkv.weight.split((q_size, kv_size, kv_size))
    q, k = F.linear(x[0], qw), F.linear(x[1], kw)
    expected = torch.cat((q, k, F.linear(x[2], vw) if sliding else k), dim=-1)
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
