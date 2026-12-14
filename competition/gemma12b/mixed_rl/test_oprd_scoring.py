"""Native Gemma forward parity and vocabulary binding for the sparse teacher direction."""

import json
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import Gemma4UnifiedConfig, Gemma4UnifiedForConditionalGeneration, Gemma4UnifiedTextConfig

from competition.gemma12b.looped.modeling_looped_e4b import LoopedGemma4E4BForConditionalGeneration
from competition.gemma12b.mixed_rl.oprd_attention import BACKEND
from competition.gemma12b.mixed_rl.oprd_scoring import (
    active_hidden,
    load_gemma,
    project_logits,
    selected_logits,
    verify_vocabularies,
)
from competition.gemma12b.native_e4b import STOCK_E4B_ARCHITECTURE


@pytest.mark.parametrize("backprop", ["full_loop_backprop", "last_pass_backprop"])
def test_older_e4b_student_uses_current_reader_checkpointing(tmp_path, monkeypatch, backprop):
    model_class = LoopedGemma4E4BForConditionalGeneration
    (tmp_path / "config.json").write_text(json.dumps({"architectures": [model_class.__name__]}))
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="gemma4", get_text_config=lambda: SimpleNamespace(vocab_size=16)),
        get_output_embeddings=lambda: torch.nn.Linear(8, 16),
        train=lambda: None,
    )

    def load_model(path, **kwargs):
        assert path == str(tmp_path)
        assert kwargs["model_class"] is model_class
        assert kwargs["trust_remote_code"] is False
        return model

    monkeypatch.setattr("competition.gemma12b.mixed_rl.oprd_scoring.auto_load_model", load_model)
    assert load_gemma(tmp_path, "cpu", frozen=False, **{backprop: True}) is model


def test_sparse_projection_includes_native_softcap_and_causal_positions():
    torch.manual_seed(13)
    text = Gemma4UnifiedTextConfig(
        num_hidden_layers=2,
        hidden_size=16,
        intermediate_size=32,
        head_dim=8,
        global_head_dim=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_global_key_value_heads=1,
        layer_types=["sliding_attention", "full_attention"],
        hidden_size_per_layer_input=0,
        vocab_size=128,
        final_logit_softcapping=0.25,
    )
    model = Gemma4UnifiedForConditionalGeneration(
        Gemma4UnifiedConfig(text_config=text, vision_config=None, audio_config=None)
    ).eval()
    tokens = torch.tensor([[2, 3, 5, 7], [2, 11, 13, 17]])
    positions = torch.tensor([1, 4, 6])
    native = model(input_ids=tokens, use_cache=False).logits.flatten(0, 1)[positions]
    hidden = active_hidden(model, {"input_ids": tokens}, positions)
    logits = project_logits(model, hidden)
    ids = torch.tensor([[1, 5, 97], [2, 11, 83], [17, 3, 71]])
    sparse_logits = selected_logits(model, hidden, ids)
    torch.testing.assert_close(logits, native)
    torch.testing.assert_close(sparse_logits, native.gather(1, ids))
    assert not sparse_logits.requires_grad
    assert logits.requires_grad
    with pytest.raises(ValueError, match="depth"):
        active_hidden(model, {"input_ids": tokens}, positions, depth=3)


def test_output_token_mapping_rejects_reordered_ids_or_missing_output_rows(tmp_path):
    for name, mapping, width in (
        ("student", {"a": 0, "b": 1}, 2),
        ("reference", {"b": 0, "a": 1}, 2),
        ("padded", {"a": 0, "b": 1}, 3),
    ):
        path = tmp_path / name
        path.mkdir()
        Tokenizer(WordLevel(mapping, unk_token="b")).save(str(path / "tokenizer.json"))
        (path / "config.json").write_text(json.dumps({"text_config": {"vocab_size": width}}))
    student = tmp_path / "student"
    assert verify_vocabularies(student, student, student) == 2
    with pytest.raises(ValueError, match="same token-to-ID"):
        verify_vocabularies(student, student, tmp_path / "reference")
    with pytest.raises(ValueError, match="every output column"):
        verify_vocabularies(student, tmp_path / "padded", student)


def test_stock_e4b_replay_keeps_full_sequence_with_cumulative_offsets():
    length = 1025
    ids = torch.arange(length).unsqueeze(0)
    positions = torch.tensor([2, length - 2])
    hidden = ids.unsqueeze(-1)

    def base_model(**kwargs):
        torch.testing.assert_close(kwargs["logits_to_keep"], ids[0])
        for offsets in kwargs["attention_mask"].values():
            assert offsets.tolist() == [0, length]
        assert "loop_num_passes" not in kwargs
        return SimpleNamespace(last_hidden_state=hidden)

    model = SimpleNamespace(
        config=SimpleNamespace(
            architectures=[STOCK_E4B_ARCHITECTURE],
            get_text_config=lambda: SimpleNamespace(_attn_implementation=BACKEND),
        ),
        get_input_embeddings=lambda: SimpleNamespace(weight=torch.empty(1)),
        base_model=base_model,
    )
    torch.testing.assert_close(active_hidden(model, {"input_ids": ids}, positions, depth=1), hidden[0, positions])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Native sparse CUDA replay kernels")
@pytest.mark.parametrize("window,dim", [(64, 256), (None, 512)])
def test_single_prefix_attention_and_gradients_against_dense_mask(window, dim):
    from types import SimpleNamespace  # noqa: PLC0415

    from competition.gemma12b.mixed_rl.oprd_attention import replay_attention  # noqa: PLC0415

    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("This replay path targets B200")
    torch.manual_seed(121)
    n = 137
    q, k, v = [torch.randn(1, h, n, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True) for h in (4, 2, 2)]
    offsets = torch.tensor([0, n], device="cuda", dtype=torch.int32)
    fast, _ = replay_attention(
        SimpleNamespace(is_causal=True), q, k, v, offsets, scaling=dim**-0.5, sliding_window=window
    )
    pos = torch.arange(n, device="cuda")
    allowed = pos[None] <= pos[:, None]
    if window:
        allowed &= pos[:, None] - pos[None] < window
    dense = torch.nn.functional.scaled_dot_product_attention(
        q.float(),
        k.float().repeat_interleave(2, 1),
        v.float().repeat_interleave(2, 1),
        attn_mask=allowed,
        scale=dim**-0.5,
    ).transpose(1, 2)
    delta = torch.randn_like(fast)
    gf = torch.autograd.grad(fast, (q, k, v), delta)
    gd = torch.autograd.grad(dense, (q, k, v), delta.float())
    for actual, reference in zip((fast, *gf), (dense, *gd), strict=True):
        relative_rms = (actual.float() - reference.float()).norm() / reference.float().norm()
        assert relative_rms < 0.012
