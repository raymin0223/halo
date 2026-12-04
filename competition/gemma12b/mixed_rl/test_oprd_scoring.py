"""Native Gemma forward parity and vocabulary binding for the sparse teacher direction."""

import json

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import Gemma4UnifiedConfig, Gemma4UnifiedForConditionalGeneration, Gemma4UnifiedTextConfig

from competition.gemma12b.mixed_rl.oprd_scoring import (
    active_hidden,
    project_logits,
    selected_logits,
    verify_vocabularies,
)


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
