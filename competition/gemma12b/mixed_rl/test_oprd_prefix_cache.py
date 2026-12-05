"""Exercise branching frozen prefix scoring across a sliding-window boundary."""

from array import array

import pytest
import torch
from transformers import Gemma4Config, Gemma4TextConfig, Gemma4UnifiedConfig, Gemma4UnifiedTextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration
from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForConditionalGeneration

from competition.gemma12b.mixed_rl.oprd_prefix_cache import FrozenPrefixReplay, frozen_prefix_lengths
from competition.gemma12b.mixed_rl.oprd_scoring import active_hidden


@pytest.mark.parametrize(
    ("config_type", "text_type", "model_type"),
    [
        (Gemma4Config, Gemma4TextConfig, Gemma4ForConditionalGeneration),
        (Gemma4UnifiedConfig, Gemma4UnifiedTextConfig, Gemma4UnifiedForConditionalGeneration),
    ],
)
def test_frozen_cache_preserves_branch_positions_and_window(config_type, text_type, model_type):
    torch.manual_seed(13)
    text = text_type(
        hidden_size=16,
        intermediate_size=32,
        head_dim=8,
        global_head_dim=8,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=32,
        use_bidirectional_attention=None,
        hidden_size_per_layer_input=0,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention", "sliding_attention"],
    )
    model = model_type(config_type(text_config=text, vision_config=None, audio_config=None)).eval().double()
    branches = (
        array("I", [2, 3, 4, 5, 7, 8, 9, 10, 28, 18]),
        [2, 3, 4, 5, 7, 8, 11, 12, 21],
        [2, 3, 4, 5, 7, 8],
    )
    positions = torch.tensor([5, 2, 7, 5])
    scorer = FrozenPrefixReplay(model)
    with torch.no_grad():
        for seq in branches[:2]:
            expected = active_hidden(model, {"input_ids": torch.tensor([seq])}, positions)
            result = scorer(seq, positions, 6)
            torch.testing.assert_close(result, expected, atol=1e-7, rtol=1e-7)
        exact_positions = torch.tensor([0, 5, 0])
        expected = active_hidden(model, {"input_ids": torch.tensor([branches[-1]])}, exact_positions)
        torch.testing.assert_close(scorer(branches[-1], exact_positions, 6), expected, atol=1e-7, rtol=1e-7)
    assert scorer.input_tokens == 13
    assert scorer.forward_calls == 3
    assert scorer.cache_hits == 2
    assert scorer.cache.get_seq_length() == 6


def test_anchor_assignment_checks_exact_tokens_and_limits_work():
    rows = [
        [3, 5, 17, 20, 25],
        array("I", [3, 5, 17, 20, 21]),
        [3, 5, 35, 42],
        [3, 5, 35, 43, 1, 2, 3],
        [3, 5, 66],
        [3, 58, 17, 20],
    ]
    assert frozen_prefix_lengths(rows, min_length=2, max_length=3) == [3, 3, 3, 3, 0, 0]
    assert frozen_prefix_lengths(rows, min_length=4, max_length=4) == [4, 4, 0, 0, 0, 0]
    assert frozen_prefix_lengths([]) == []
