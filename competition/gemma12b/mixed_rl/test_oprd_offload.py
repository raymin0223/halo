"""Long replay retains one host copy of each repeated, immutable Inkling message."""

import copy
from unittest.mock import patch

import torch
from transformers import Gemma4UnifiedConfig, Gemma4UnifiedTextConfig

from competition.gemma12b.looped.modeling_looped_gemma import LoopedGemmaForConditionalGeneration
from competition.gemma12b.mixed_rl.oprd_offload import _Saved, offload_replay_checkpoints
from competition.gemma12b.mixed_rl.oprd_scoring import active_hidden


def test_repeated_messages_transfer_once_and_preserve_backprop():
    torch.manual_seed(84)
    text = Gemma4UnifiedTextConfig(
        hidden_size=16,
        intermediate_size=32,
        head_dim=8,
        global_head_dim=8,
        num_hidden_layers=48,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_global_key_value_heads=1,
        vocab_size=32,
        hidden_size_per_layer_input=0,
        attention_k_eq_v=True,
        layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 8,
    )
    model = LoopedGemmaForConditionalGeneration(
        Gemma4UnifiedConfig(
            text_config=text,
            vision_config=None,
            audio_config=None,
            loop_variant="inkling",
            loop_num_passes=3,
            loop_gate_rank=4,
            loop_reader_layout="split_qkv",
        )
    )
    # Open the controllers to exercise differentiation through *both* earlier passes' messages.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "up_weight" in name or "gain.weight" in name:
                p.normal_(std=0.015)
    clone = copy.deepcopy(model)
    target_ids = torch.tensor([[2, 3, 4, 5, 6]])
    saved = []

    def build_handle(*args):
        handle = _Saved(*args)
        saved.append(handle)
        return handle

    def forward(net):
        net.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        return active_hidden(net, {"input_ids": target_ids}, torch.tensor([2, 4]), depth=3)

    expected = forward(model)
    expected.square().sum().backward()
    with patch("competition.gemma12b.mixed_rl.oprd_offload._Saved", side_effect=build_handle) as factory:
        factory.unpack = _Saved.unpack
        with offload_replay_checkpoints():
            actual = forward(clone)
    messages = [h for h in saved if h.remaining == 24]
    assert len(messages) == 4
    actual.square().sum().backward()
    assert all(h.remaining == 0 and h.restored is None for h in messages)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for p, q in zip(model.parameters(), clone.parameters(), strict=True):
        if p.grad is None:
            assert q.grad is None
        else:
            torch.testing.assert_close(q.grad, p.grad, rtol=0, atol=0)
