"""Long replay retains one host copy of each repeated, immutable Inkling message."""

import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import Gemma4TextConfig, Gemma4UnifiedConfig, Gemma4UnifiedTextConfig

from competition.gemma12b.looped.modeling_looped_gemma import LoopedGemmaForConditionalGeneration
from competition.gemma12b.mixed_rl.oprd_attention import BACKEND
from competition.gemma12b.mixed_rl.oprd_offload import (
    _Saved,
    can_keep_long_replay_on_gpu,
    offload_replay_checkpoints,
)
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


@pytest.fixture
def replay_gpu(monkeypatch):
    gib = 2**30
    device = torch.device("cuda:3")
    text = SimpleNamespace(
        num_hidden_layers=48,
        hidden_size=3840,
        intermediate_size=15360,
        vocab_size=262_144,
        enable_moe_block=False,
        _attn_implementation=BACKEND,
    )
    config = SimpleNamespace(
        model_type="gemma4_unified",
        loop_variant="inkling",
        loop_reader_layout="split_qkv",
        loop_gate_rank=64,
        get_text_config=lambda: text,
    )
    weight = SimpleNamespace(device=device, dtype=torch.bfloat16)
    student = SimpleNamespace(
        config=config,
        get_input_embeddings=lambda: SimpleNamespace(weight=weight),
        is_activation_checkpointing=True,
    )
    stats = {
        "reserved_bytes.all.current": 0,
        "active_bytes.all.current": 0,
        "inactive_split_bytes.all.current": 0,
    }
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 0))
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda _: stats)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")

    def set_free_memory(free):
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (free * gib, 179 * gib))

    return student, stats, weight, set_free_memory


@pytest.mark.parametrize(("depth", "limit", "budget"), [(1, 45_056, 64), (2, 40_960, 100), (3, 36_864, 100)])
def test_long_residency_respects_measured_limits_and_free_memory(replay_gpu, depth, limit, budget):
    student, _, _, set_free_memory = replay_gpu
    set_free_memory(budget)
    assert can_keep_long_replay_on_gpu(student, limit, depth, chunk_tokens=128)
    assert not can_keep_long_replay_on_gpu(student, limit + 1, depth, chunk_tokens=128)
    assert not can_keep_long_replay_on_gpu(student, limit, depth, chunk_tokens=256)

    set_free_memory(budget - 1)
    assert not can_keep_long_replay_on_gpu(student, limit, depth, chunk_tokens=128)


def test_long_residency_excludes_fragmented_cache_and_live_gradients(replay_gpu, monkeypatch):
    student, stats, _, set_free_memory = replay_gpu
    gib = 2**30
    set_free_memory(70)
    stats.update(
        {
            "reserved_bytes.all.current": 109 * gib,
            "active_bytes.all.current": 53 * gib,
            "inactive_split_bytes.all.current": 24 * gib,
        }
    )
    assert can_keep_long_replay_on_gpu(student, 40_000, 2, chunk_tokens=128)

    # More accumulated gradients consume capacity within the same reservation.
    stats["active_bytes.all.current"] = 57 * gib
    assert not can_keep_long_replay_on_gpu(student, 40_000, 2, chunk_tokens=128)

    stats["active_bytes.all.current"] = 53 * gib
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "cudaMallocAsync")
    assert not can_keep_long_replay_on_gpu(student, 40_000, 2, chunk_tokens=128)


def test_e4b_residency_requires_measured_geometry_and_headroom(replay_gpu):
    student, _, _, set_free_memory = replay_gpu
    student.config.model_type = "gemma4"
    text = student.config.get_text_config()
    vars(text).update(
        num_hidden_layers=42,
        hidden_size=2560,
        intermediate_size=10240,
        num_kv_shared_layers=18,
        hidden_size_per_layer_input=256,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=256,
        global_head_dim=512,
        sliding_window=512,
        use_double_wide_mlp=False,
    )
    set_free_memory(132)
    for depth in (1, 2, 3):
        assert can_keep_long_replay_on_gpu(student, 49_152, depth, chunk_tokens=128)
        assert not can_keep_long_replay_on_gpu(student, 49_153, depth, chunk_tokens=128)
    set_free_memory(131)
    assert not can_keep_long_replay_on_gpu(student, 49_152, 3, chunk_tokens=128)
    set_free_memory(132)
    text.num_kv_shared_layers = 0
    assert not can_keep_long_replay_on_gpu(student, 49_152, 3, chunk_tokens=128)


@pytest.mark.parametrize(("full_head_dim", "admitted"), [(512, True), (384, False)])
def test_e4b_residency_uses_checkpoint_layer_head_dimensions(replay_gpu, full_head_dim, admitted):
    student, _, _, set_free_memory = replay_gpu
    text = Gemma4TextConfig(
        num_hidden_layers=42,
        hidden_size=2560,
        intermediate_size=10240,
        num_kv_shared_layers=18,
        hidden_size_per_layer_input=256,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=256,
        sliding_window=512,
        use_double_wide_mlp=False,
        vocab_size=262_144,
        layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 7,
    )
    text.per_layer_config = {i: {"head_dim": full_head_dim} for i in range(5, 42, 6)}
    text._attn_implementation = BACKEND
    student.config.model_type = "gemma4"
    student.config.get_text_config = lambda: text
    set_free_memory(132)
    assert can_keep_long_replay_on_gpu(student, 49_152, 3, chunk_tokens=128) is admitted


def test_long_residency_rejects_unmeasured_configurations(replay_gpu, monkeypatch):
    student, _, weight, set_free_memory = replay_gpu
    set_free_memory(140)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    assert not can_keep_long_replay_on_gpu(student, 35_000, 3, chunk_tokens=128)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 0))
    student.is_activation_checkpointing = False
    assert not can_keep_long_replay_on_gpu(student, 35_000, 3, chunk_tokens=128)
    student.is_activation_checkpointing = True

    weight.dtype = torch.float32
    assert not can_keep_long_replay_on_gpu(student, 35_000, 3, chunk_tokens=128)
    weight.dtype = torch.bfloat16
    student.config.get_text_config()._attn_implementation = "sdpa"
    assert not can_keep_long_replay_on_gpu(student, 35_000, 3, chunk_tokens=128)
