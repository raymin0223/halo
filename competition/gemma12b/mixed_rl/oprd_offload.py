"""Store a shared recurrent checkpoint input once while replaying one long student call."""

import weakref
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from competition.gemma12b.mixed_rl.oprd_attention import BACKEND

# B200 probes with a BF16 12B secondary replica peaked at 75.3, 111.1 and
# 111.0 GiB reserved at these ceilings. Excluding the 22.5 GiB resident
# weights gives 52.8, 88.6 and 88.5 GiB of additional allocator demand.
_LONG_REPLAY_BUDGETS = {1: (45_056, 64), 2: (40_960, 100), 3: (36_864, 100)}

# E4B depth three reserved 147.7 GiB at 49,152 tokens, including already
# accumulated gradients. Its warm live tensors used 28.9 GiB before the call.
_E4B_REPLAY_BUDGET = (49_152, 132)


def _matches_e4b_attention(text):
    if not getattr(text, "is_heterogeneous", False):
        return (
            text.num_attention_heads,
            text.num_key_value_heads,
            text.head_dim,
            getattr(text, "global_head_dim", None),
        ) == (8, 2, 256, 512)

    # Saved checkpoints express the full-attention head width as a layer override.
    if list(text.layer_types) != (["sliding_attention"] * 5 + ["full_attention"]) * 7:
        return False
    return all(
        (layer.num_attention_heads, layer.num_key_value_heads, layer.head_dim)
        == (8, 2, 512 if kind == "full_attention" else 256)
        for kind, layer in zip(text.layer_types, text.per_layer_config, strict=True)
    )


def can_keep_long_replay_on_gpu(student, length, depth, *, chunk_tokens):
    """Admit a long call on a secondary replica using measured B200 headroom."""
    if depth not in _LONG_REPLAY_BUDGETS or chunk_tokens > 128:
        return False

    weight = student.get_input_embeddings().weight
    config = student.config
    if (
        weight.device.type != "cuda"
        or weight.dtype != torch.bfloat16
        or getattr(config, "loop_variant", None) != "inkling"
        or getattr(config, "loop_reader_layout", None) != "split_qkv"
        or getattr(config, "loop_gate_rank", None) != 64
        or not student.is_activation_checkpointing
    ):
        return False

    text = config.get_text_config()
    geometry = (config.model_type, text.num_hidden_layers, text.hidden_size, text.intermediate_size)
    if geometry == ("gemma4_unified", 48, 3840, 15360):
        budget = _LONG_REPLAY_BUDGETS[depth]
    elif (
        geometry == ("gemma4", 42, 2560, 10240)
        and (
            text.num_kv_shared_layers,
            text.hidden_size_per_layer_input,
            text.sliding_window,
            text.use_double_wide_mlp,
        )
        == (18, 256, 512, False)
        and _matches_e4b_attention(text)
    ):
        budget = _E4B_REPLAY_BUDGET
    else:
        return False

    if (
        length > budget[0]
        or text.vocab_size != 262_144
        or text.enable_moe_block
        or text._attn_implementation != BACKEND
        or torch.cuda.get_device_capability(weight.device) != (10, 0)
    ):
        return False

    # Driver free bytes account for peer processes. Add only whole cached segments
    # without active allocations, which exclude already accumulated gradients.
    free, _ = torch.cuda.mem_get_info(weight.device)
    reclaimable = 0
    if torch.cuda.get_allocator_backend() == "native":
        stats = torch.cuda.memory_stats(weight.device)
        active = stats.get("active_bytes.all.current")
        fragmented = stats.get("inactive_split_bytes.all.current")
        if active is not None and fragmented is not None:
            reclaimable = max(0, stats.get("reserved_bytes.all.current", 0) - active - fragmented)
    return free + reclaimable >= budget[1] * 2**30


@dataclass(slots=True)
class _Saved:
    device: torch.device
    host: torch.Tensor
    remaining: int = 1
    restored: torch.Tensor | None = None

    def unpack(self):
        value = self.restored if self.restored is not None else self.host.to(self.device)
        self.remaining -= 1
        # Checkpointed layers of one pass consume the same immutable B and C messages consecutively.
        # Release the restored device copy immediately after the last recorded use.
        self.restored = value if self.remaining > 0 else None
        return value


@contextmanager
def offload_replay_checkpoints():
    seen = {}

    def pack(tensor):
        # B/C messages are [batch, sequence, hidden] FP32. Other activations are single-use
        # or small. A weak key and version check avoid aliasing a reused Python id or a new value.
        message = tensor.ndim == 3 and tensor.dtype == torch.float32
        if message:
            previous = seen.get(id(tensor))
            if previous and previous[0]() is tensor and previous[1] == tensor._version:
                previous[2].remaining += 1
                return previous[2]
        saved = _Saved(tensor.device, tensor.detach().cpu())
        if message:
            seen[id(tensor)] = weakref.ref(tensor), tensor._version, saved
        return saved

    try:
        with torch.autograd.graph.saved_tensors_hooks(pack, _Saved.unpack):
            yield
    finally:
        # Autograd owns each saved handle until its backward. Drop the forward lookup right away.
        seen.clear()
