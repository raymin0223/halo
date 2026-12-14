"""Linear-memory attention masks for single, unpadded Gemma text replay."""

from contextlib import contextmanager

import torch
from torch.nn.attention.varlen import varlen_attn
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.models.attention.sdpa_flex_sliding import _varlen_causal_attention

BACKEND = "halo_oprd_single_text"
HOPPER_LONG_BACKEND = "halo_opd_long_hopper"
HOPPER_DENSE_MASK_MAX_TOKENS = 65_536


def replay_attention(
    module, query, key, value, attention_mask, dropout=0.0, scaling=None, sliding_window=None, **kwargs
):
    if attention_mask is None or attention_mask.ndim != 1:
        return ALL_ATTENTION_FUNCTIONS["sdpa"](
            module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs
        )
    length = query.size(2)
    if dropout or query.size(0) != 1 or key.size(2) != length or not module.is_causal:
        raise ValueError("Expected a single causal text prefix with zero attention dropout")
    # The two cumulative offsets identify the one complete document. Global heads are too wide
    # for flash. Halo's memory-efficient global primitive has both a forward and a backward.
    if sliding_window is None:
        return _varlen_causal_attention(query, key, value, (attention_mask, length), scaling), None
    q, k, v = (x[0].transpose(0, 1) for x in (query, key, value))
    y = varlen_attn(
        q, k, v, attention_mask, attention_mask, length, length, scale=scaling, window_size=(sliding_window - 1, 0)
    )
    return y.unsqueeze(0), None


def enable_replay_attention(model):
    if BACKEND not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(BACKEND, replay_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(BACKEND, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    model.config.get_text_config()._attn_implementation = BACKEND


def hopper_long_attention(module, query, key, value, attention_mask, **kwargs):
    if attention_mask is not None:
        raise ValueError("Long Hopper replay requires one unpadded text prefix")
    offsets = torch.tensor([0, query.size(2)], device=query.device, dtype=torch.int32)
    return replay_attention(module, query, key, value, offsets, **kwargs)


@contextmanager
def long_replay_attention(model, input_tokens):
    """Avoid the dense SDPA mask offset overflow on long Hopper text replay (PyTorch #187227)."""
    text = model.config.get_text_config()
    backend = text._attn_implementation
    device = model.get_input_embeddings().weight.device
    if (
        input_tokens <= HOPPER_DENSE_MASK_MAX_TOKENS
        or backend != "sdpa"
        or device.type != "cuda"
        or torch.cuda.get_device_capability(device)[0] != 9
    ):
        yield False
        return
    if HOPPER_LONG_BACKEND not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(HOPPER_LONG_BACKEND, hopper_long_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(HOPPER_LONG_BACKEND, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    text._attn_implementation = HOPPER_LONG_BACKEND
    try:
        yield True
    finally:
        text._attn_implementation = backend
