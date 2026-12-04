"""Linear-memory attention masks for single, unpadded Gemma text replay on B200."""

from torch.nn.attention.varlen import varlen_attn
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.models.attention.sdpa_flex_sliding import _varlen_causal_attention

BACKEND = "halo_oprd_single_text"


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
