"""Reuse immutable scorer K/V across text prefixes that diverge after a shared anchor."""

from array import array
from bisect import bisect_left, bisect_right
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch.nn.attention.bias import CausalVariant
from torch.nn.attention.varlen import varlen_attn
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from competition.gemma12b.mixed_rl.oprd_attention import BACKEND
from competition.gemma12b.mixed_rl.oprd_scoring import active_hidden

MAX_ANCHOR_TOKENS = 8_192
PREFIX_BACKEND = "halo_oprd_frozen_prefix"
TOKEN_BYTES = array("I").itemsize


def _tokens_to_bytes(tokens):
    return (tokens if isinstance(tokens, array) and tokens.typecode == "I" else array("I", tokens)).tobytes()


def _common_tokens(left, right):
    # Byte sorting keeps all equal token prefixes adjacent, regardless of native endianness.
    low, high = 0, min(len(left), len(right)) // TOKEN_BYTES + 1
    while low + 1 < high:
        mid = (low + high) // 2
        if left[: mid * TOKEN_BYTES] == right[: mid * TOKEN_BYTES]:
            low = mid
        else:
            high = mid
    return low


def frozen_prefix_lengths(sequences, *, min_length=1_025, max_length=MAX_ANCHOR_TOKENS):
    """Assign each sequence one exact shared anchor, favouring longer common prefixes."""
    if not 0 < min_length <= max_length <= MAX_ANCHOR_TOKENS:
        raise ValueError("Expected ordered positive frozen prefix bounds")
    sorted_keys = sorted(
        (_tokens_to_bytes(tokens[:max_length]), i) for i, tokens in enumerate(sequences) if len(tokens) >= min_length
    )
    keys = [key for key, _ in sorted_keys]
    edges = [(_common_tokens(left, right), i) for i, (left, right) in enumerate(zip(keys[:-1], keys[1:], strict=True))]
    lengths = [0] * len(sequences)
    visited = set()
    for length, i in sorted(edges, key=lambda edge: -edge[0]):
        if length < min_length:
            break
        anchor = keys[i][: length * TOKEN_BYTES]
        if anchor in visited:
            continue
        visited.add(anchor)
        candidates = [
            index
            for _, index in sorted_keys[
                bisect_left(keys, anchor) : bisect_right(
                    keys, anchor + b"\xff" * (max_length * TOKEN_BYTES - len(anchor))
                )
            ]
            if not lengths[index]
        ]
        if len(candidates) > 1:
            for index in candidates:
                lengths[index] = length
    return lengths


class _ReadOnlyPrefixCache(Cache):
    """A branch consumes the saved prefix without modifying it or retaining its own K/V."""

    def __init__(self, prefix):
        super().__init__(layers=prefix.layers)

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        layer = self.layers[layer_idx]
        if not layer.is_initialized:
            raise RuntimeError("A frozen prefix must have initialized every K/V producing layer")
        return torch.cat((layer.keys, key_states), dim=-2), torch.cat((layer.values, value_states), dim=-2)


@dataclass(frozen=True, slots=True)
class _Offsets:
    query: torch.Tensor
    keys: torch.Tensor


def _prefix_attention(
    module, query, key, value, attention_mask, dropout=0.0, scaling=None, sliding_window=None, **kwargs
):
    if dropout or query.shape[0] != 1 or not module.is_causal or not isinstance(attention_mask, _Offsets):
        raise ValueError("Frozen prefix replay requires one dropout-free causal text sequence")
    q_len, kv_len = query.shape[2], key.shape[2]
    q_starts, k_starts = attention_mask.query, attention_mask.keys
    if sliding_window is not None:
        q, k, v = (states[0].transpose(0, 1) for states in (query, key, value))
        result = varlen_attn(
            q, k, v, q_starts, k_starts, q_len, kv_len, scale=scaling, window_size=(sliding_window - 1, 0)
        )
        return result.unsqueeze(0), None

    # Memory-efficient attention supports the 512-wide global heads and rectangular causal masks.
    # Each suffix query is at offset kv_len - q_len among the keys.
    group = query.shape[1] // key.shape[1]
    q = query.transpose(1, 2)
    k = key.transpose(1, 2).repeat_interleave(group, dim=2)
    v = value.transpose(1, 2).repeat_interleave(group, dim=2)
    output, *_ = torch.ops.aten._efficient_attention_forward(
        q,
        k,
        v,
        None,
        q_starts,
        k_starts,
        q_len,
        kv_len,
        0.0,
        int(CausalVariant.LOWER_RIGHT),
        compute_log_sumexp=False,
        scale=scaling,
    )
    return output, None


class FrozenPrefixReplay:
    """Thread-local one-anchor cache for a frozen scorer, called under its existing model lock."""

    def __init__(self, model):
        self.model = model
        self.text = model.config.get_text_config()
        self.device = model.get_input_embeddings().weight.device
        self.enabled = (
            model.config.model_type in {"gemma4", "gemma4_unified"}
            and not model.training
            and not self.text.attention_dropout
            and self.text.use_bidirectional_attention in (None, "vision")
            and set(self.text.layer_types) <= {"full_attention", "sliding_attention"}
            and all(
                self.text.rope_parameters.get(kind, {}).get("rope_type") in {"default", "proportional"}
                for kind in set(self.text.layer_types)
            )
        )
        self.anchor = None
        self.cache = None
        self.anchor_hidden = None
        self.input_tokens = 0
        self.forward_calls = 0
        self.cache_hits = 0

    @contextmanager
    def _attention(self, query_length, past_length):
        backend = self.text._attn_implementation
        if backend != BACKEND:
            yield None
            return

        if PREFIX_BACKEND not in ALL_ATTENTION_FUNCTIONS:
            ALL_ATTENTION_FUNCTIONS.register(PREFIX_BACKEND, _prefix_attention)

        def offsets(length):
            return torch.tensor([0, length], device=self.device, dtype=torch.int32)

        query_offsets = offsets(query_length)
        self.text._attn_implementation = PREFIX_BACKEND
        try:
            yield {
                "full_attention": _Offsets(query_offsets, offsets(past_length + query_length)),
                "sliding_attention": _Offsets(
                    query_offsets, offsets(min(past_length, self.text.sliding_window - 1) + query_length)
                ),
            }
        finally:
            self.text._attn_implementation = backend

    def _forward(self, ids, cache, past_length):
        with self._attention(ids.size(1), past_length) as mask:
            hidden = self.model.base_model(
                input_ids=ids, attention_mask=mask, cache=cache, use_cache=True, return_dict=True
            ).last_hidden_state[0]
        self.input_tokens += ids.size(1)
        self.forward_calls += 1
        return hidden

    @torch.no_grad()
    def __call__(self, input_ids, positions, prefix_length):
        """Return predictor rows in request order, including any inside the shared anchor."""
        if prefix_length > min(len(input_ids), MAX_ANCHOR_TOKENS) or prefix_length < 0:
            raise ValueError("The shared anchor exceeds the input or cache bound")
        if not prefix_length or not self.enabled:
            self.anchor = self.cache = self.anchor_hidden = None
            self.input_tokens += len(input_ids)
            self.forward_calls += 1
            return active_hidden(self.model, {"input_ids": torch.tensor([input_ids], dtype=torch.long)}, positions)

        anchor = _tokens_to_bytes(input_ids[:prefix_length])
        if anchor != self.anchor:
            self.cache = DynamicCache(config=self.text)
            self.anchor_hidden = None
            prefix = torch.tensor([input_ids[:prefix_length]], device=self.device, dtype=torch.long)
            self.anchor_hidden = self._forward(prefix, self.cache, 0)
            # Sliding layers originally retain a tail view that can keep the entire prefilling allocation alive.
            for layer in self.cache.layers:
                if layer.is_sliding and layer.get_seq_length() >= layer.sliding_window:
                    layer.keys = layer.keys.clone()
                    layer.values = layer.values.clone()
            self.anchor = anchor
        else:
            self.cache_hits += 1

        positions = positions.cpu()
        prefix_rows = (positions < prefix_length).nonzero(as_tuple=True)[0]
        suffix_rows = (positions >= prefix_length).nonzero(as_tuple=True)[0]
        if not len(suffix_rows):
            return self.anchor_hidden.index_select(0, positions.to(self.device))

        suffix = torch.tensor([input_ids[prefix_length:]], device=self.device, dtype=torch.long)
        suffix_hidden = self._forward(suffix, _ReadOnlyPrefixCache(self.cache), prefix_length)
        if not len(prefix_rows):
            return suffix_hidden.index_select(0, (positions - prefix_length).to(self.device))

        result = self.anchor_hidden.new_empty((len(positions), self.anchor_hidden.size(-1)))
        result.index_copy_(0, prefix_rows.to(self.device), self.anchor_hidden[positions[prefix_rows].to(self.device)])
        result.index_copy_(
            0, suffix_rows.to(self.device), suffix_hidden[(positions[suffix_rows] - prefix_length).to(self.device)]
        )
        return result
