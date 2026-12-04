"""A shared 24-layer recurrent core in the 48-layer Gemma 4 Unified decoder."""

from contextlib import nullcontext
from copy import deepcopy

import torch
from transformers.cache_utils import DynamicCache, KVSharingDict
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma4_unified.modeling_gemma4_unified import (
    Gemma4UnifiedForConditionalGeneration,
    Gemma4UnifiedTextAttention,
    Gemma4UnifiedTextDecoderLayer,
    Gemma4UnifiedTextModel,
    Gemma4UnifiedTextModelOutputWithPast,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from .loop_readers import MessageReader, PackedMessageReaders, dory_loop_input, dory_unit


def _validate_passes(passes):
    if type(passes) is not int or passes not in (1, 2, 3):
        raise ValueError("loop_num_passes must be 1, 2 or 3.")
    return passes


def _validate_backprop(passes):
    if type(passes) is not int or passes < 0:
        raise ValueError("loop_backprop_passes must be 0 (full BPTT) or a positive integer.")
    return passes


class _CoreCacheView:
    """Translate the physical attention index without mutating a shared layer."""

    def __init__(self, cache, pass_number):
        self.cache = cache
        self.offset = 36 + (pass_number - 1) * 24

    def update(self, keys, values, layer_idx, **kwargs):
        return self.cache.update(keys, values, layer_idx + self.offset, **kwargs)


def _prepare_cache(cache, config, passes):
    required = 48 + (passes - 1) * 24
    if not cache.layers:
        cache.layers.extend(DynamicCache(config=config).layers)
    if len(cache.layers) == 48 and required > 48 and cache.get_seq_length() == 0:
        for _ in range(passes - 1):
            cache.layers.extend(deepcopy(cache.layers[12:36]))
    if len(cache.layers) != required:
        raise ValueError(f"Expected {required} KV slots for {passes} passes; start a fresh cache when changing depth.")


class SplitInputAttention(Gemma4UnifiedTextAttention):
    """Use Gemma's original projections and attention backend with per-stream reader inputs."""

    def forward(
        self,
        hidden_states,
        *,
        split_inputs=False,
        position_embeddings,
        attention_mask,
        shared_kv_states,
        cache=None,
        **kwargs,
    ):
        if not split_inputs:
            return super().forward(
                hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=cache, **kwargs
            )
        # Global K and V share the raw K projection. Each input retains its native batch and token axes.
        query_input, kv_input = hidden_states[0], hidden_states[1]
        batch, length = query_input.shape[:2]
        head_shape = (batch, length, -1, self.head_dim)
        q = self.q_proj(query_input).view(head_shape)
        k = self.k_proj(kv_input).view(head_shape)
        v = self.v_proj(hidden_states[2]).view(head_shape) if self.is_sliding else k

        cos, sin = position_embeddings
        q = apply_rotary_pos_emb(self.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)
        k = apply_rotary_pos_emb(self.k_norm(k), cos, sin, unsqueeze_dim=2).transpose(1, 2)
        v = self.v_norm(v).transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx, kwargs=kwargs)
        if self.store_full_length_kv:
            shared_kv_states[self.layer_type] = k, v
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = attention(
            self,
            q,
            k,
            v,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        return self.o_proj(context.reshape(batch, length, -1).contiguous()), weights


class LoopedGemmaDecoderLayer(Gemma4UnifiedTextDecoderLayer):
    def forward(self, hidden_states, message_b=None, message_c=None, *, collect_delta=False, **kwargs):
        if self.split_readers and message_b is not None:
            streams = self.attention_readers(hidden_states, (message_b, message_c))
            # Stock BF16 decode normalizes one [batch, tokens, width] tensor. Folding streams
            # into the row count can change the reduction kernel and its rounding at one token.
            attn_input = tuple(self.input_layernorm(stream) for stream in streams.unbind(0))
            kwargs["split_inputs"] = True
        else:
            state = (
                hidden_states if message_b is None else self.attention_reader(hidden_states, (message_b, message_c))
            )
            attn_input = self.input_layernorm(state)
        attention, _ = self.self_attn(hidden_states=attn_input, **kwargs)
        attention = self.post_attention_layernorm(attention)
        intermediate = hidden_states + attention
        mlp_input = intermediate
        if message_b is not None:
            mlp_input = self.mlp_reader(intermediate, (message_b, message_c))
        feedforward = self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(mlp_input)))
        output = (intermediate + feedforward) * self.layer_scalar
        delta = attention.float() + feedforward.float() if collect_delta else None
        return output, delta


class LoopedGemmaTextModel(Gemma4UnifiedTextModel):
    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        logits_to_keep=0,
        loop_num_passes=None,
        loop_backprop_passes=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds.")
        h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        passes = self.loop_num_passes if loop_num_passes is None else _validate_passes(loop_num_passes)
        backprop = (
            self.loop_backprop_passes if loop_backprop_passes is None else _validate_backprop(loop_backprop_passes)
        )
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if cache is not None:
            _prepare_cache(cache, self.config, passes)
        if position_ids is None:
            start = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(h.shape[1], device=h.device) + start).unsqueeze(0)
        if not isinstance(attention_mask, dict):
            mask_args = {
                "config": self.config,
                "inputs_embeds": h,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": position_ids,
            }
            attention_mask = {
                "full_attention": create_causal_mask(**mask_args),
                "sliding_attention": create_sliding_window_causal_mask(**mask_args),
            }
        rope = {kind: self.rotary_emb(h, position_ids, kind) for kind in self.unique_layer_types}
        shared = kwargs.pop("shared_kv_states", None)
        if not isinstance(shared, KVSharingDict):
            shared = KVSharingDict(shared)
        layer_args = {
            kind: dict(
                kwargs,
                position_embeddings=positions,
                attention_mask=attention_mask[kind],
                position_ids=position_ids,
                shared_kv_states=shared,
            )
            for kind, positions in rope.items()
        }
        for i in range(12):
            h = self.layers[i](h, cache=cache, **layer_args[self.config.layer_types[i]])
        anchor = h
        previous = (None, None)
        for p in range(passes):
            pass_cache = _CoreCacheView(cache, p) if p and cache is not None else cache
            # Keep the prefix graph alive via the fresh anchor in each tracked pass.
            # The untracked prefix of the recurrence retains no intermediate activations.
            grad_context = torch.no_grad() if backprop and p < passes - backprop else nullcontext()
            with grad_context:
                if self.loop_variant == "dory":
                    h = dory_loop_input(anchor, h, unit_boundary=self.unit_boundary, first=p == 0)
                    for i in range(12, 36):
                        h = self.layers[i](h, cache=pass_cache, **layer_args[self.config.layer_types[i]])
                    if self.unit_boundary:
                        h = dory_unit(h)
                else:
                    h, previous = self._inkling_pass(anchor, previous, p + 1 < passes, pass_cache, layer_args)
        for i in range(36, 48):
            h = self.layers[i](h, cache=cache, **layer_args[self.config.layer_types[i]])
        return Gemma4UnifiedTextModelOutputWithPast(
            last_hidden_state=self.norm(h),
            cache=cache,
            shared_kv_states=shared if kwargs.get("return_shared_kv_states", False) else None,
        )

    def _inkling_pass(self, anchor, previous, collect, cache, layer_args):
        h = anchor
        message_b = message_c = None
        for i in range(12, 36):
            h, delta = self.layers[i](
                h, *previous, collect_delta=collect, cache=cache, **layer_args[self.config.layer_types[i]]
            )
            if collect:
                if i < 24:
                    message_b = delta if message_b is None else message_b + delta
                else:
                    message_c = delta if message_c is None else message_c + delta
        return h, (message_b, message_c)


class LoopedGemmaForConditionalGeneration(Gemma4UnifiedForConditionalGeneration):
    _no_split_modules = ["Gemma4UnifiedTextDecoderLayer", "LoopedGemmaDecoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        text = self.model.language_model
        if len(text.layers) != 48 or text.config.num_kv_shared_layers or text.config.hidden_size_per_layer_input:
            raise ValueError("Expected the Gemma 4 Unified 48-layer dense, independent-KV decoder.")
        # Retain every stock parameter, module hook and buffer produced by the native constructor.
        # Change the dispatch only on this model's text decoder and its 24 core blocks.
        text.__class__ = LoopedGemmaTextModel
        variant = getattr(config, "loop_variant", "inkling")
        if variant not in ("inkling", "dory"):
            raise ValueError(f"Unknown loop_variant: {variant!r}")
        legacy = hasattr(config, "loop_base_revision")
        boundary = getattr(config, "loop_boundary", "anchor_scale_v1" if legacy else "l2")
        if variant == "dory" and boundary not in ("l2", "anchor_scale_v1"):
            raise ValueError(f"Unknown Dory loop boundary: {boundary}")
        if variant == "dory":
            config.loop_boundary = boundary
        text.unit_boundary = variant == "dory" and boundary == "l2"
        config.loop_variant = text.loop_variant = variant
        if variant == "inkling":
            layout = getattr(config, "loop_reader_layout", "shared")
            if layout not in ("shared", "split_qkv"):
                raise ValueError(f"Unknown loop_reader_layout: {layout}")
            reader_args = {"rank": config.loop_gate_rank, "eps": text.config.rms_norm_eps}
            for block in text.layers[12:36]:
                block.__class__ = LoopedGemmaDecoderLayer
                block.split_readers = layout == "split_qkv"
                if block.split_readers:
                    attention = block.self_attn
                    if attention.is_sliding != (attention.v_proj is not None):
                        raise ValueError("Split readers require separate sliding-window V and tied global K/V")
                    attention.__class__ = SplitInputAttention
                    streams = 3 if attention.is_sliding else 2
                    block.attention_readers = PackedMessageReaders(text.config.hidden_size, streams, **reader_args)
                else:
                    block.attention_reader = MessageReader(text.config.hidden_size, **reader_args)
                block.mlp_reader = MessageReader(text.config.hidden_size, **reader_args)
        self.set_loop_passes(config.loop_num_passes)
        self.set_loop_backprop_passes(getattr(config, "loop_backprop_passes", int(variant == "dory")))

    def set_loop_passes(self, passes):
        self.config.loop_num_passes = self.model.language_model.loop_num_passes = _validate_passes(passes)

    def set_loop_backprop_passes(self, passes):
        self.config.loop_backprop_passes = self.model.language_model.loop_backprop_passes = _validate_backprop(passes)

    def prepare_inputs_for_generation(
        self,
        input_ids,
        use_cache=True,
        is_first_iteration=False,
        loop_num_passes=None,
        loop_backprop_passes=None,
        **kwargs,
    ):
        inputs = super().prepare_inputs_for_generation(
            input_ids, use_cache=use_cache, is_first_iteration=is_first_iteration, **kwargs
        )
        if loop_num_passes is not None:
            inputs["loop_num_passes"] = loop_num_passes
        if loop_backprop_passes is not None:
            inputs["loop_backprop_passes"] = loop_backprop_passes
        return inputs
