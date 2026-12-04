"""A shared 24-layer recurrent core in the 48-layer Gemma 4 Unified decoder."""

from copy import deepcopy

import torch
from transformers.cache_utils import DynamicCache, KVSharingDict
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.gemma4_unified.modeling_gemma4_unified import (
    Gemma4UnifiedForConditionalGeneration,
    Gemma4UnifiedTextDecoderLayer,
    Gemma4UnifiedTextModel,
    Gemma4UnifiedTextModelOutputWithPast,
)
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from .loop_readers import MessageReader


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


class LoopedGemmaDecoderLayer(Gemma4UnifiedTextDecoderLayer):
    def forward(self, hidden_states, message_b=None, message_c=None, *, collect_delta=False, **kwargs):
        attn_input = hidden_states
        if message_b is not None:
            attn_input = self.attention_reader(hidden_states, (message_b, message_c))
        attention, _ = self.self_attn(hidden_states=self.input_layernorm(attn_input), **kwargs)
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
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds.")
        h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        passes = self.loop_num_passes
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
        message_b = message_c = None
        for p in range(passes):
            h = anchor
            previous = (message_b, message_c)
            message_b = message_c = None
            pass_cache = _CoreCacheView(cache, p) if p and cache is not None else cache
            collect = p + 1 < passes
            for i in range(12, 36):
                h, delta = self.layers[i](
                    h, *previous, collect_delta=collect, cache=pass_cache, **layer_args[self.config.layer_types[i]]
                )
                if collect:
                    if i < 24:
                        message_b = delta if message_b is None else message_b + delta
                    else:
                        message_c = delta if message_c is None else message_c + delta
        for i in range(36, 48):
            h = self.layers[i](h, cache=cache, **layer_args[self.config.layer_types[i]])
        return Gemma4UnifiedTextModelOutputWithPast(
            last_hidden_state=self.norm(h),
            cache=cache,
            shared_kv_states=shared if kwargs.get("return_shared_kv_states", False) else None,
        )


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
        for block in text.layers[12:36]:
            block.__class__ = LoopedGemmaDecoderLayer
            for name in ("attention_reader", "mlp_reader"):
                setattr(
                    block,
                    name,
                    MessageReader(text.config.hidden_size, config.loop_gate_rank, text.config.rms_norm_eps),
                )
        self.set_loop_passes(config.loop_num_passes)

    def set_loop_passes(self, passes):
        if type(passes) is not int or passes not in (1, 2, 3):
            raise ValueError("loop_num_passes must be 1, 2 or 3.")
        self.config.loop_num_passes = passes
        self.model.language_model.loop_num_passes = passes
