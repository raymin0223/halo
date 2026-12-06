"""Shared-core variants over layers 13–24 of Gemma 4 E4B."""

from contextlib import nullcontext
from copy import deepcopy

import torch
from transformers.cache_utils import DynamicCache, KVSharingDict
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4ForConditionalGeneration,
    Gemma4TextAttention,
    Gemma4TextDecoderLayer,
    Gemma4TextModel,
    Gemma4TextModelOutputWithPast,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from .loop_readers import MessageReader, PackedMessageReaders, dory_gated_input


def _depth(value):
    if type(value) is not int or value not in (1, 2, 3):
        raise ValueError("loop_num_passes must be 1, 2 or 3.")
    return value


def _backprop_depth(value):
    if type(value) is not int or value < 0:
        raise ValueError("loop_backprop_passes must be 0 (full BPTT) or a positive integer.")
    return value


class _EarlierPassCache:
    """The final pass writes native slots. Earlier passes own extra slots after layer 42."""

    def __init__(self, cache, visit):
        self.cache = cache
        self.offset = 42 - 12 + 12 * visit

    def update(self, key, value, layer_idx, **kwargs):
        return self.cache.update(key, value, layer_idx + self.offset, **kwargs)


def _prepare_cache(cache, config, passes):
    required = 42 + 12 * (passes - 1)
    if not cache.layers:
        cache.layers.extend(DynamicCache(config=config).layers)
    if len(cache.layers) == 42 and required > 42 and cache.get_seq_length() == 0:
        for _ in range(passes - 1):
            cache.layers.extend(deepcopy(cache.layers[12:24]))
    if len(cache.layers) != required:
        raise ValueError(
            f"A {passes}-pass forward needs {required} cache slots. Start a fresh cache when changing depth."
        )


class E4BSplitAttention(Gemma4TextAttention):
    def forward(self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=None, **kwargs):
        if not isinstance(hidden_states, tuple):
            return super().forward(
                hidden_states, position_embeddings, attention_mask, shared_kv_states, cache, **kwargs
            )
        q_input, k_input, v_input = hidden_states
        batch, length = q_input.shape[:2]
        shape = (batch, length, -1, self.head_dim)
        cos, sin = position_embeddings
        q = apply_rotary_pos_emb(self.q_norm(self.q_proj(q_input).view(shape)), cos, sin, unsqueeze_dim=2)
        k = apply_rotary_pos_emb(self.k_norm(self.k_proj(k_input).view(shape)), cos, sin, unsqueeze_dim=2)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        v = self.v_norm(self.v_proj(v_input).view(shape)).transpose(1, 2)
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


class LoopedE4BDecoderLayer(Gemma4TextDecoderLayer):
    def forward(self, state, per_layer_input, message_b, message_c, *, collect_delta=False, **kwargs):
        if message_b is None:
            attn_input = self.input_layernorm(state)
        else:
            streams = self.attention_readers(state, (message_b, message_c))
            attn_input = tuple(self.input_layernorm(stream) for stream in streams.unbind())
        attn, _ = self.self_attn(hidden_states=attn_input, **kwargs)
        attn = self.post_attention_layernorm(attn)
        state = state + attn
        mlp_input = state if message_b is None else self.mlp_reader(state, (message_b, message_c))
        ffn = self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(mlp_input)))
        state = state + ffn

        # The physical layer's PLE vector stays fixed across visits. Its gate sees the current visit's state.
        gated = self.act_fn(self.per_layer_input_gate(state)) * per_layer_input
        state = state + self.post_per_layer_input_norm(self.per_layer_projection(gated))
        delta = attn.float() + ffn.float() if collect_delta else None
        return state * self.layer_scalar, delta


class LoopedE4BTextModel(Gemma4TextModel):
    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        per_layer_inputs=None,
        use_cache=None,
        logits_to_keep=0,
        loop_num_passes=None,
        loop_backprop_passes=None,
        **kwargs,
    ):
        passes = self.loop_num_passes if loop_num_passes is None else _depth(loop_num_passes)
        backprop = self.loop_backprop_passes if loop_backprop_passes is None else _backprop_depth(loop_backprop_passes)
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds.")
        if input_ids is not None:
            if per_layer_inputs is not None:
                raise ValueError("Pass precomputed per_layer_inputs with inputs_embeds.")
            inputs_embeds = self.embed_tokens(input_ids)
        if per_layer_inputs is None:
            per_layer_inputs = self.get_per_layer_inputs(input_ids, inputs_embeds)
        ple = self.project_per_layer_inputs(inputs_embeds, per_layer_inputs)
        state = inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if cache is not None:
            _prepare_cache(cache, self.config, passes)
        if position_ids is None:
            start = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(state.shape[1], device=state.device) + start).unsqueeze(0)
        if not isinstance(attention_mask, dict):
            args = {
                "config": self.config,
                "inputs_embeds": state,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": position_ids,
            }
            attention_mask = {
                "full_attention": create_causal_mask(**args),
                "sliding_attention": create_sliding_window_causal_mask(**args),
            }
        rope = {kind: self.rotary_emb(state, position_ids, kind) for kind in self.unique_layer_types}
        shared = kwargs.pop("shared_kv_states", None)
        if not isinstance(shared, KVSharingDict):
            shared = KVSharingDict(shared)

        def layer_args(i, visit_cache, shared_kv):
            kind = self.config.layer_types[i]
            return dict(
                kwargs,
                position_embeddings=rope[kind],
                attention_mask=attention_mask[kind],
                position_ids=position_ids,
                shared_kv_states=shared_kv,
                cache=visit_cache,
            )

        for i in range(12):
            state = self.layers[i](state, ple[:, :, i], **layer_args(i, cache, shared))
        anchor = state
        previous = (None, None)
        for visit in range(passes):
            final = visit == passes - 1
            visit_cache = cache if final or cache is None else _EarlierPassCache(cache, visit)
            visit_shared = shared if final else KVSharingDict()
            # Keep the live anchor and PLE graph for the tracked visits. Earlier
            # Dory states and Inkling messages cross the boundary as values.
            grad_context = torch.no_grad() if backprop and visit < passes - backprop else nullcontext()
            with grad_context:
                if self.loop_variant == "dory":
                    state = dory_gated_input(anchor, state, self.loop_gate) if visit else anchor
                    for i in range(12, 24):
                        state = self.layers[i](state, ple[:, :, i], **layer_args(i, visit_cache, visit_shared))
                    continue

                state = anchor
                messages = [None, None]
                for i in range(12, 24):
                    state, delta = self.layers[i](
                        state,
                        ple[:, :, i],
                        *previous,
                        collect_delta=not final,
                        **layer_args(i, visit_cache, visit_shared),
                    )
                    if not final:
                        group = (i - 12) // 6
                        messages[group] = delta if messages[group] is None else messages[group] + delta
                previous = messages

        # Keep the full sequence for replay. Packed offsets are one-dimensional
        # and cannot be sliced like the dense masks used by the generation path.
        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            if any(mask is not None and mask.ndim < 4 for mask in attention_mask.values()):
                raise ValueError("Shared-KV logit slicing requires dense attention masks.")
            state, ple, rope, attention_mask = self._maybe_slice_kv_shared_inputs(
                state, ple, rope, attention_mask, logits_to_keep, cache=cache, **kwargs
            )
        for i in range(24, 42):
            state = self.layers[i](state, ple[:, :, i], **layer_args(i, cache, shared))
        return Gemma4TextModelOutputWithPast(
            last_hidden_state=self.norm(state),
            cache=cache,
            shared_kv_states=shared if kwargs.get("return_shared_kv_states", False) else None,
        )


class LoopedGemma4E4BForConditionalGeneration(Gemma4ForConditionalGeneration):
    _no_split_modules = [*Gemma4ForConditionalGeneration._no_split_modules, "LoopedE4BDecoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        text = self.model.language_model
        if (
            len(text.layers) != 42
            or text.first_kv_shared_layer_idx != 24
            or text.config.layer_types != (["sliding_attention"] * 5 + ["full_attention"]) * 7
            or not text.hidden_size_per_layer_input
            or text.config.enable_moe_block
            or text.config.attention_k_eq_v
        ):
            raise ValueError("Expected the 42-layer E4B dense decoder with PLE and 18 shared-KV suffix layers.")
        text.__class__ = LoopedE4BTextModel
        variant = getattr(config, "loop_variant", "inkling")
        config.loop_variant = text.loop_variant = variant
        if variant == "dory":
            if getattr(config, "loop_boundary", "anchor_gated") != "anchor_gated":
                raise ValueError("E4B Dory requires the anchor_gated loop boundary.")
            config.loop_boundary = "anchor_gated"
            text.loop_gate = torch.nn.Parameter(torch.zeros(()))
        elif variant == "inkling":
            args = {"rank": config.loop_gate_rank, "eps": text.config.rms_norm_eps}
            for layer in text.layers[12:24]:
                layer.__class__ = LoopedE4BDecoderLayer
                layer.self_attn.__class__ = E4BSplitAttention
                layer.attention_readers = PackedMessageReaders(text.config.hidden_size, 3, **args)
                layer.mlp_reader = MessageReader(text.config.hidden_size, **args)
        else:
            raise ValueError(f"Unknown E4B loop variant: {variant!r}")
        self.set_loop_passes(config.loop_num_passes)
        self.set_loop_backprop_passes(getattr(config, "loop_backprop_passes", 0))

    def activation_checkpointing_enable(self, activation_checkpointing_kwargs=None, every_n_layers=1, offload=False):
        # Reentrant checkpointing detaches the shared K/V passed from the core to the suffix in a dict.
        options = {"use_reentrant": False, **(activation_checkpointing_kwargs or {})}
        if options["use_reentrant"]:
            raise ValueError("Use non-reentrant checkpointing to retain gradients through E4B shared K/V.")
        return super().activation_checkpointing_enable(options, every_n_layers=every_n_layers, offload=offload)

    def set_loop_passes(self, passes):
        self.config.loop_num_passes = self.model.language_model.loop_num_passes = _depth(passes)

    def set_loop_backprop_passes(self, passes):
        text = self.model.language_model
        self.config.loop_backprop_passes = text.loop_backprop_passes = _backprop_depth(passes)

    def prepare_inputs_for_generation(
        self, input_ids, use_cache=True, is_first_iteration=False, loop_num_passes=None, **kwargs
    ):
        inputs = super().prepare_inputs_for_generation(
            input_ids, use_cache=use_cache, is_first_iteration=is_first_iteration, **kwargs
        )
        if loop_num_passes is not None:
            inputs["loop_num_passes"] = loop_num_passes
        return inputs
