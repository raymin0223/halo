"""Shared-core variants of Gemma 4 E4B with a native shared-KV suffix."""

from contextlib import nullcontext
from copy import deepcopy

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.cache_utils import DynamicCache, KVSharingDict
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4ForConditionalGeneration,
    Gemma4Model,
    Gemma4TextAttention,
    Gemma4TextDecoderLayer,
    Gemma4TextModel,
    Gemma4TextModelOutputWithPast,
    Gemma4TextScaledWordEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from .inkling_layout import (
    ATTENTION_NORMS,
    ATTENTION_PROJECTIONS,
    BLOCK_NORMS,
    E4B_CORE_END,
    PLE_LAYER_MODULES,
    configure_differential_attention,
    e4b_loop_layout,
)
from .loop_readers import (
    MessageReader,
    PackedMessageReaders,
    differential_output,
    dory_gated_input,
    interleave_queries,
)

READER_CHECKPOINT_TOKENS = 49_152


def _depth(value, max_passes):
    if type(value) is not int or not 1 <= value <= max_passes:
        raise ValueError(f"loop_num_passes must be between 1 and {max_passes}.")
    return value


def _backprop_depth(value, layout):
    if type(value) is not int or value < 0:
        raise ValueError("loop_backprop_passes must be 0 (full BPTT) or a positive integer.")
    if layout.differential_attention and value != 0:
        raise ValueError("Inkling v6.0 requires loop_backprop_passes=0 for the full message graph")
    return value


class _EarlierPassCache:
    """The final pass writes native slots. Earlier passes own extra slots after layer 42."""

    def __init__(self, cache, visit, layout):
        self.cache = cache
        self.offset = 42 - layout.core_start + layout.core_layers * visit

    def update(self, key, value, layer_idx, **kwargs):
        return self.cache.update(key, value, layer_idx + self.offset, **kwargs)


def _prepare_cache(cache, config, passes, layout):
    required = 42 + layout.core_layers * (passes - 1)
    if not cache.layers:
        cache.layers.extend(DynamicCache(config=config).layers)
    if len(cache.layers) == 42 and required > 42 and cache.get_seq_length() == 0:
        for _ in range(passes - 1):
            cache.layers.extend(deepcopy(cache.layers[layout.core_start : E4B_CORE_END]))
    if len(cache.layers) != required:
        raise ValueError(
            f"A {passes}-pass forward needs {required} cache slots. Start a fresh cache when changing depth."
        )


class E4BSplitAttention(Gemma4TextAttention):
    def install_differential_attention(self):
        # SDPA decode and eager use the module's GQA ratio. Keep pass one at its native ratio.
        bank = self.second_pass_projections
        bank.num_key_value_groups = 2 * self.num_key_value_groups
        bank.is_causal = self.is_causal
        bank.layer_idx = self.layer_idx
        bank.config = self.config
        bank.head_dim = self.head_dim
        bank.lambda_proj = torch.nn.Linear(self.config.hidden_size, self.config.num_attention_heads, bias=False)
        torch.nn.init.zeros_(bank.lambda_proj.weight)

    def forward(self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=None, **kwargs):
        if not isinstance(hidden_states, tuple):
            return super().forward(
                hidden_states, position_embeddings, attention_mask, shared_kv_states, cache, **kwargs
            )
        # Only visits after the first receive the separate reader streams.
        projections = getattr(self, "second_pass_projections", self)
        norms = projections if hasattr(projections, "q_norm") else self
        q_input, k_input, v_input = hidden_states[:3]
        batch, length = q_input.shape[:2]
        shape = (batch, length, -1, self.head_dim)
        cos, sin = position_embeddings
        q = norms.q_norm(projections.q_proj(q_input).view(shape))
        backend_module = self
        lambda_logits = None
        if hasattr(projections, "lambda_proj"):
            reference_input, gate_input = hidden_states[3:]
            reference = self.q_norm(self.q_proj(reference_input).view(shape))
            lambda_logits = projections.lambda_proj(gate_input)
            # Flash SDPA selects a different split-KV reduction when Q heads double.
            # At equal queries and lambda=1/4 the exact local Jacobian is (4/3, -1/3).
            # Preserve it while evaluating the common value with the native head count.
            if (
                q.is_cuda
                and self.config._attn_implementation == "sdpa"
                and self.is_sliding
                and length > 1
                and attention_mask is None
                and not torch.compiler.is_compiling()
                and torch.equal(q, reference)
                and not torch.count_nonzero(lambda_logits)
            ):
                q = q + (q - reference) / 3.0
            else:
                q = interleave_queries(q, reference)
                backend_module = projections
        q = apply_rotary_pos_emb(q, cos, sin, unsqueeze_dim=2)
        k = apply_rotary_pos_emb(norms.k_norm(projections.k_proj(k_input).view(shape)), cos, sin, unsqueeze_dim=2)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        v = self.v_norm(projections.v_proj(v_input).view(shape)).transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx, kwargs=kwargs)
        if self.store_full_length_kv:
            shared_kv_states[self.layer_type] = k, v
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = attention(
            backend_module,
            q,
            k,
            v,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        if lambda_logits is not None:
            context = differential_output(context, lambda_logits, paired=backend_module is projections)
        return projections.o_proj(context.reshape(batch, length, -1).contiguous()), weights


class LoopedE4BDecoderLayer(Gemma4TextDecoderLayer):
    def _read_attention(self, state, messages, input_norm):
        streams = self.attention_readers(state, messages)
        # Keep the native RMSNorm batch shape. Combining streams changes the CUDA
        # reduction order for short inputs, even when all three readers are identities.
        inputs = tuple(input_norm(stream) for stream in streams.unbind())
        if self.differential_attention:
            # Both paths start at this visit's pre-reader residual, with distinct RMSNorm scales.
            return (*inputs, self.input_layernorm(state), input_norm(state))
        return inputs

    def forward(
        self, state, per_layer_input, message_b, message_c, *, collect_delta=False, use_second_pass_ple=False, **kwargs
    ):
        # A long layer recompute can otherwise hold the readers' wide FP32 intermediates
        # until attention and the feed-forward block have also been recomputed.
        checkpoint_readers = (
            message_b is not None
            and self.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
            and state.shape[-2] > READER_CHECKPOINT_TOKENS
        )
        messages = (message_b, message_c)
        norms = getattr(self, "second_pass_norms", self) if message_b is not None else self
        if message_b is None:
            attn_input = norms.input_layernorm(state)
        elif checkpoint_readers:
            attn_input = checkpoint(
                self._read_attention, state, messages, norms.input_layernorm, use_reentrant=False, preserve_rng_state=False
            )
        else:
            attn_input = self._read_attention(state, messages, norms.input_layernorm)
        attn, _ = self.self_attn(hidden_states=attn_input, **kwargs)
        attn = norms.post_attention_layernorm(attn)
        state = state + attn
        if checkpoint_readers:
            mlp_input = checkpoint(self.mlp_reader, state, messages, use_reentrant=False, preserve_rng_state=False)
        else:
            mlp_input = state if message_b is None else self.mlp_reader(state, messages)
        ffn = norms.post_feedforward_layernorm(self.mlp(norms.pre_feedforward_layernorm(mlp_input)))
        state = state + ffn

        ple = self.second_pass_ple if use_second_pass_ple else self
        gated = self.act_fn(ple.per_layer_input_gate(state)) * per_layer_input
        state = state + ple.post_per_layer_input_norm(ple.per_layer_projection(gated))
        delta = attn.float() + ffn.float() if collect_delta else None
        return state * self.layer_scalar, delta


class LoopedE4BTextModel(Gemma4TextModel):
    def get_second_pass_per_layer_inputs(self, input_ids, inputs_embeds):
        """Return the token-identity contribution for the second visit to the core."""
        if input_ids is None:
            with torch.no_grad():
                embeddings = self.embed_tokens.weight * self.embed_tokens.embed_scale.to(self.embed_tokens.weight.dtype)
                matches = (inputs_embeds[..., None, :] == embeddings).all(dim=-1)
                if not torch.all(matches.sum(dim=-1) == 1):
                    raise ValueError("Provide second_pass_per_layer_inputs for inputs_embeds without an exact token lookup")
                input_ids = matches.nonzero()[:, -1].reshape(inputs_embeds.shape[:-1])
        return self.second_pass_embed_tokens_per_layer(input_ids).unflatten(-1, (self.loop_layout.core_layers, -1))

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
        second_pass_per_layer_inputs=None,
        **kwargs,
    ):
        layout = self.loop_layout
        passes = self.loop_num_passes if loop_num_passes is None else _depth(loop_num_passes, layout.max_passes)
        backprop = self.loop_backprop_passes
        if loop_backprop_passes is not None:
            backprop = _backprop_depth(loop_backprop_passes, layout)
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds.")
        if input_ids is not None:
            if per_layer_inputs is not None:
                raise ValueError("Pass precomputed per_layer_inputs with inputs_embeds.")
            inputs_embeds = self.embed_tokens(input_ids)
        if per_layer_inputs is None:
            per_layer_inputs = self.get_per_layer_inputs(input_ids, inputs_embeds)
        ple = self.project_per_layer_inputs(inputs_embeds, per_layer_inputs)
        second_pass_ple = None
        if layout.pass_specific_ple and passes == 2:
            if second_pass_per_layer_inputs is None:
                second_pass_per_layer_inputs = self.get_second_pass_per_layer_inputs(input_ids, inputs_embeds)
            core_shape = (*inputs_embeds.shape[:-1], layout.core_layers, self.hidden_size_per_layer_input)
            if second_pass_per_layer_inputs.shape != core_shape:
                raise ValueError(f"Expected second-pass per-layer inputs of shape {core_shape}")
            second_pass_ple = self.second_pass_per_layer_model_projection(inputs_embeds)
            second_pass_ple = second_pass_ple.reshape(core_shape) * self.per_layer_model_projection_scale
            second_pass_ple = self.second_pass_per_layer_projection_norm(second_pass_ple)
            second_pass_ple = (second_pass_ple + second_pass_per_layer_inputs) * self.per_layer_input_scale
        state = inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if cache is not None:
            _prepare_cache(cache, self.config, passes, layout)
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

        for i in range(layout.core_start):
            state = self.layers[i](state, ple[:, :, i], **layer_args(i, cache, shared))
        anchor = state
        previous = (None, None)
        for visit in range(passes):
            final = visit == passes - 1
            visit_cache = cache if final or cache is None else _EarlierPassCache(cache, visit, layout)
            visit_shared = shared if final else KVSharingDict()
            # Keep the live anchor and PLE graph for the tracked visits. Earlier
            # Dory states and Inkling messages cross the boundary as values.
            grad_context = torch.no_grad() if backprop and visit < passes - backprop else nullcontext()
            with grad_context:
                if self.loop_variant == "dory":
                    state = dory_gated_input(anchor, state, self.loop_gate) if visit else anchor
                    for i in range(layout.core_start, E4B_CORE_END):
                        state = self.layers[i](state, ple[:, :, i], **layer_args(i, visit_cache, visit_shared))
                    continue

                state = anchor
                messages = [None, None]
                use_second_pass_ple = visit == 1 and second_pass_ple is not None
                for i in range(layout.core_start, E4B_CORE_END):
                    layer_ple = second_pass_ple[:, :, i - layout.core_start] if use_second_pass_ple else ple[:, :, i]
                    state, delta = self.layers[i](
                        state,
                        layer_ple,
                        *previous,
                        collect_delta=not final,
                        use_second_pass_ple=use_second_pass_ple,
                        **layer_args(i, visit_cache, visit_shared),
                    )
                    if not final:
                        group = (i - layout.core_start) // layout.message_block_size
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
        for i in range(E4B_CORE_END, 42):
            state = self.layers[i](state, ple[:, :, i], **layer_args(i, cache, shared))
        return Gemma4TextModelOutputWithPast(
            last_hidden_state=self.norm(state),
            cache=cache,
            shared_kv_states=shared if kwargs.get("return_shared_kv_states", False) else None,
        )


class LoopedE4BModel(Gemma4Model):
    def forward(self, input_ids=None, *args, loop_num_passes=None, second_pass_per_layer_inputs=None, **kwargs):
        text = self.language_model
        passes = text.loop_num_passes if loop_num_passes is None else loop_num_passes
        if passes == 2 and second_pass_per_layer_inputs is None:
            inputs_embeds = kwargs.get("inputs_embeds")
            if input_ids is not None or inputs_embeds is not None:
                image, video, audio = self.get_placeholder_mask(input_ids, inputs_embeds)
                multimodal = image | video | audio
                pad_id = text.config.pad_token_id
                if input_ids is not None:
                    input_ids_for_ple = input_ids.masked_fill(multimodal, pad_id)
                else:
                    pad_embedding = text.embed_tokens(torch.full((), pad_id, device=inputs_embeds.device))
                    inputs_embeds = torch.where(multimodal[..., None], pad_embedding, inputs_embeds)
                    input_ids_for_ple = None
                second_pass_per_layer_inputs = text.get_second_pass_per_layer_inputs(input_ids_for_ple, inputs_embeds)
        return super().forward(
            input_ids,
            *args,
            loop_num_passes=loop_num_passes,
            second_pass_per_layer_inputs=second_pass_per_layer_inputs,
            **kwargs,
        )


class _CorePLEProjection(torch.nn.Linear):
    def __init__(self, hidden_size, full_width, core):
        super().__init__(hidden_size, core.stop - core.start, bias=False)
        self.core = core
        self.padding = (0, 0, core.start, full_width - core.stop)

    def forward(self, inputs):
        # Keep the stock GEMM width for identical BF16 rounding on short decodes.
        return F.linear(inputs, F.pad(self.weight, self.padding))[..., self.core]


@torch.no_grad()
def _install_second_pass_ple(text):
    layout = text.loop_layout
    table = text.embed_tokens_per_layer
    projection = text.per_layer_model_projection
    width = text.hidden_size_per_layer_input
    core = slice(layout.core_start * width, E4B_CORE_END * width)
    output_width = layout.core_layers * width
    text.second_pass_embed_tokens_per_layer = Gemma4TextScaledWordEmbedding(
        table.num_embeddings, output_width, table.padding_idx, table.scalar_embed_scale
    )
    text.second_pass_embed_tokens_per_layer.weight.copy_(table.weight[:, core])
    text.second_pass_per_layer_model_projection = _CorePLEProjection(projection.in_features, projection.out_features, core)
    text.second_pass_per_layer_model_projection.weight.copy_(projection.weight[core])
    text.second_pass_per_layer_projection_norm = deepcopy(text.per_layer_projection_norm)


class LoopedGemma4E4BForConditionalGeneration(Gemma4ForConditionalGeneration):
    _no_split_modules = [*Gemma4ForConditionalGeneration._no_split_modules, "LoopedE4BDecoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        text = self.model.language_model
        if (
            len(text.layers) != 42
            or text.first_kv_shared_layer_idx != E4B_CORE_END
            or text.config.layer_types != (["sliding_attention"] * 5 + ["full_attention"]) * 7
            or not text.hidden_size_per_layer_input
            or text.config.enable_moe_block
            or text.config.attention_k_eq_v
        ):
            raise ValueError("Expected the 42-layer E4B dense decoder with PLE and 18 shared-KV suffix layers.")
        text.__class__ = LoopedE4BTextModel
        variant = getattr(config, "loop_variant", "inkling")
        config.loop_variant = text.loop_variant = variant
        arch_version = getattr(config, "inkling_arch_version", "1.0")
        text.loop_layout = e4b_loop_layout(
            arch_version, variant, pass_specific_ple=getattr(config, "inkling_pass_specific_ple", False)
        )
        if text.loop_layout.pass_specific_ple:
            config.inkling_pass_specific_ple = True
            self.model.__class__ = LoopedE4BModel
            _install_second_pass_ple(text)
        if variant == "dory":
            boundary = getattr(config, "loop_boundary", "anchor_gated")
            if boundary != "anchor_gated":
                raise ValueError(f"E4B Dory requires the anchor_gated loop boundary, got {boundary!r}.")
            config.loop_boundary = "anchor_gated"
            text.loop_gate = torch.nn.Parameter(torch.zeros(()))
        elif variant == "inkling":
            config.inkling_arch_version = arch_version
            args = {"rank": config.loop_gate_rank, "eps": text.config.rms_norm_eps}
            for layer in text.layers[text.loop_layout.core_start : E4B_CORE_END]:
                layer.__class__ = LoopedE4BDecoderLayer
                layer.differential_attention = text.loop_layout.differential_attention
                layer.self_attn.__class__ = E4BSplitAttention
                if text.loop_layout.separate_second_pass_attention:
                    names = ATTENTION_PROJECTIONS + (ATTENTION_NORMS if text.loop_layout.separate_second_pass_norms else ())
                    layer.self_attn.second_pass_projections = torch.nn.ModuleDict(
                        {name: deepcopy(getattr(layer.self_attn, name)) for name in names}
                    )
                if text.loop_layout.separate_second_pass_norms:
                    layer.second_pass_norms = torch.nn.ModuleDict({name: deepcopy(getattr(layer, name)) for name in BLOCK_NORMS})
                if text.loop_layout.pass_specific_ple:
                    layer.second_pass_ple = torch.nn.ModuleDict(
                        {name: deepcopy(getattr(layer, name)) for name in PLE_LAYER_MODULES}
                    )
                layer.attention_readers = PackedMessageReaders(text.config.hidden_size, 3, **args)
                layer.mlp_reader = MessageReader(text.config.hidden_size, **args)
            if text.loop_layout.differential_attention:
                configure_differential_attention(config)
                # Finish every v5 reader initialization before consuming RNG for new modules.
                for layer in text.layers[text.loop_layout.core_start : E4B_CORE_END]:
                    layer.self_attn.install_differential_attention()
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
        text = self.model.language_model
        self.config.loop_num_passes = text.loop_num_passes = _depth(passes, text.loop_layout.max_passes)

    def set_loop_backprop_passes(self, passes):
        text = self.model.language_model
        self.config.loop_backprop_passes = text.loop_backprop_passes = _backprop_depth(passes, text.loop_layout)

    def prepare_inputs_for_generation(
        self, input_ids, use_cache=True, is_first_iteration=False, loop_num_passes=None, second_pass_per_layer_inputs=None, **kwargs
    ):
        inputs = super().prepare_inputs_for_generation(
            input_ids, use_cache=use_cache, is_first_iteration=is_first_iteration, **kwargs
        )
        if loop_num_passes is not None:
            inputs["loop_num_passes"] = loop_num_passes
        if is_first_iteration and second_pass_per_layer_inputs is not None:
            inputs["second_pass_per_layer_inputs"] = second_pass_per_layer_inputs
        return inputs
