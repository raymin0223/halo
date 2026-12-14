"""Shared-weight looped Gemma 4 inference with paged KV slots for each core visit."""

from copy import copy

import torch
from inkling_layout import (
    ATTENTION_NORMS,
    ATTENTION_PROJECTIONS,
    BLOCK_NORMS,
    E4B_CORE_END,
    INKLING_V1_CORE_START,
    PLE_INPUT_MODULES,
    PLE_LAYER_MODULES,
    configure_differential_attention,
    e4b_loop_layout,
)
from loop_readers import MessageReader, PackedMessageReaders, dory_gated_input, interleave_queries
from split_reader_kernels import serve_differential_output, serve_reader_inputs
from torch import nn
from torch.nn import functional as F
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.gemma4 import _run_decoder_layers
from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration
from vllm.model_executor.models.gemma4_unified import Gemma4UnifiedForConditionalGeneration

logger = init_logger("vllm.halo_looped_gemma")


def _paged_attention(physical, cache_config, prefix, num_heads):
    return Attention(
        num_heads,
        physical.head_dim,
        physical.scaling,
        num_kv_heads=physical.num_kv_heads,
        cache_config=cache_config,
        logits_soft_cap=getattr(physical.config, "attn_logit_softcapping", None),
        per_layer_sliding_window=physical.config.sliding_window if physical.is_sliding else None,
        mm_prefix_clamp_sliding_window=physical.is_sliding,
        prefix=prefix,
    )


def _attention_for_pass(physical, cache_config, prefix):
    # Share every projection and norm. Only the paged attention operator owns per-visit state.
    result = copy(physical)
    result._modules = physical._modules.copy()
    result.attn = _paged_attention(physical, cache_config, prefix, physical.num_heads)
    return result


def _install_paired_attention(physical, vllm_config):
    # Rebuild the native slot before the engine plans attention groups. The suffix
    # still targets this exact name, and the earlier visit already has its own slot.
    name = physical.attn.layer_name
    registry = vllm_config.compilation_config.static_forward_context
    if registry[name] is not physical.attn:
        raise ValueError(f"Unexpected attention registration for {name}")
    del registry[name]
    physical.attn = _paged_attention(physical, vllm_config.cache_config, name, 2 * physical.num_heads)
    physical.second_pass_projections.lambda_proj = nn.Linear(physical.hidden_size, physical.num_heads, bias=False)


class _SecondPassProjections(nn.Module):
    """Register the second visit's packed QKV, output projection, and optional norms."""

    def __init__(self, attention, *, norm_eps=None):
        super().__init__()
        prefix = attention.attn.layer_name.removesuffix(".attn") + ".second_pass_projections"
        self.qkv_proj = QKVParallelLinear(
            attention.hidden_size,
            attention.head_dim,
            attention.num_heads,
            attention.num_kv_heads,
            bias=False,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(attention.q_size, attention.hidden_size, bias=False, prefix=f"{prefix}.o_proj")
        if norm_eps is not None:
            self.q_norm = RMSNorm(attention.head_dim, eps=norm_eps)
            self.k_norm = RMSNorm(attention.head_dim, eps=norm_eps)


class _SecondPassPLE(nn.Module):
    """Own the second visit's injection weights for one core layer."""

    def __init__(self, config, prefix):
        super().__init__()
        self.per_layer_input_gate = ReplicatedLinear(
            config.hidden_size,
            config.hidden_size_per_layer_input,
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.per_layer_input_gate",
        )
        self.per_layer_projection = ReplicatedLinear(
            config.hidden_size_per_layer_input,
            config.hidden_size,
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.per_layer_projection",
        )
        self.post_per_layer_input_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


def _split_attention(attention, positions, inputs, *, projections=None, reference_input=None, gate_input=None):
    """Project distinct normalized streams using the selected BF16 weights."""
    q_size, kv_size = attention.q_size, attention.kv_size
    projections = attention if projections is None else projections
    weight = projections.qkv_proj.weight
    q = F.linear(inputs[0], weight[:q_size])
    if inputs.shape[0] == 3:
        # K and V have the same output width. One batched GEMM uses both slices in place.
        kv_weight = weight[q_size:].view(2, kv_size, weight.shape[-1])
        k, v = torch.bmm(inputs[1:], kv_weight.transpose(1, 2)).unbind()
    else:
        # Gemma has a single global KV projection; the packed serving tensor duplicates its rows.
        k = F.linear(inputs[1], weight[q_size : q_size + kv_size])
        v = k
    q_norm = getattr(projections, "q_norm", attention.q_norm)
    k_norm = getattr(projections, "k_norm", attention.k_norm)
    head_shape = (attention.num_heads, attention.head_dim)
    q = q_norm(q.unflatten(-1, head_shape))
    if reference_input is not None:
        reference = F.linear(reference_input, attention.qkv_proj.weight[:q_size])
        reference = attention.q_norm(reference.unflatten(-1, head_shape))
        q = interleave_queries(q, reference)
    q = q.flatten(-2)
    k = k_norm(k.unflatten(-1, (attention.num_kv_heads, attention.head_dim))).flatten(-2)
    q, k = attention.rotary_emb(positions, q, k)
    v = attention.v_norm(v.unflatten(-1, (attention.num_kv_heads, attention.head_dim))).flatten(-2)
    context = attention.attn(q, k, v)
    if reference_input is not None:
        logits = projections.lambda_proj(gate_input)
        context = serve_differential_output(context, logits, attention.head_dim)
    output, _ = projections.o_proj(context)
    return output


def _core_pass(
    layers,
    positions,
    anchor,
    previous,
    cache_visit,
    collect,
    kwargs,
    *,
    core_start=INKLING_V1_CORE_START,
    block_size=12,
    ple=None,
):
    state = anchor
    messages = [None, None]
    for i in range(core_start, core_start + 2 * block_size):
        layer = layers[i]
        attention = layer.self_attn if cache_visit == 0 else layer.repeat_attention[cache_visit - 1]
        norms = getattr(layer, "second_pass_norms", layer) if previous is not None else layer
        if previous is not None and hasattr(layer, "attention_readers"):
            inputs = serve_reader_inputs(layer.attention_readers, state, previous, norms.input_layernorm)
            projections = getattr(layer.self_attn, "second_pass_projections", None)
            if hasattr(projections, "lambda_proj"):
                projected = _split_attention(
                    attention,
                    positions,
                    inputs,
                    projections=projections,
                    reference_input=layer.input_layernorm(state),
                    gate_input=norms.input_layernorm(state),
                )
            else:
                projected = _split_attention(attention, positions, inputs, projections=projections)
        else:
            u = state if previous is None else layer.attention_reader(state, previous)
            projected = attention(positions, norms.input_layernorm(u), **kwargs)
        delta_a = norms.post_attention_layernorm(projected)
        after_attention = delta_a + state
        u = after_attention if previous is None else layer.mlp_reader(after_attention, previous)
        delta_m = norms.post_feedforward_layernorm(layer.mlp(norms.pre_feedforward_layernorm(u)))
        state = delta_m + after_attention
        if ple is not None:
            ple_layer = getattr(layer, "second_pass_ple", layer) if previous is not None else layer
            ple_index = i if ple_layer is layer else i - core_start
            gate = F.gelu(ple_layer.per_layer_input_gate(state), approximate="tanh")
            projected_ple = ple_layer.per_layer_projection(gate * ple[:, ple_index, :])
            state = state + ple_layer.post_per_layer_input_norm(projected_ple)
        state = state * layer.layer_scalar
        if collect:
            group = (i - core_start) // block_size
            update = delta_a.float() + delta_m.float()
            messages[group] = update if messages[group] is None else messages[group] + update
    return state, tuple(messages) if collect else None


def _install_core(
    model,
    vllm_config,
    layout,
    core_end,
    *,
    core_start=12,
    separate_second_pass_attention=False,
    separate_second_pass_norms=False,
):
    config = model.config.text_config
    full_attention = set(model._full_attn_layer_idxs)
    layers = model.language_model.model.layers
    for i in range(core_start, core_end):
        layer = layers[i]
        if model.variant == "inkling":
            rank = getattr(model.config, "loop_gate_rank", 64)
            if layout == "split_qkv":
                streams = 2 if layer.self_attn.use_k_eq_v else 3
                layer.attention_readers = PackedMessageReaders(
                    config.hidden_size, streams, rank=rank, eps=config.rms_norm_eps
                )
            else:
                layer.attention_reader = MessageReader(config.hidden_size, rank=rank, eps=config.rms_norm_eps)
            layer.mlp_reader = MessageReader(config.hidden_size, rank=rank, eps=config.rms_norm_eps)
        layer.repeat_attention = nn.ModuleList()
        for repeat in range(model.num_passes - 1):
            slot = len(layers) + repeat * (core_end - core_start) + i - core_start
            # Preserve the native cache slots and allocate extra slots beyond the physical layers.
            old = layer.self_attn.attn.layer_name
            name = old.replace(f".layers.{i}.", f".layers.{slot}.")
            if name == old:
                raise ValueError(f"Unrecognized native attention name {old!r}")
            layer.repeat_attention.append(_attention_for_pass(layer.self_attn, vllm_config.cache_config, name))
            if i in full_attention:
                full_attention.add(slot)
        if separate_second_pass_attention and model.num_passes == 2:
            eps = config.rms_norm_eps if separate_second_pass_norms else None
            layer.self_attn.second_pass_projections = _SecondPassProjections(layer.self_attn, norm_eps=eps)
        if separate_second_pass_norms and model.num_passes == 2:
            layer.second_pass_norms = nn.ModuleDict(
                {name: RMSNorm(config.hidden_size, eps=config.rms_norm_eps) for name in BLOCK_NORMS}
            )
    model._full_attn_layer_idxs = frozenset(full_attention)


class LoopedGemmaForConditionalGeneration(Gemma4UnifiedForConditionalGeneration):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # The native multimodal model reads suppress_tokens from the stock HF directory even
        # with generation_config="vllm". Honor the training launcher's explicit full vocabulary.
        if vllm_config.model_config.override_generation_config.get("suppress_tokens") == []:
            self._suppress_token_ids = []
        config = self.config.text_config
        self.num_passes = self.config.loop_num_passes
        self.variant = getattr(self.config, "loop_variant", "inkling")
        if self.variant != "inkling":
            raise ValueError(f"Unsupported Gemma 4 12B loop variant: {self.variant!r}")
        parallel = vllm_config.parallel_config
        if (
            self.num_passes not in (1, 2, 3)
            or config.num_hidden_layers != 48
            or config.num_kv_shared_layers
            or config.hidden_size_per_layer_input
            or config.enable_moe_block
            or parallel.pipeline_parallel_size != 1
            or parallel.tensor_parallel_size != 1
            or vllm_config.quant_config is not None
            or self.language_model.model.fast_prefill_enabled
        ):
            raise ValueError("Expected a dense 48-layer Gemma 4 Unified model, 1–3 passes, single-GPU BF16 replicas.")

        layout = getattr(self.config, "loop_reader_layout", "shared")
        if layout not in {"shared", "split_qkv"} or (
            layout == "split_qkv" and (config.attention_bias or not config.attention_k_eq_v)
        ):
            raise ValueError("Split readers require Inkling with bias-free Gemma QKV and tied global K/V")
        _install_core(self, vllm_config, layout, core_end=36)
        logger.info(
            "Looped Gemma: %d passes, 48 physical layers, %d independent KV slots. Variant: %s. Reader layout: %s.",
            self.num_passes,
            48 + 24 * (self.num_passes - 1),
            self.variant,
            layout,
        )

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        if intermediate_tensors is not None:
            raise ValueError("Looped Gemma expects one pipeline stage")
        self._clear_mm_prefix_for_full_attn_layers()
        model = self.language_model.model
        state = model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        for layer in model.layers[:12]:
            state, _ = layer(positions, state, None, **kwargs)
        anchor = state
        previous = None
        for pass_index in range(self.num_passes):
            collect = pass_index + 1 < self.num_passes
            state, previous = _core_pass(model.layers, positions, anchor, previous, pass_index, collect, kwargs)
        for layer in model.layers[36:]:
            state, _ = layer(positions, state, None, **kwargs)
        return model.norm(state)


class LoopedGemma4E4BForConditionalGeneration(Gemma4ForConditionalGeneration):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = self.config.text_config
        self.num_passes = self.config.loop_num_passes
        self.variant = self.config.loop_variant
        self.loop_layout = e4b_loop_layout(
            getattr(self.config, "inkling_arch_version", "1.0"),
            self.variant,
            pass_specific_ple=getattr(self.config, "inkling_pass_specific_ple", False),
        )
        layout = getattr(self.config, "loop_reader_layout", None) if self.variant == "inkling" else None
        if (
            type(self.num_passes) is not int
            or not 1 <= self.num_passes <= self.loop_layout.max_passes
            or self.variant not in {"inkling", "dory"}
            or (self.variant == "inkling" and layout != "split_qkv")
            or config.num_hidden_layers != 42
            or config.num_kv_shared_layers != 18
            or config.hidden_size_per_layer_input != 256
            or config.attention_bias
            or config.attention_k_eq_v
            or config.enable_moe_block
            or vllm_config.parallel_config.pipeline_parallel_size != 1
            or vllm_config.parallel_config.tensor_parallel_size != 1
            or vllm_config.quant_config is not None
            or self.language_model.model.fast_prefill_enabled
        ):
            raise ValueError(
                f"Expected a dense E4B looped model with 1–{self.loop_layout.max_passes} passes and single-GPU replicas."
            )
        if self.variant == "dory":
            boundary = getattr(self.config, "loop_boundary", "anchor_gated")
            if boundary != "anchor_gated":
                raise ValueError(f"Unsupported E4B Dory loop boundary: {boundary!r}")
            self.language_model.model.loop_gate = nn.Parameter(torch.zeros(()), requires_grad=False)
        if vllm_config.model_config.override_generation_config.get("suppress_tokens") == []:
            self._suppress_token_ids = []
        for layer in self.language_model.model.layers:
            if layer.self_attn.is_kv_shared_layer:
                # The suffix reuses the producer's normalized K. Native vLLM
                # still allocates this unused scale, while HF saves omit it.
                # Keep it loadable from original E4B artifacts as a buffer.
                norm = layer.self_attn.k_norm
                scale = norm.weight.detach()
                del norm.weight
                norm.register_buffer("weight", scale)
        _install_core(
            self,
            vllm_config,
            layout,
            E4B_CORE_END,
            core_start=self.loop_layout.core_start,
            separate_second_pass_attention=self.loop_layout.separate_second_pass_attention,
            separate_second_pass_norms=self.loop_layout.separate_second_pass_norms,
        )
        if self.loop_layout.pass_specific_ple and self.num_passes == 2:
            self._install_second_pass_ple()
        if self.loop_layout.differential_attention:
            configure_differential_attention(self.config)
            if self.num_passes == 2:
                for layer in self.language_model.model.layers[self.loop_layout.core_start : E4B_CORE_END]:
                    _install_paired_attention(layer.self_attn, vllm_config)
        logger.info(
            "Looped Gemma: %d passes, 42 physical layers, %d independent KV slots. Variant: %s. Reader layout: %s.",
            self.num_passes,
            E4B_CORE_END + self.loop_layout.core_layers * (self.num_passes - 1),
            self.variant,
            layout,
        )

    def _install_second_pass_ple(self):
        model = self.language_model.model
        config = self.config.text_config
        ple_size = config.hidden_size_per_layer_input
        width = self.loop_layout.core_layers * ple_size
        prefix = model.per_layer_model_projection.prefix.rsplit(".", 1)[0]
        model.second_pass_embed_tokens_per_layer = VocabParallelEmbedding(
            model.vocab_size_per_layer_input, width, prefix=f"{prefix}.second_pass_embed_tokens_per_layer"
        )
        model.second_pass_per_layer_model_projection = ColumnParallelLinear(
            config.hidden_size,
            config.num_hidden_layers * ple_size,
            bias=False,
            gather_output=True,
            return_bias=False,
            prefix=f"{prefix}.second_pass_per_layer_model_projection",
        )
        projection = model.second_pass_per_layer_model_projection.weight
        load_projection = projection.weight_loader
        before = self.loop_layout.core_start * ple_size
        after = (config.num_hidden_layers - E4B_CORE_END) * ple_size

        def load_padded_projection(param, loaded):
            if loaded.shape != (width, config.hidden_size):
                raise ValueError("Second-pass PLE checkpoint projection must contain only the core layer rows.")
            # Retain the native GEMM shape, including for decode batches with just one token.
            load_projection(param, F.pad(loaded, (0, 0, before, after)))

        projection.weight_loader = load_padded_projection
        model.second_pass_per_layer_projection_norm = RMSNorm(ple_size, eps=config.rms_norm_eps)
        for i in range(self.loop_layout.core_start, E4B_CORE_END):
            layer = model.layers[i]
            layer.second_pass_ple = _SecondPassPLE(config, f"{prefix}.layers.{i}.second_pass_ple")
        self.second_pass_per_layer_embeddings = self.per_layer_embeddings.new_zeros(
            (self.per_layer_embeddings.shape[0], self.loop_layout.core_layers, ple_size)
        )

    def _second_pass_token_ple(self, input_ids):
        model = self.language_model.model
        in_vocab = (input_ids >= 0) & (input_ids < model.vocab_size_per_layer_input)
        safe_input_ids = torch.where(in_vocab, input_ids, torch.zeros_like(input_ids))
        embeds = model.second_pass_embed_tokens_per_layer(safe_input_ids) * model.embed_scale_per_layer
        return embeds.reshape(-1, self.loop_layout.core_layers, self.config.text_config.hidden_size_per_layer_input)

    def embed_input_ids(self, input_ids, multimodal_embeddings=None, *, is_multimodal=None):
        if self.loop_layout.pass_specific_ple and self.num_passes == 2:
            # vLLM passes merged embeddings to forward even for text-only batches.
            ple_ids = input_ids
            if is_multimodal is not None:
                ple_ids = torch.where(
                    is_multimodal.to(input_ids.device, non_blocking=True), torch.zeros_like(input_ids), input_ids
                )
            raw = self._second_pass_token_ple(ple_ids)
            self.second_pass_per_layer_embeddings[: raw.shape[0]].copy_(raw)
        return super().embed_input_ids(input_ids, multimodal_embeddings, is_multimodal=is_multimodal)

    def load_weights(self, weights):
        if self.num_passes == 1:
            return super().load_weights(weights)

        missing = set()
        banks = []
        if self.loop_layout.pass_specific_ple:
            banks.append("PLE")
            missing.update(f"model.language_model.{name}.weight" for name in PLE_INPUT_MODULES)
            missing.update(
                f"model.language_model.layers.{i}.second_pass_ple.{name}.weight"
                for i in range(self.loop_layout.core_start, E4B_CORE_END)
                for name in PLE_LAYER_MODULES
            )
        if self.loop_layout.separate_second_pass_attention:
            banks.append("attention")
            projections = ATTENTION_PROJECTIONS
            if self.loop_layout.separate_second_pass_norms:
                projections += ATTENTION_NORMS
            if self.loop_layout.differential_attention:
                projections += ("lambda_proj",)
            missing.update(
                f"model.language_model.layers.{i}.self_attn.second_pass_projections.{name}.weight"
                for i in range(self.loop_layout.core_start, E4B_CORE_END)
                for name in projections
            )
        if self.loop_layout.separate_second_pass_norms:
            banks.append("norm")
            missing.update(
                f"model.language_model.layers.{i}.second_pass_norms.{name}.weight"
                for i in range(self.loop_layout.core_start, E4B_CORE_END)
                for name in BLOCK_NORMS
            )
        if not missing:
            return super().load_weights(weights)

        def checked_weights():
            for name, weight in weights:
                missing.discard(name)
                yield name, weight

        loaded = super().load_weights(checked_weights())
        # vLLM tracks packed QKV as one parameter, even when only one shard loaded.
        if missing:
            raise ValueError(f"Missing second-pass {'/'.join(banks)} weights: {', '.join(sorted(missing))}")
        return loaded

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        if intermediate_tensors is not None:
            raise ValueError("Looped Gemma expects one pipeline stage")
        self._clear_mm_prefix_for_full_attn_layers()
        model = self.language_model.model
        if inputs_embeds is None:
            state = model.embed_input_ids(input_ids)
            raw_ple = model.get_per_layer_inputs(input_ids)
        else:
            state = inputs_embeds
            # Gemma's multimodal wrapper cached the token-ID lookup before merging soft tokens.
            raw_ple = self.per_layer_embeddings[: state.shape[0]]
        ple = model.project_per_layer_inputs(state, raw_ple)
        next_ple = ple
        if self.loop_layout.pass_specific_ple and self.num_passes == 2:
            raw = (
                self._second_pass_token_ple(input_ids)
                if inputs_embeds is None
                else self.second_pass_per_layer_embeddings[: state.shape[0]]
            )
            projection = model.second_pass_per_layer_model_projection(state) * model.per_layer_projection_scale
            config = self.config.text_config
            projection = projection.reshape(-1, config.num_hidden_layers, config.hidden_size_per_layer_input)
            projection = projection[:, self.loop_layout.core_start : E4B_CORE_END, :].contiguous()
            projection = model.second_pass_per_layer_projection_norm(projection)
            next_ple = (projection + raw) * model.per_layer_input_scale
        core_start = self.loop_layout.core_start
        anchor = _run_decoder_layers(model.layers[:core_start], 0, positions, state, ple, **kwargs)
        previous = None
        for p in range(self.num_passes):
            start = anchor
            if self.variant == "dory" and p:
                start = dory_gated_input(anchor, state, model.loop_gate)
            # The cross-decoder already points to physical layers 23/24 (one-based).
            # Use their original slots on the final visit; earlier visits use independent slots.
            cache_visit = (p + 1) % self.num_passes
            state, previous = _core_pass(
                model.layers,
                positions,
                start,
                previous,
                cache_visit,
                self.variant == "inkling" and p + 1 < self.num_passes,
                kwargs,
                core_start=core_start,
                block_size=self.loop_layout.message_block_size,
                ple=next_ple if p == 1 else ple,
            )
        state = _run_decoder_layers(model.layers[E4B_CORE_END:], E4B_CORE_END, positions, state, ple, **kwargs)
        return model.norm(state)
