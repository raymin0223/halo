"""Shared-weight looped Gemma 4 Unified inference with one paged KV slot per layer visit."""

from copy import copy

from loop_readers import MessageReader, dory_loop_input, dory_unit
from torch import nn
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.models.gemma4_unified import Gemma4UnifiedForConditionalGeneration

logger = init_logger("vllm.halo_looped_gemma")


def _attention_for_pass(physical, cache_config, prefix):
    # Share every projection and norm. Only the paged attention operator owns per-visit state.
    result = copy(physical)
    result._modules = physical._modules.copy()
    result.attn = Attention(
        physical.num_heads,
        physical.head_dim,
        physical.scaling,
        num_kv_heads=physical.num_kv_heads,
        cache_config=cache_config,
        logits_soft_cap=getattr(physical.config, "attn_logit_softcapping", None),
        per_layer_sliding_window=physical.config.sliding_window if physical.is_sliding else None,
        mm_prefix_clamp_sliding_window=physical.is_sliding,
        prefix=prefix,
    )
    return result


def _core_pass(layers, positions, anchor, previous, pass_index, collect, kwargs):
    state = anchor
    blocks = []
    for start in (12, 24):
        message = None
        for layer in layers[start : start + 12]:
            u = state if previous is None else layer.attention_reader(state, previous)
            attention = layer.self_attn if pass_index == 0 else layer.repeat_attention[pass_index - 1]
            delta_a = layer.post_attention_layernorm(attention(positions, layer.input_layernorm(u), **kwargs))
            after_attention = delta_a + state
            u = after_attention if previous is None else layer.mlp_reader(after_attention, previous)
            delta_m = layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(u)))
            state = (delta_m + after_attention) * layer.layer_scalar
            if collect:
                update = delta_a.float() + delta_m.float()
                message = update if message is None else message + update
        if collect:
            blocks.append(message)
    return state, tuple(blocks) if collect else None


class LoopedGemmaForConditionalGeneration(Gemma4UnifiedForConditionalGeneration):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = self.config.text_config
        self.num_passes = self.config.loop_num_passes
        self.variant = getattr(self.config, "loop_variant", "inkling")
        boundary = getattr(self.config, "loop_boundary", "anchor_scale_v1")
        if self.variant == "dory" and boundary not in ("l2", "anchor_scale_v1"):
            raise ValueError(f"Unknown Dory loop boundary: {boundary}")
        self.unit_boundary = self.variant == "dory" and boundary == "l2"
        if self.variant not in {"inkling", "dory"}:
            raise ValueError(f"Unknown loop variant: {self.variant}")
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

        full_attention = set(self._full_attn_layer_idxs)
        layers = self.language_model.model.layers
        for i in range(12, 36):
            layer = layers[i]
            if self.variant == "inkling":
                rank = getattr(self.config, "loop_gate_rank", 64)
                layer.attention_reader = MessageReader(config.hidden_size, rank=rank, eps=config.rms_norm_eps)
                layer.mlp_reader = MessageReader(config.hidden_size, rank=rank, eps=config.rms_norm_eps)
            layer.repeat_attention = nn.ModuleList()
            for repeat in range(self.num_passes - 1):
                slot = 48 + repeat * 24 + i - 12
                # Physical slots 0..47 stay compatible with upstream checkpoint names.
                old = layer.self_attn.attn.layer_name
                name = old.replace(f".layers.{i}.", f".layers.{slot}.")
                if name == old:
                    raise ValueError(f"Unrecognized native attention name {old!r}")
                layer.repeat_attention.append(_attention_for_pass(layer.self_attn, vllm_config.cache_config, name))
                if i in full_attention:
                    full_attention.add(slot)
        self._full_attn_layer_idxs = frozenset(full_attention)
        logger.info(
            "Looped Gemma: %d passes, 48 physical layers, %d independent KV slots. Variant: %s.",
            self.num_passes,
            48 + 24 * (self.num_passes - 1),
            self.variant,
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
            start = anchor
            if self.variant == "dory":
                start = dory_loop_input(anchor, state, unit_boundary=self.unit_boundary, first=pass_index == 0)
            collect = self.variant == "inkling" and pass_index + 1 < self.num_passes
            state, previous = _core_pass(model.layers, positions, start, previous, pass_index, collect, kwargs)
            if self.unit_boundary:
                state = dory_unit(state)
        for layer in model.layers[36:]:
            state, _ = layer(positions, state, None, **kwargs)
        return model.norm(state)
