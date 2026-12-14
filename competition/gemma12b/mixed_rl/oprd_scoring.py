"""Replay student prefixes through Gemma backbones and project only the required logit rows."""

import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from competition.gemma12b.looped.modeling_looped_e4b import LoopedGemma4E4BForConditionalGeneration
from competition.gemma12b.mixed_rl.oprd import guided_logits, student_support
from competition.gemma12b.mixed_rl.oprd_attention import BACKEND, HOPPER_LONG_BACKEND, enable_replay_attention
from competition.gemma12b.native_e4b import STOCK_E4B_ARCHITECTURE, is_stock_e4b
from halo.model_loading.model_preparation import auto_load_model
from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads
from halo.models.head_transform import HeadTransform


def _token_ids(path):
    path = Path(path)
    vocab = Tokenizer.from_file(str(path / "tokenizer.json")).get_vocab(with_added_tokens=True)
    width = json.loads((path / "config.json").read_bytes())["text_config"]["vocab_size"]
    if len(vocab) != width or set(vocab.values()) != set(range(width)):
        raise ValueError(f"Tokenizer must name every output column exactly once: {path}")
    return vocab


def verify_vocabularies(student_path, teacher_path, reference_path=None):
    """Ensure every logit and context ID has the same meaning before loading the three checkpoints."""
    student = _token_ids(student_path)
    for path in (teacher_path,) if reference_path is None else (teacher_path, reference_path):
        if _token_ids(path) != student:
            raise ValueError(f"OPRD needs the same token-to-ID mapping as the student: {path}")
    return len(student)


def load_gemma(path, device, *, frozen, full_loop_backprop=False, last_pass_backprop=False):
    """Load a local dense Gemma 4 composite, retaining its original output transform and loop implementation."""
    config = json.loads((Path(path) / "config.json").read_bytes())
    attention = (
        {"text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}
        if config.get("audio_config") is not None
        else "sdpa"
    )
    model_class = None
    looped_e4b = config.get("architectures") == [LoopedGemma4E4BForConditionalGeneration.__name__]
    if (full_loop_backprop or last_pass_backprop) and looped_e4b:
        # Use the current reader checkpointing even when resuming from an older E4B checkpoint.
        model_class = LoopedGemma4E4BForConditionalGeneration
    model = auto_load_model(
        str(path),
        trust_remote_code=model_class is None,
        model_class=model_class,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation=attention,
        device_map={"": str(device)},
    )
    if model.config.model_type not in {"gemma4", "gemma4_unified"}:
        raise ValueError(f"Expected a Gemma 4 backbone, got {model.config.model_type}")
    head = model.get_output_embeddings()
    width = model.config.get_text_config().vocab_size
    if type(head) is not nn.Linear or head.out_features != width:
        raise ValueError("OPRD requires a plain output projection with one row per vocabulary ID")
    if torch.device(device).type == "cuda":
        major = torch.cuda.get_device_capability(device)[0]
        if major == 10:
            enable_replay_attention(model)
        elif major == 9 and (looped_e4b or is_stock_e4b(config)):
            patch_sdpa_for_wide_heads()
    if frozen:
        model.eval().requires_grad_(False)
    else:
        model.train()
    return model


def validate_student(config):
    variant = getattr(config, "loop_variant", None)
    if variant == "inkling" or (
        variant == "dory"
        and getattr(config, "model_type", None) == "gemma4"
        and getattr(config, "loop_boundary", "anchor_gated") == "anchor_gated"
    ):
        return
    raise ValueError("Loop depth requires an Inkling student or an anchor-gated Dory E4B student")


def prepare_student(student, *, full_loop_backprop, last_pass_backprop=False):
    if is_stock_e4b(student.config.to_dict()):
        if full_loop_backprop or last_pass_backprop:
            raise ValueError("Stock E4B cannot use loop backpropagation")
    else:
        validate_student(student.config)
    if full_loop_backprop or last_pass_backprop:
        student.requires_grad_(True)
    if last_pass_backprop:
        if not hasattr(student, "set_loop_backprop_passes"):
            raise ValueError("Student does not support last-pass backpropagation")
        student.set_loop_backprop_passes(1)
    elif full_loop_backprop:
        if hasattr(student, "set_loop_backprop_passes"):
            student.set_loop_backprop_passes(0)
        elif student.config.loop_backprop_passes != 0:
            raise ValueError("Student does not support full loop backpropagation")
    student.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})


def active_hidden(model, inputs, positions, *, depth=None):
    """Return [active,H] from flat [B,T] predictor indices, with each target at predictor+1 in its row."""
    device = model.get_input_embeddings().weight.device
    kwargs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
    if depth is not None:
        if type(depth) is not int or depth not in (1, 2, 3):
            raise ValueError("Score each student group with its assigned depth (1, 2 or 3)")
        if depth != 1 or getattr(model.config, "architectures", None) != [STOCK_E4B_ARCHITECTURE]:
            validate_student(model.config)
            kwargs["loop_num_passes"] = depth
    ids = kwargs.get("input_ids")
    if (
        ids is not None
        and ids.shape[0] == 1
        and ids.shape[1] > 1024
        and inputs.keys() == {"input_ids"}
    ):
        backend = model.config.get_text_config()._attn_implementation
        if backend == BACKEND:
            offsets = torch.tensor([0, ids.shape[1]], dtype=torch.int32, device=device)
            kwargs["attention_mask"] = {"full_attention": offsets, "sliding_attention": offsets}
            if getattr(model.config, "architectures", None) == [STOCK_E4B_ARCHITECTURE]:
                # Explicit positions retain the full sequence and bypass Gemma's 4D mask slicing.
                kwargs["logits_to_keep"] = torch.arange(ids.shape[1], device=device)
        elif backend == HOPPER_LONG_BACKEND:
            # Stock Gemma's shared-KV layers accept None or slice a four-dimensional mask.
            # The Hopper kernel builds its offsets from Q/K after this step.
            kwargs["attention_mask"] = {"full_attention": None, "sliding_attention": None}
    hidden = model.base_model(**kwargs, use_cache=False, return_dict=True).last_hidden_state
    return hidden.flatten(0, 1).index_select(0, positions.to(device, non_blocking=True))


def project_logits(model, hidden):
    """Apply the native differentiable student output head to a chunk of active hidden rows."""
    transform = HeadTransform(softcap=model.config.get_text_config().final_logit_softcapping)
    return transform.project(model.get_output_embeddings(), hidden)


@torch.no_grad()
def selected_logits(model, hidden, ids):
    """Score student-selected token IDs on the frozen head's device and return only [N,K] values."""
    if hidden.ndim != 2 or ids.ndim != 2 or ids.size(0) != hidden.size(0):
        raise ValueError("Expected hidden rows [N,H] paired with output vocabulary indices [N,K]")
    head = model.get_output_embeddings()
    local_ids = ids.to(head.weight.device, non_blocking=True)
    weights = F.embedding(local_ids, head.weight)
    logits = torch.bmm(weights, hidden.unsqueeze(-1)).squeeze(-1)
    if head.bias is not None:
        logits = logits + head.bias[local_ids]
    transform = HeadTransform(softcap=model.config.get_text_config().final_logit_softcapping)
    return transform.scale_logits(logits).to(ids.device, non_blocking=True)


def guide_student_logits(
    logits,
    actions,
    teacher,
    teacher_hidden,
    *,
    strength,
    negative_scale,
    support_top_k,
    guidance_direction,
    reference=None,
    reference_hidden=None,
):
    """Project verifier gradients using the frozen teacher and the selected reference."""
    support = student_support(logits, actions, support_top_k)
    teacher_logits = selected_logits(teacher, teacher_hidden, support)
    reference_logits = (
        logits.detach().gather(-1, support)
        if reference_hidden is None
        else selected_logits(reference, reference_hidden, support)
    )
    return guided_logits(
        logits,
        teacher_logits,
        reference_logits,
        support,
        strength=strength,
        negative_scale=negative_scale,
        guidance_direction=guidance_direction,
    )
