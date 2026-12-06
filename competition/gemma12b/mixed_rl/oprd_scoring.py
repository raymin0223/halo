"""Replay student prefixes through Gemma backbones and project only the required logit rows."""

import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from competition.gemma12b.looped.modeling_looped_e4b import LoopedGemma4E4BForConditionalGeneration
from competition.gemma12b.mixed_rl.oprd_attention import BACKEND, enable_replay_attention
from halo.model_loading.model_preparation import auto_load_model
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


def load_gemma(path, device, *, frozen, last_pass_backprop=False):
    """Load a local dense Gemma 4 composite, retaining its original output transform and loop implementation."""
    config = json.loads((Path(path) / "config.json").read_bytes())
    attention = (
        {"text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}
        if config.get("audio_config") is not None
        else "sdpa"
    )
    model_class = None
    if last_pass_backprop and config.get("architectures") == [LoopedGemma4E4BForConditionalGeneration.__name__]:
        # Older converted E4B checkpoints bundle their original forward implementation.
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
    if torch.device(device).type == "cuda" and torch.cuda.get_device_capability(device)[0] == 10:
        enable_replay_attention(model)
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
        and getattr(config, "loop_boundary", None) == "anchor_gated"
    ):
        return
    raise ValueError("Loop depth requires an Inkling student or an anchor-gated Dory E4B student")


def prepare_student(student, *, full_loop_backprop, last_pass_backprop=False):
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
        validate_student(model.config)
        if type(depth) is not int or depth not in (1, 2, 3):
            raise ValueError("Score each student group with its assigned depth (1, 2 or 3)")
        kwargs["loop_num_passes"] = depth
    ids = kwargs.get("input_ids")
    if (
        ids is not None
        and ids.shape[0] == 1
        and ids.shape[1] > 1024
        and inputs.keys() == {"input_ids"}
        and model.config.get_text_config()._attn_implementation == BACKEND
    ):
        offsets = torch.tensor([0, ids.shape[1]], dtype=torch.int32, device=device)
        kwargs["attention_mask"] = {"full_attention": offsets, "sliding_attention": offsets}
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
