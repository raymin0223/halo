"""OPRD on the sampled action and the current student's top-k vocabulary coordinates."""

import math

import torch


@torch.no_grad()
def student_support(logits: torch.Tensor, actions: torch.Tensor, topk: int = 10) -> torch.Tensor:
    """Return [action, top-k...] for each predictor position. The action can appear twice."""
    if actions.shape != logits.shape[:-1] or actions.dtype != torch.long:
        raise ValueError("Expected one int64 next-token action per student logit row")
    if topk < 1 or logits.size(-1) == 0:
        raise ValueError("OPRD requires a positive top-k and a nonempty shared vocabulary")
    top_ids = logits.topk(min(topk, logits.size(-1)), dim=-1).indices
    return torch.cat([actions.unsqueeze(-1), top_ids], dim=-1)


class _ProjectVerifierGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, ids, direction, strength, negative_scale):
        ctx.save_for_backward(ids, direction)
        ctx.strength = strength
        ctx.negative_scale = negative_scale
        return logits

    @staticmethod
    def backward(ctx, loss_gradient):
        ids, direction = ctx.saved_tensors
        alignment = (loss_gradient.gather(-1, ids).float() * direction).sum(-1, keepdim=True)
        # The loss gradient is the negative of the verifier's ascent gradient.
        scale = torch.where(alignment < 0, ctx.strength, ctx.negative_scale)
        correction = (scale * alignment * direction).to(loss_gradient.dtype)
        return loss_gradient.scatter_add(-1, ids, correction), None, None, None, None


def guided_logits(
    logits: torch.Tensor,
    teacher_top_logits: torch.Tensor,
    reference_top_logits: torch.Tensor,
    top_ids: torch.Tensor,
    *,
    strength: float,
    negative_scale: float,
    guidance_direction: str = "logit-delta",
) -> torch.Tensor:
    """Identity forward with the paper's signed projection on a GRPO loss's logit gradient.

    Supply matching *final* teacher/reference logits at the IDs from student_support.
    Logit-delta guidance accepts frozen checkpoint or current student logits.
    Reverse-KL guidance uses detached current student logits and renormalizes on the unique support.
    Leading dimensions may be a flat batch of selected assistant predictor positions.
    Both scales are absolute branch coefficients for the current optimizer step.
    """
    if not (math.isfinite(strength) and strength >= 0 and math.isfinite(negative_scale) and negative_scale >= 0):
        raise ValueError("OPRD branch strengths must be finite and nonnegative")
    if guidance_direction not in ("logit-delta", "reverse-kl"):
        raise ValueError(f"Unknown guidance direction: {guidance_direction}")
    if not logits.requires_grad or (strength == 0 and negative_scale == 0):
        return logits
    if (
        top_ids.shape[:-1] != logits.shape[:-1]
        or not top_ids.size(-1)
        or top_ids.dtype != torch.long
        or teacher_top_logits.shape != top_ids.shape
        or reference_top_logits.shape != top_ids.shape
    ):
        raise ValueError("Student support and both sets of guidance logits must align at every predictor")
    with torch.no_grad():
        # Only the sampled action can duplicate an entry in the student's own top-k.
        unique = top_ids != top_ids[..., :1]
        unique[..., 0] = True
        delta = teacher_top_logits.float() - reference_top_logits.float()
        if guidance_direction == "reverse-kl":
            probabilities = reference_top_logits.float().masked_fill(~unique, -torch.inf).softmax(-1)
            # The softmax Jacobian cancels a shared offset. Remove one before computing
            # the weighted mean so a constant teacher shift produces exactly zero.
            delta = delta - delta[..., :1]
            mean = (probabilities * delta).sum(-1, keepdim=True)
            descent = probabilities * (delta - mean)
        else:
            mean = delta.masked_fill(~unique, 0).sum(-1, keepdim=True) / unique.sum(-1, keepdim=True)
            descent = (delta - mean).masked_fill(~unique, 0)
        direction = descent / descent.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return _ProjectVerifierGradient.apply(logits, top_ids, direction, strength, negative_scale)
