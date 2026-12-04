"""Exercise routed updates, the token denominator and truncated sampling against a dense oracle."""

import copy
from types import SimpleNamespace

import pytest
import torch
from transformers import Gemma4UnifiedConfig, Gemma4UnifiedTextConfig

from competition.gemma12b.looped.modeling_looped_gemma import LoopedGemmaForConditionalGeneration
from competition.gemma12b.mixed_rl.oprd_update import sampled_logps, update_round


def test_sampling_distribution():
    x = torch.tensor([[4, 1, 2, 2, 0], [2, 1, 6, 3, 0]], dtype=torch.float32)
    for k, p in ((-1, 1.0), (3, 0.95), (2, 1.0), (-1, 0.55), (1, 1.0)):
        values, ids = x.sort(dim=-1)
        if k > 0:
            values = values.masked_fill(values < values[:, -k, None], -torch.inf)
        if p != 1:
            values = values.masked_fill(values.softmax(-1).cumsum(-1) <= 1 - p, -torch.inf)
        expected = torch.empty_like(x).scatter_(1, ids, values.log_softmax(-1))
        for i in range(5):
            torch.testing.assert_close(sampled_logps(x, torch.tensor([i, i]), k, p), expected[:, i])


def test_tied_nucleus_matches_full_sort_gradients():
    x = (torch.arange(256).remainder(11).float() / 4).repeat(3, 1).requires_grad_()
    actions = torch.tensor([10, 21, 32])
    sorted_logits, ids = x.sort(dim=-1)
    keep_k = sorted_logits >= sorted_logits[:, -64, None]
    values = sorted_logits.masked_fill(~keep_k, -torch.inf)
    keep = values.softmax(-1).cumsum(-1) > 0.5
    ref = values.masked_fill(~keep, -torch.inf).log_softmax(-1)
    dense = torch.empty_like(x).scatter(1, ids, ref).gather(1, actions[:, None]).flatten()
    sparse = sampled_logps(x, actions, 64, 0.5)
    torch.testing.assert_close(sparse, dense)
    torch.testing.assert_close(torch.autograd.grad(sparse.sum(), x)[0], torch.autograd.grad(dense.sum(), x)[0])


@pytest.mark.parametrize("replicated", [False, True])
def test_routed_single_update_matches_dense_gradients(replicated):
    torch.manual_seed(43)
    text = Gemma4UnifiedTextConfig(
        hidden_size=16,
        intermediate_size=32,
        head_dim=8,
        global_head_dim=8,
        num_hidden_layers=48,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_global_key_value_heads=1,
        vocab_size=32,
        hidden_size_per_layer_input=0,
        layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 8,
    )
    student = LoopedGemmaForConditionalGeneration(
        Gemma4UnifiedConfig(
            text_config=text,
            vision_config=None,
            audio_config=None,
            loop_variant="inkling",
            loop_num_passes=3,
            loop_gate_rank=4,
        )
    )
    dense = copy.deepcopy(student)
    expert = copy.deepcopy(student).eval().requires_grad_(False)
    rows = []
    expected = 0
    for k, adv in ((1, 0.4), (2, -0.35), (3, 0.2), (1, 0)):
        ids = torch.tensor([[2, 3, 9, 7]])
        y = torch.tensor([9, 7, 5])
        logits = dense(input_ids=ids, use_cache=False, loop_num_passes=k).logits[0, 1:]
        logp = logits.log_softmax(-1).gather(-1, y[:, None])[:, 0]
        old = logp.detach() + torch.tensor([0, -0.5, 0.5])
        ratio = (logp - old).exp()
        expected -= torch.minimum(ratio * adv, ratio.clamp(0.8, 1.28) * adv).sum() / 12
        rows.append(
            SimpleNamespace(
                prompt_token_ids=[2, 3],
                token_ids=y.tolist(),
                token_logprobs=old.tolist(),
                advantage=adv,
                loop_num_passes=k,
                top_p=1.0,
                top_k=-1,
            )
        )
    expected.backward()
    torch.nn.utils.clip_grad_norm_(dense.parameters(), 1.0)
    optim = torch.optim.SGD(student.parameters(), lr=0.01)
    # Identical teacher and reference give zero direction, even with nonzero branch strengths.
    result = update_round(
        student,
        expert,
        expert,
        optim,
        rows,
        strength=1,
        negative_scale=0.5,
        chunk_tokens=2,
        replicas=[copy.deepcopy(student)] if replicated else (),
    )
    assert result["updated"] and result["tokens"] == 12
    assert abs(result["loss"] - expected.item()) < 1e-6
    for p, q in zip(student.parameters(), dense.parameters(), strict=True):
        if q.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, rtol=2e-4, atol=3e-6)
    assert not update_round(student, None, None, optim, [], strength=0, negative_scale=0)["updated"]
