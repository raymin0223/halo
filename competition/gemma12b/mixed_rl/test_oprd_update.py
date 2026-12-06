"""Exercise routed updates, the token denominator and truncated sampling against a dense oracle."""

import copy
from array import array
from collections import Counter
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
from transformers import Gemma4UnifiedConfig, Gemma4UnifiedTextConfig

from competition.gemma12b.looped.modeling_looped_gemma import LoopedGemmaForConditionalGeneration
from competition.gemma12b.mixed_rl import oprd_update
from competition.gemma12b.mixed_rl.oprd_replay import ReplayTurn
from competition.gemma12b.mixed_rl.oprd_scoring import active_hidden, validate_student
from competition.gemma12b.mixed_rl.oprd_update import partition_replay, sampled_logps, update_round


def test_resume_applies_current_optimizer_decay_and_lr(tmp_path):
    student = torch.nn.Linear(1, 1)
    initial = oprd_update.load_optimizer(student, lr=2e-7, weight_decay=0.0)
    for parameter in student.parameters():
        parameter.grad = torch.ones_like(parameter)
    initial.step()
    saved = tmp_path / "optimizer.pt"
    torch.save(initial.state_dict(), saved)

    resumed = oprd_update.load_optimizer(student, lr=4e-7, weight_decay=0.01, saved_state=saved)
    group = resumed.param_groups[0]
    assert (group["lr"], group["weight_decay"]) == (4e-7, 0.01)
    assert resumed.state.keys() == initial.state.keys()
    for parameter, state in resumed.state.items():
        torch.testing.assert_close(state["exp_avg"], initial.state[parameter]["exp_avg"])


def test_anchor_gated_dory_e4b_uses_the_assigned_replay_depth():
    config = SimpleNamespace(model_type="gemma4", loop_variant="dory", loop_boundary="anchor_gated")
    embeddings = torch.nn.Embedding(3, 2)

    def base_model(*, input_ids, loop_num_passes, use_cache, return_dict):
        assert loop_num_passes == 2 and not use_cache and return_dict
        return SimpleNamespace(last_hidden_state=embeddings(input_ids))

    student = SimpleNamespace(config=config, get_input_embeddings=lambda: embeddings, base_model=base_model)
    hidden = active_hidden(student, {"input_ids": torch.tensor([[0, 1]])}, torch.tensor([1]), depth=2)
    torch.testing.assert_close(hidden, embeddings.weight[1:2])

    with pytest.raises(ValueError, match="assigned depth"):
        active_hidden(student, {"input_ids": torch.tensor([[0]])}, torch.tensor([0]), depth=4)
    for model_type, boundary in (("gemma4_unified", "anchor_gated"), ("gemma4", "anchor_scale_v1")):
        with pytest.raises(ValueError, match="anchor-gated Dory E4B"):
            validate_student(SimpleNamespace(model_type=model_type, loop_variant="dory", loop_boundary=boundary))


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


def make_student(vocab_size=32):
    text = Gemma4UnifiedTextConfig(
        hidden_size=16,
        intermediate_size=32,
        head_dim=8,
        global_head_dim=8,
        num_hidden_layers=48,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_global_key_value_heads=1,
        vocab_size=vocab_size,
        hidden_size_per_layer_input=0,
        layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 8,
    )
    return LoopedGemmaForConditionalGeneration(
        Gemma4UnifiedConfig(
            text_config=text,
            vision_config=None,
            audio_config=None,
            loop_variant="inkling",
            loop_num_passes=3,
            loop_gate_rank=4,
        )
    )


@pytest.mark.parametrize("replicated", [False, True])
def test_routed_single_update_matches_dense_gradients(replicated, monkeypatch):
    monkeypatch.setattr("competition.gemma12b.mixed_rl.oprd_update.GPU_CHECKPOINT_TOKENS", 6)
    torch.manual_seed(43)
    student = make_student()
    dense = copy.deepcopy(student)
    expert = copy.deepcopy(student).eval().requires_grad_(False)
    rows = []
    expected = 0
    for k, adv in ((1, 0.4), (2, -0.35), (3, 0.2), (1, 0)):
        prefix = [2, 3] + [4] * (k - 1) * 3
        y = torch.tensor([9, 7, 5])
        ids = torch.tensor([prefix + y[:-1].tolist()])
        logits = dense(input_ids=ids, use_cache=False, loop_num_passes=k).logits[0, len(prefix) - 1 :]
        logp = logits.log_softmax(-1).gather(-1, y[:, None])[:, 0]
        old = logp.detach() + torch.tensor([0, -0.5, 0.5])
        ratio = (logp - old).exp()
        expected -= torch.minimum(ratio * adv, ratio.clamp(0.8, 1.28) * adv).sum() / 12
        rows.append(
            SimpleNamespace(
                prompt_token_ids=prefix,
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


def test_detached_student_reference_matches_equivalent_frozen_policy(monkeypatch):
    torch.manual_seed(46)
    initial = make_student(vocab_size=128)
    reference = copy.deepcopy(initial).eval().requires_grad_(False)
    teacher = copy.deepcopy(reference)
    head = teacher.get_output_embeddings()
    favored_action = 9
    bias = torch.zeros(head.out_features)
    bias[favored_action] = 10
    head.bias = torch.nn.Parameter(bias, requires_grad=False)
    prefix = [2, 3, 4]
    actions = [favored_action] * 3
    with torch.no_grad():
        ids = torch.tensor([prefix + actions[:-1]])
        logits = initial(input_ids=ids, use_cache=False, loop_num_passes=3).logits
        logps = logits[0, len(prefix) - 1 :].log_softmax(-1)[:, favored_action]
    rows = [
        SimpleNamespace(
            prompt_token_ids=prefix,
            token_ids=actions,
            token_logprobs=logps.tolist(),
            advantage=1,
            loop_num_passes=3,
            top_p=1.0,
            top_k=-1,
        )
    ]

    calls = []
    active_hidden = oprd_update.active_hidden

    def observe(model, *args, **kwargs):
        calls.append(model)
        return active_hidden(model, *args, **kwargs)

    monkeypatch.setattr(oprd_update, "active_hidden", observe)
    guided = copy.deepcopy(initial)
    fixed = copy.deepcopy(initial)
    grpo = copy.deepcopy(initial)
    for model, frozen_reference, strength, expected_calls in (
        (guided, None, 0.5, [teacher, guided]),
        (fixed, reference, 0.5, [teacher, reference, fixed]),
        (grpo, None, 0.0, [grpo]),
    ):
        calls.clear()
        result = update_round(
            model,
            teacher,
            frozen_reference,
            torch.optim.SGD(model.parameters(), lr=0.01),
            rows,
            strength=strength,
            negative_scale=0,
            support_top_k=100,
            chunk_tokens=2,
        )
        assert result["updated"] and result["tokens"] == len(actions)
        assert calls == expected_calls

    changed_grad = False
    for reused, frozen, unguided in zip(guided.parameters(), fixed.parameters(), grpo.parameters(), strict=True):
        torch.testing.assert_close(reused, frozen)
        if reused.grad is not None:
            torch.testing.assert_close(reused.grad, frozen.grad, rtol=2e-4, atol=3e-6)
            changed_grad |= not torch.allclose(reused.grad, unguided.grad)
    assert changed_grad


@pytest.mark.parametrize("reference_source", [None, "checkpoint", "student"])
def test_nested_replay_preserves_each_overlapping_action_and_its_weight(reference_source, monkeypatch):
    torch.manual_seed(52)
    initial = make_student(vocab_size=16)
    guided = reference_source is not None
    uses_checkpoint = reference_source == "checkpoint"
    teacher = make_student(vocab_size=16).eval().requires_grad_(False) if guided else None
    reference = make_student(vocab_size=16).eval().requires_grad_(False) if uses_checkpoint else None

    def logits(tokens):
        ids = torch.tensor([tokens], dtype=torch.long)
        return initial(input_ids=ids, use_cache=False, loop_num_passes=3).logits[0]

    with torch.no_grad():
        trajectory = [2, 3, 4]
        for _ in range(6):
            trajectory.append(int(logits(trajectory)[-1].argmax()))
        scores = logits(trajectory[:-1])
        rows = []
        for domain, start, end, advantage, top_k, top_p in (
            ("app", 3, 7, -0.6, -1, 1.0),
            ("research", 4, 9, 0.8, 4, 0.95),
        ):
            actions = trajectory[start:end]
            observed = sampled_logps(scores[start - 1 : end - 1], torch.tensor(actions), top_k, top_p)
            assert observed.isfinite().all()
            # Include clipping in the positive and negative advantage branches.
            old = observed + torch.linspace(-0.6, 0.6, len(actions))
            rows.append(
                ReplayTurn(
                    domain,
                    domain,
                    0,
                    3,
                    advantage,
                    array("I", trajectory[:start]),
                    array("I", actions),
                    array("f", old.tolist()),
                    top_k,
                    top_p,
                    1.0,
                )
            )

    calls = []
    active_hidden = oprd_update.active_hidden

    def record(model, *args, **kwargs):
        calls.append(model)
        return active_hidden(model, *args, **kwargs)

    monkeypatch.setattr(oprd_update, "active_hidden", record)
    results = []
    for mode in ("off", "frozen", "all"):
        model = copy.deepcopy(initial)
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        calls.clear()
        summary = update_round(
            model,
            teacher,
            reference,
            torch.optim.SGD(model.parameters(), lr=0.01),
            rows,
            strength=0.5 if guided else 0.0,
            negative_scale=0.0,
            chunk_tokens=2,
            support_top_k=6,
            guidance_direction="reverse-kl" if reference_source == "student" else "logit-delta",
            prefix_reuse=mode,
        )
        student_count = 1 if mode == "all" else 2
        frozen_count = (2 if mode == "off" else 1) if guided else 0
        assert calls.count(model) == summary["student_forwards"] == student_count
        assert calls.count(teacher) == frozen_count
        assert calls.count(reference) == (frozen_count if uses_checkpoint else 0)
        assert summary.get("teacher_forwards", 0) == frozen_count
        assert summary.get("reference_forwards", 0) == (frozen_count if uses_checkpoint else 0)
        assert summary["tokens"] == 9
        assert summary["student_input_tokens"] == (8 if mode == "all" else 14)
        assert summary["outside_sampling_support"] == 0
        assert 0 < summary["clip_fraction"] < 1
        results.append((summary, model))

    baseline, baseline_model = results[0]
    for summary, candidate in results[1:]:
        assert summary["loss"] == pytest.approx(baseline["loss"], abs=2e-6)
        assert summary["clip_fraction"] == baseline["clip_fraction"]
        for param, expected in zip(candidate.parameters(), baseline_model.parameters(), strict=True):
            torch.testing.assert_close(param, expected, rtol=2e-4, atol=3e-6)
            if expected.grad is not None:
                torch.testing.assert_close(param.grad, expected.grad, rtol=2e-4, atol=3e-6)


def test_partition_reserves_offloaded_work_and_covers_every_sample(monkeypatch):
    monkeypatch.setattr("competition.gemma12b.mixed_rl.oprd_update.GPU_CHECKPOINT_TOKENS", 20)
    rows = [
        SimpleNamespace(prompt_token_ids=range(length + 1 - actions), token_ids=range(actions), loop_num_passes=depth)
        for length, actions, depth in [(40, 6, 3), (24, 3, 1)]
        + [(12 + i % 6, 1 + i % 5, 1 + i % 3) for i in range(60)]
    ]
    shards = partition_replay(rows, 4)
    assert shards == partition_replay(rows, 4)
    assert partition_replay(rows, 1)[0] is rows
    assert sorted(id(r) for p in shards for r in p) == sorted(map(id, rows))
    assert sum(len(r.token_ids) for p in shards for r in p) == sum(len(r.token_ids) for r in rows)
    assert all(any(r is long_row for r in shards[-1]) for long_row in rows[:2])
    assert all(shards)
    for shard in shards:
        old_order = [(len(r.token_ids) + len(r.prompt_token_ids)) * (1 + r.loop_num_passes) for r in shard]
        assert old_order == sorted(old_order, reverse=True)


def test_partition_shares_offloaded_calls_across_secondary_replicas(monkeypatch):
    monkeypatch.setattr(oprd_update, "GPU_CHECKPOINT_TOKENS", 20)
    rows = [
        SimpleNamespace(prompt_token_ids=range(length), token_ids=[3], loop_num_passes=depth)
        for length, depth in [(40, 3), (35, 1), (24, 2), (12, 2), (11, 1)]
    ]
    primary, secondary, third = partition_replay(rows, 3, distribute_offloaded=True)
    assert all(len(row.prompt_token_ids) <= 20 for row in primary)
    assert any(len(row.prompt_token_ids) > 20 for row in secondary)
    assert any(len(row.prompt_token_ids) > 20 for row in third)
    assert sorted(map(id, primary + secondary + third)) == sorted(map(id, rows))


def test_resident_backward_oom_retries_only_the_failed_replica_without_duplicate_gradients(monkeypatch):
    class PlaceableStudent(torch.nn.Module):
        def __init__(self, device):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([0.25, -0.125]))
            self.placement = SimpleNamespace(weight=SimpleNamespace(device=torch.device(device)))

        def get_input_embeddings(self):
            return self.placement

    rows = [
        SimpleNamespace(prompt_token_ids=list(range(length)), token_ids=[3], loop_num_passes=1, advantage=advantage)
        for length, advantage in ((4, 0.3), (8, -0.25), (9, 0.2))
    ]
    monkeypatch.setattr(oprd_update, "GPU_CHECKPOINT_TOKENS", 6)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    cleanup = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: cleanup.append(device))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleanup.append("empty_cache"))

    def run(policy):
        student, secondary = PlaceableStudent("cpu"), PlaceableStudent("cuda:1")
        attempts = []

        def accumulate(model, teacher, reference, prefixes, *, settings, locks, memory):
            assert model.weight.grad is None
            attempts.append((model is secondary, memory.adaptive, tuple(len(p.input_ids) for p in prefixes)))
            losses = []
            for prefix in prefixes:
                for row in prefix.turns:
                    multiplier = model.weight.new_tensor([1.0, len(row.prompt_token_ids) * 0.1])
                    loss = (model.weight @ multiplier) * row.advantage / settings.total
                    loss.backward()
                    losses.append(loss.detach())
            if memory.adaptive:
                # A failed backward can have already written some of this call's gradients.
                model.weight.grad.add_(model.weight.new_tensor([87, -13]))
                raise oprd_update._ResidentReplayOOM("injected after a partial backward")
            return torch.stack((sum(losses), torch.tensor(0.0), torch.tensor(0.0))), Counter(
                resident_shard_oom_retries=memory.shard_ooms
            )

        monkeypatch.setattr(oprd_update, "accumulate_rows", accumulate)
        optimizer = torch.optim.SGD(student.parameters(), lr=0.1)
        steps = []
        optimizer.register_step_post_hook(lambda *_: steps.append(1))
        result = update_round(
            student,
            None,
            None,
            optimizer,
            rows,
            strength=0,
            negative_scale=0,
            replicas=[secondary],
            replay_offload=policy,
        )
        assert steps == [1]
        assert secondary.weight.grad is None
        torch.testing.assert_close(secondary.weight.detach(), torch.tensor([0.25, -0.125]))
        return student, result, Counter(attempts)

    baseline, expected, baseline_attempts = run("host")
    recovered, result, attempts = run("adaptive")
    assert cleanup == [torch.device("cuda:1"), "empty_cache"]
    assert baseline_attempts == Counter({(False, False, (4,)): 1, (True, False, (9, 8)): 1})
    assert attempts == baseline_attempts + Counter({(True, True, (9, 8)): 1})
    assert result["resident_shard_oom_retries"] == 1
    assert result["loss"] == expected["loss"]
    assert result["grad_norm"] == expected["grad_norm"]
    torch.testing.assert_close(recovered.weight, baseline.weight, rtol=0, atol=0)
    torch.testing.assert_close(recovered.weight.grad, baseline.weight.grad, rtol=0, atol=0)


def test_resident_forward_oom_retries_with_host_before_accumulating_gradients(monkeypatch):
    device = torch.device("cuda:1")
    model = SimpleNamespace(
        get_input_embeddings=lambda: SimpleNamespace(weight=SimpleNamespace(device=device)),
    )
    inputs = {"input_ids": torch.zeros((1, 10), dtype=torch.long)}
    positions = torch.tensor([1])
    expected = torch.tensor([[1.0, 0.0]])
    events = []
    host = False

    @contextmanager
    def offload():
        nonlocal host
        host = True
        try:
            yield
        finally:
            host = False

    def active(student, actual_inputs, actual_positions, *, depth):
        assert student is model and actual_inputs is inputs and actual_positions is positions and depth == 2
        events.append("host-forward" if host else "resident-forward")
        if not host:
            raise torch.cuda.OutOfMemoryError("injected resident forward failure")
        return expected

    monkeypatch.setattr(oprd_update, "GPU_CHECKPOINT_TOKENS", 6)
    monkeypatch.setattr(oprd_update, "can_keep_long_replay_on_gpu", lambda *args, **kwargs: True)
    monkeypatch.setattr(oprd_update, "offload_replay_checkpoints", offload)
    monkeypatch.setattr(oprd_update, "active_hidden", active)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
    memory = oprd_update.ReplayMemory(adaptive=True)
    for _ in range(2):
        hidden, resident = oprd_update._student_hidden(model, inputs, positions, 2, 128, memory)
        assert hidden is expected and not resident
    assert events == ["resident-forward", "empty_cache", "host-forward", "host-forward"]
    assert memory.resident == 0 and memory.offloaded == 2 and memory.forward_ooms == 1
