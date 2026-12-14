"""Compare Halo's real environmental GRPO step with the original receipt update."""

from array import array
from copy import deepcopy

import pytest
import torch
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from competition.gemma12b.mixed_rl.halo_round import (
    OPDTeacherScores,
    opd_teacher_jobs,
    score_opd_teacher_shard,
    train_receipt_round,
)
from competition.gemma12b.mixed_rl.oprd_replay import ReplayTurn
from competition.gemma12b.mixed_rl.oprd_scoring import active_hidden, project_logits
from competition.gemma12b.mixed_rl.oprd_update import update_round
from competition.gemma12b.mixed_rl.test_oprd_update import make_student


@pytest.mark.parametrize(("guided", "tiled_head"), [(False, False), (False, True), (True, False)])
@pytest.mark.parametrize("parallel", [False, True])
def test_halo_receipts_match_legacy_loss_and_step(tmp_path, guided, tiled_head, parallel):
    torch.manual_seed(33)
    student = make_student()
    legacy = deepcopy(student)
    teacher = make_student().eval().requires_grad_(False) if guided else None
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(32)}, unk_token="1")),
        pad_token="0",
        eos_token="1",
    )
    choices = [
        ([2, 3], [4, 5, 8], 0.5, 1, -0.50),
        ([2, 3, 4, 5], [8, 10], -0.5, 1, 0.55),
        ([2, 9, 7], [4, 5], 0.0, 3, 0.0),
        ([2, 6], [3, 9], -0.25, 2, -0.30),
        ([2, 8, 11], [10, 4], 0.25, 3, 0.10),
    ]
    rows = []
    for prompt, actions, advantage, depth, diff in choices:
        with torch.no_grad():
            hidden = active_hidden(
                student,
                {"input_ids": torch.tensor([prompt + actions[:-1]])},
                torch.arange(len(prompt) - 1, len(prompt) + len(actions) - 1),
                depth=depth,
            )
            logps = project_logits(student, hidden).float().log_softmax(-1)
            behavior = logps.gather(-1, torch.tensor(actions)[:, None]).flatten() + diff
        rows.append(
            ReplayTurn(
                "test",
                "group",
                0,
                depth,
                advantage,
                array("I", prompt),
                array("I", actions),
                array("f", behavior.tolist()),
                -1,
                1.0,
                1.0,
            )
        )
    settings = {
        "strength": 0.5 if guided else 0.0,
        "negative_scale": 0.2 if guided else 0.0,
        "support_top_k": 7,
        "prefix_reuse": "all",
        "chunk_tokens": 2,
    }
    expected = update_round(
        legacy,
        teacher,
        None,
        torch.optim.SGD(legacy.parameters(), lr=0.01),
        rows,
        guidance_direction="reverse-kl",
        **settings,
    )
    actual = train_receipt_round(
        student,
        teacher,
        torch.optim.SGD(student.parameters(), lr=0.01),
        rows,
        output_dir=tmp_path,
        processing_class=tokenizer,
        tiled_head=tiled_head,
        replicas=(deepcopy(student), deepcopy(student)) if parallel else (),
        **settings,
    )
    assert actual["updated"] and actual["tokens"] == expected["tokens"] == 11
    assert actual["replay_sampled_calls"] == 4 and actual["student_forwards"] == 3
    assert len(actual["student_replay_shards"]) == (3 if parallel else 1)
    assert sum(shard["prefixes"] for shard in actual["student_replay_shards"]) == 3
    for name in ("loss", "clip_fraction", "grad_norm"):
        assert actual[name] == pytest.approx(expected[name], abs=1e-6)
    for name, tensor in student.named_parameters():
        torch.testing.assert_close(tensor, legacy.get_parameter(name), rtol=1e-4, atol=1e-6, msg=name)


@pytest.mark.parametrize("prescore", [False, True])
def test_sampled_opd_matches_tokenwise_reverse_kl_advantages(tmp_path, prescore):
    torch.manual_seed(43)
    student = make_student()
    oracle = deepcopy(student)
    teacher = make_student().eval().requires_grad_(False)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(32)}, unk_token="1")),
        pad_token="0",
        eos_token="1",
    )
    rows = []
    expected_loss = 0.0
    expected_advantages = []
    examples = [([2, 3], [4, 5, 8]), ([2, 3, 4, 5], [10, 12]), ([2, 11], [7, 9])]
    for prompt, actions in examples:
        inputs = {"input_ids": torch.tensor([prompt + actions[:-1]])}
        positions = torch.arange(len(prompt) - 1, len(prompt) + len(actions) - 1)
        targets = torch.tensor(actions)[:, None]
        hidden = active_hidden(oracle, inputs, positions, depth=1)
        logp = project_logits(oracle, hidden).float().log_softmax(-1).gather(-1, targets).flatten()
        old = logp.detach() + torch.linspace(-0.5, 0.5, len(actions))
        with torch.no_grad():
            hidden_teacher = active_hidden(teacher, inputs, positions)
            teacher_logp = (
                project_logits(teacher, hidden_teacher).float().log_softmax(-1).gather(-1, targets).flatten()
            )
            advantage = teacher_logp - old
        ratio = (logp - old).exp()
        expected_loss -= torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.28) * advantage).sum()
        expected_advantages.append(advantage)
        rows.append(
            ReplayTurn(
                "test",
                "group",
                0,
                1,
                0.0,
                array("I", prompt),
                array("I", actions),
                array("f", old.tolist()),
                -1,
                1.0,
                1.0,
            )
        )
    expected_loss /= 7
    expected_loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(oracle.parameters(), 1.0)
    torch.optim.SGD(oracle.parameters(), lr=0.01).step()

    opd_scores = None
    if prescore:
        prefixes, jobs = opd_teacher_jobs(rows, student.config, prefix_reuse="all", student_workers=2)
        teacher_scores, _ = score_opd_teacher_shard(teacher, jobs)
        opd_scores = OPDTeacherScores(prefixes, teacher_scores, {})
    result = train_receipt_round(
        student,
        None if prescore else teacher,
        torch.optim.SGD(student.parameters(), lr=0.01),
        rows,
        strength=0.0,
        negative_scale=0.0,
        support_top_k=7,
        prefix_reuse="all",
        chunk_tokens=2,
        output_dir=tmp_path,
        processing_class=tokenizer,
        tiled_head=True,
        replicas=(deepcopy(student),),
        token_opd=True,
        opd_scores=opd_scores,
    )
    assert result["updated"] and result["tokens"] == 7 and result["student_forwards"] == 2
    assert result["sampled_reverse_kl"] == pytest.approx(-torch.cat(expected_advantages).mean().item(), abs=1e-6)
    assert result["loss"] == pytest.approx(expected_loss.item(), abs=1e-6)
    assert result["grad_norm"] == pytest.approx(norm.item(), abs=1e-6)
    assert all(p.grad is None for p in teacher.parameters())
    for name, value in student.named_parameters():
        torch.testing.assert_close(value, oracle.get_parameter(name), rtol=1e-4, atol=1e-6, msg=name)
