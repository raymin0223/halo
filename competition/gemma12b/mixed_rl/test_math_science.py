"""Exercise the screened answer formats and native one-turn receipts."""

import json

import httpx
import pytest

from competition.gemma12b.answer_scoring import correct
from competition.gemma12b.mixed_rl import math_science
from competition.gemma12b.mixed_rl.test_tool_rollout import native_response

MATH = {"metadata": {"reward_mode": "exact_integer"}, "private": {"gold_answer": "71"}}
CHOICE = {"metadata": {"verifier": "choice_letter"}, "private": {"gold_answer": "B", "choices": ["one", "two"]}}
NUMERIC = {"metadata": {"verifier": "exact_decimal"}, "private": {"gold_answer": "2000", "unit": "m/s"}}
ZERO = {"metadata": {"verifier": "exact_decimal"}, "private": {"gold_answer": "0"}}


@pytest.mark.parametrize(
    ("task", "answer", "finish_reason", "expected"),
    [
        (MATH, "Working\nTherefore $\\boxed{071}$.", "stop", 1),
        (MATH, "Answer: ７１", "stop", 1),
        (MATH, "71\n72", "stop", 0),
        (MATH, "71.0", "stop", 0),
        (MATH, "71", "length", 0),
        (CHOICE, "Working\nThe final answer is (b).", "stop", 1),
        (CHOICE, "B or A", "stop", 0),
        (CHOICE, "C", "stop", 0),
        (NUMERIC, "Answer: $2.02\\times10^{3}$ m/s", "stop", 0),
        (NUMERIC, "Final answer: $2.02\\times10^{3} \\mathrm{m/s}$", "stop", 1),
        (NUMERIC, "1,980", "stop", 1),
        (NUMERIC, "2020.01", "stop", 0),
        (NUMERIC, "2000 cm/s", "stop", 0),
        (ZERO, "−0.0", "stop", 1),
        (ZERO, "0.001", "stop", 0),
        (ZERO, "NaN", "stop", 0),
    ],
)
def test_score(task, answer, finish_reason, expected):
    assert math_science.score(task, answer, finish_reason) == expected


def test_oversized_integer_is_incorrect():
    assert math_science.score(MATH, "9" * 32768, "stop") == 0


@pytest.mark.parametrize(
    ("answer", "finish_reason", "expected"),
    [
        ("Working\nAnswer: 071", "stop", True),
        (r"Therefore $\boxed{071}$.", "stop", True),
        (r"$\fbox{71}$", "stop", True),
        ("The greatest integer is 71.", "stop", False),
        ("$29+42=71$.", "stop", False),
        (r"\boxed{71}", "length", False),
    ],
)
def test_aime_and_training_use_the_same_integer_rule(answer, finish_reason, expected):
    assert correct("aime", answer, 71, finish_reason=finish_reason) is expected
    assert math_science.score(MATH, answer, finish_reason) == int(expected)


def test_one_user_only_call_uses_standard_sampling_and_keeps_native_evidence(monkeypatch, tmp_path):
    requests = []

    def server(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=native_response({"content": "71", "reasoning": "Private reasoning"}))

    client = httpx.Client(transport=httpx.MockTransport(server))
    monkeypatch.setattr(math_science.httpx, "Client", lambda **_: client)
    task = {**MATH, "prompt": "Solve the public problem.", "private": {**MATH["private"], "secret": "unused"}}
    evidence = math_science.run_math_science(task, ("student-p2", "http://localhost/v1"), 456, tmp_path)

    assert len(requests) == 1
    request = requests[0]
    assert request["messages"] == [{"role": "user", "content": task["prompt"]}]
    assert "tools" not in request
    assert request["seed"] == 456
    assert request["max_tokens"] == 32768
    assert (request["temperature"], request["top_p"], request["top_k"]) == (1.0, 1.0, -1)
    assert request["chat_template_kwargs"] == {"enable_thinking": True}
    assert evidence["final_answer"] == "71"
    assert evidence["finish_reason"] == "stop"
    assert evidence["assistant_output_tokens"] == [2]
    [turn] = evidence["student_turns"]
    assert turn["served_model"] == "student-p2"
    assert turn["prompt_token_ids"] == [2, 7, 19]
    assert turn["token_ids"] == [13, 9]
    assert turn["token_logprobs"] == [-0.25, -1.125]


def test_prompt_context_error_does_not_yield_a_graded_episode(monkeypatch, tmp_path):
    transport = httpx.MockTransport(lambda _: httpx.Response(400, json={"error": {"code": "context_length_exceeded"}}))
    client = httpx.Client(transport=transport)
    monkeypatch.setattr(math_science.httpx, "Client", lambda **_: client)
    with pytest.raises(ValueError, match="serving context"):
        math_science.run_math_science({"prompt": "Public prompt"}, ("student-p2", "http://localhost/v1"), 42, tmp_path)
