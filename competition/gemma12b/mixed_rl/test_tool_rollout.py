"""Exercise iterative local tool calls, policy identity and per-token receipt capture."""

import json

import httpx
import pytest

from competition.gemma12b.mixed_rl import tool_rollout as rollout
from competition.gemma12b.mixed_rl.research import CITATION_MODE, score


def native_response(message, *, model="student-p2", finish="stop"):
    return {
        "model": model,
        "choices": [
            {
                "message": {"role": "assistant", **message},
                "finish_reason": finish,
                "token_ids": [13, 9],
                "logprobs": {
                    "content": [
                        {"token": "token_id:13", "logprob": -0.25},
                        {"token": "token_id:9", "logprob": -1.125},
                    ]
                },
            }
        ],
        "prompt_token_ids": [2, 7, 19],
        "usage": {"completion_tokens": 2, "prompt_tokens": 3},
    }


@pytest.mark.parametrize("domain", ["app", "research"])
def test_two_turn_observations_and_exact_rollout_evidence(monkeypatch, tmp_path, domain):
    key, name = ("code", "python") if domain == "app" else ("query", "search")
    calls, dispatched = [], []

    def action(argument):
        dispatched.append(argument)
        return "observed value"

    class Papers:
        def __init__(self, _):
            pass

        def close(self):
            pass

        search = staticmethod(action)
        read = staticmethod(action)

    monkeypatch.setattr(rollout, "PaperSearch", Papers)
    monkeypatch.setattr(rollout, "start_app", lambda _, p: p.mkdir())
    monkeypatch.setattr(rollout, "app_program", lambda _, __, code: action(code))

    def server(request):
        payload = json.loads(request.content)
        assert "hidden-oracle" not in request.content.decode()
        calls.append(payload)
        if len(calls) == 1:
            call = {
                "id": "t1",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps({key: "input"})},
            }
            return httpx.Response(
                200, json=native_response({"tool_calls": [call], "reasoning": "Inspect."}, finish="tool_calls")
            )
        assert payload["messages"][-1] == {
            "role": "tool",
            "tool_call_id": "t1",
            "name": name,
            "content": "observed value",
        }
        assert payload["messages"][-2]["reasoning"] == "Inspect."
        return httpx.Response(200, json=native_response({"content": "done"}))

    client = httpx.Client(transport=httpx.MockTransport(server))
    monkeypatch.setattr(rollout.httpx, "Client", lambda **_: client)
    episode = tmp_path / "episode"
    evidence = rollout.run_tool_domain(
        {"domain": domain, "source": "awm", "prompt": "Public request", "private": "hidden-oracle"},
        ("student-p2", "http://localhost:8000/v1"),
        456,
        episode,
    )
    assert calls[0]["seed"] != calls[1]["seed"]
    assert all(
        c["chat_template_kwargs"]["enable_thinking"]
        and c["temperature"] == c["top_p"] == 1
        and c["top_k"] == -1
        and c["max_tokens"] == 32768
        for c in calls
    )
    assert dispatched == ["input"]
    assert evidence["final_answer"] == "done" and evidence["episode_dir"] == str(episode)
    assert evidence["assistant_output_tokens"] == [2, 2]
    assert all(
        t["prompt_token_ids"] == [2, 7, 19] and t["token_ids"] == [13, 9] and t["token_logprobs"] == [-0.25, -1.125]
        for t in evidence["student_turns"]
    )


def test_student_alias_checked_before_admitting_a_reply():
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json=native_response({"content": "wrong checkpoint"}))
    )
    with httpx.Client(transport=transport) as client, pytest.raises(ValueError, match="checkpoint or depth"):
        rollout.student_chat(client, ("student-p1", "http://127.0.0.1/v1"), [], [], 1)


def test_server_failure_is_not_a_graded_model_stop():
    with (
        httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(503))) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        rollout.student_chat(client, ("student-p2", "http://127.0.0.1/v1"), [], [], 1)


def test_citation_reward_requires_the_answer_and_observed_evidence(monkeypatch, tmp_path):
    fixture = {
        "papers": {
            "target": {
                "title": "Study of widgets",
                "abstract": "A benchmark.",
                "sections": {"Results": "The benchmark used 81 widgets."},
                "references": [],
            }
        },
        "evidence_sections": {"target": ["Results"]},
    }
    task = {
        "domain": "research",
        "prompt": "How many widgets were used?",
        "metadata": {"reward_mode": CITATION_MODE},
        "private": {"gold_answer": "81", "answer_aliases": ["81 widgets"], "citation_fixture": fixture},
    }
    requests = []

    def server(request):
        messages = json.loads(request.content)["messages"]
        requests.append(messages)
        if len(requests) == 1:
            assert "81" not in request.content.decode()
            name, args = "read_section", {"paper_id": "target", "section": "Results"}
        else:
            assert "The benchmark used 81 widgets." in messages[-1]["content"]
            name, args = "submit_answer", {"answer": "81 widgets"}
        call = {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        return httpx.Response(200, json=native_response({"tool_calls": [call]}, finish="tool_calls"))

    client = httpx.Client(transport=httpx.MockTransport(server))
    monkeypatch.setattr(rollout.httpx, "Client", lambda **_: client)
    evidence = rollout.run_tool_domain(task, ("student-p2", "http://localhost/v1"), 42, tmp_path)
    assert len(requests) == 2
    assert evidence["stop_reason"] == "submitted"
    assert evidence["section_reads"] == [("target", "Results")]
    assert score(task, evidence["final_answer"], evidence["section_reads"]) == 1
    assert score(task, evidence["final_answer"]) == 0
    assert score(task, "18 widgets", evidence["section_reads"]) == 0
