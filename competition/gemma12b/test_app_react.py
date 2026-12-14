"""Check the shared AppWorld demonstration, date parsing and official grading."""

import hashlib
import json
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from competition.gemma12b.agents import app_react
from competition.gemma12b.agents.appworld_world import IsolatedWorld, begin

LOCAL_ASSETS = (app_react.STORE / "react-a072b7a/instructions.txt").is_file() and (
    app_react.STORE / "data/api_docs/standard/spotify.json"
).is_file()


@pytest.mark.skipif(not LOCAL_ASSETS, reason="Local AppWorld assets required")
def test_prompt_modes_preserve_upstream_and_task_text():
    original = app_react.episode_prompt("original")
    fixed = app_react.episode_prompt()
    assert original == app_react.prepare_prompt().read_text()
    assert original != fixed
    assert hashlib.sha256(fixed.encode()).hexdigest() == app_react.APPWORLD_PROMPTS["fixed"]
    assert "while page_index < 10:" not in fixed
    assert "`datetime.datetime.now()`" in fixed
    task = {"app_descriptions": {}, "main_user": {}, "instruction": "Use `datetime.now()` in the answer."}
    assert app_react.initial_messages(original, task)[-1] == app_react.initial_messages(fixed, task)[-1]
    with pytest.raises(ValueError, match="Unknown AppWorld mode"):
        app_react.episode_prompt("invalid")


@pytest.mark.skipif(not LOCAL_ASSETS or find_spec("appworld") is None, reason="Requires the AppWorld runtime")
def test_demonstration_runs_in_isolated_train_world(tmp_path):
    # Each example cell runs in order, with only the simulator's local APIs available.
    with begin("27e1026_1", tmp_path) as world:
        assert world.execute("print(datetime.datetime.strptime('2024-02-29', '%Y-%m-%d').day)").strip() == "29"
        messages = app_react.initial_messages(app_react.episode_prompt(), world.prompt_data)
        steps = 0
        for index, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            code, _ = app_react.extract_action(message["content"])
            output = world.execute(code)
            steps += 1
            if not code or output.startswith("Execution failed."):
                pytest.fail(f"AppWorld demonstration failed at step {steps}")
            if ".show_api_doc(" in code:
                assert json.loads(output) == json.loads(messages[index + 1]["content"].split("```")[1])
        assert steps == 10 and world.task_completed()


@pytest.mark.parametrize("passed", [True, False])
def test_episode_grades_last_action_at_output_limit(monkeypatch, passed):
    monkeypatch.setattr(app_react, "episode_prompt", lambda mode: "USER:\nAct")
    monkeypatch.setattr(app_react, "initial_messages", lambda *_: [])
    calls = []
    actions = []

    def generate(_session, _args, _messages, _task_id, step, *, max_tokens):
        calls.append(max_tokens)
        answer = f"```python\nprint({step})\n```"
        return answer, "length", {"completion_tokens": max_tokens}

    def evaluate():
        assert actions == ["print(0)", "print(1)"]
        return SimpleNamespace(
            success=passed, num_tests=1, total_count=1, pass_count=int(passed), passes=[], failures=[]
        )

    def execute(action):
        actions.append(action)
        return ""

    world = SimpleNamespace(prompt_data={}, execute=execute, task_completed=lambda: False, evaluate=evaluate)
    result = app_react.run_episode(
        world,
        SimpleNamespace(base_url="http://127.0.0.1:8000/v1"),
        None,
        "task",
        max_episode_output_tokens=48_000,
        generate_fn=generate,
    )

    assert calls == [32_768, 15_232]
    assert result["output_tokens"] == 48_000
    assert result["stop_reason"] == "episode_token_limit"
    assert result["score"] == int(passed)


def test_splitwise_rejects_nonpositive_share_before_recording_expense():
    record_expense = Mock(return_value={"expense_id": 1})
    world = IsolatedWorld.__new__(IsolatedWorld)
    params = {
        "debt_amounts": [10, "0"],
        "debtor_emails": ["a@example.com", "b@example.com"],
        "paid_amount": 10,
        "access_token": "token",
    }
    doc = {"parameters": [{"name": name} for name in params], "path": "/expenses"}
    world._docs = {"splitwise": {"record_expense": doc}}
    world._world = SimpleNamespace(apis={"splitwise": {"record_expense": record_expense}})

    assert world._request("splitwise", "record_expense", params) == (
        False,
        "Each debt amount must be greater than zero.",
    )
    record_expense.assert_not_called()
    valid = {**params, "debt_amounts": [5, 5]}
    assert world._request("splitwise", "record_expense", valid) == (True, {"expense_id": 1})
    record_expense.assert_called_once_with(**valid)
