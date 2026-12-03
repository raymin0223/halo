"""An interrupted AppWorld run keeps its original model responses for each task."""

import json
from pathlib import Path

import pytest
import requests


def test_acknowledged_response_is_replayed_and_uncertain_sample_is_retained(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "competition/gemma12b/agents"))
    from run_app_react import RecordedSession  # noqa: PLC0415

    calls = []

    def complete(session, url, **kwargs):
        calls.append(kwargs["json"])
        response = requests.Response()
        response.status_code = 200
        answer = {"role": "assistant", "content": "visible code", "reasoning": "private scratch"}
        response._content = json.dumps({"choices": [{"message": answer}]}).encode()
        return response

    monkeypatch.setattr(requests.Session, "post", complete)
    payload = {"messages": [{"role": "user", "content": "task"}], "seed": 42}
    endpoint = "http://127.0.0.1:18762/v1/chat/completions"
    with RecordedSession(tmp_path) as session:
        session.post(endpoint, json=payload).raise_for_status()
    with RecordedSession(tmp_path) as session:
        replay = session.post(endpoint, json=payload).json()["choices"][0]["message"]
        assert replay == {"role": "assistant", "content": "visible code"}
        (tmp_path / "01.pending").touch()
        with pytest.raises(FileExistsError):
            session.post(endpoint, json=payload)
    with RecordedSession(tmp_path) as session, pytest.raises(ValueError, match="diverged"):
        session.post(endpoint, json={**payload, "seed": 1})
    assert calls == [payload]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
