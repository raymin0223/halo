"""AppWorld resumes the same task panel and replays its original per-task model responses."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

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


@pytest.fixture
def appworld_run(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "competition/gemma12b/agents"))
    import run_app_react  # noqa: PLC0415

    dev = [{"id": f"{n // 3}_{n}", "group": str(n // 3)} for n in range(48)]
    blind = [{"id": "blind_1", "group": "blind"}]
    dataset = tmp_path / "data" / "datasets"
    dataset.mkdir(parents=True)
    (dataset / "train.txt").write_text("train_1:smoke\n")
    args = SimpleNamespace(
        base_url="http://localhost/v1",
        model="checkpoint",
        checkpoint=tmp_path / "checkpoint",
        output=tmp_path,
        workers=24,
        stage="pilot",
        weights="weights",
    )
    calls = []
    workers = []

    def get(session, url, **kwargs):
        card = {"id": args.model, "root": str(args.checkpoint), "max_model_len": 131072}
        data = {"data": [card]} if url.endswith("/models") else {"version": "test"}
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: data)

    def evaluate(task_args, key, smoke=False):
        calls.append((key, smoke, task_args.generation_seed))
        return key, 0 if smoke else int(int(key.split("_")[-1]) % 2 == 0)

    def executor(max_workers, mp_context):
        workers.append(max_workers)
        return ThreadPoolExecutor(max_workers=max_workers)

    monkeypatch.setattr(run_app_react.requests.Session, "get", get)
    monkeypatch.setattr(run_app_react, "prepare", lambda: (dev, blind))
    monkeypatch.setattr(run_app_react, "STORE", tmp_path)
    monkeypatch.setattr(run_app_react, "prepare_prompt", lambda: tmp_path / "prompt.txt")
    monkeypatch.setattr(run_app_react, "checksum", lambda _: run_app_react.PROMPT_SHA256)
    monkeypatch.setattr(run_app_react, "checkpoint_context", lambda _: 131072)
    monkeypatch.setattr(run_app_react, "evaluate_task", evaluate)
    monkeypatch.setattr(run_app_react, "ProcessPoolExecutor", executor)
    return SimpleNamespace(module=run_app_react, args=args, dev=dev, calls=calls, workers=workers)


def test_appworld_explicit_subset_persists_identity_and_scores(tmp_path, appworld_run):
    fixture = appworld_run
    selected = [row["id"] for row in fixture.dev[1:25]]
    fixture.module.run(fixture.args, seed=43, task_ids=selected)
    manifest = json.loads((tmp_path / "protocol.json").read_bytes())
    assert manifest["ids"] == selected
    assert manifest["workers"] == 16
    assert manifest["seed"] == 43
    assert fixture.workers == [16]
    assert fixture.calls[0] == ("train_1", True, 42)
    assert set(fixture.calls[1:]) == {(key, False, 43) for key in selected}
    result = json.loads((tmp_path / "scores.json").read_bytes())
    assert result["metrics"] == {"tgc": 0.5}
    assert set(result["scores"]) == set(selected)
    assert not (tmp_path / "pilot-scores.json").exists()

    fixture.module.run(fixture.args, seed=43, task_ids=selected)
    assert fixture.workers == [16, 16]
    with pytest.raises(ValueError, match="Protocol changed"):
        fixture.module.run(fixture.args, seed=43, task_ids=selected[1:])
    assert fixture.workers == [16, 16]


def test_appworld_invalid_subset_fails_before_scoring(appworld_run):
    fixture = appworld_run
    key = fixture.dev[0]["id"]
    for selected in ([], [key, key], ["blind_1"], key):
        with pytest.raises(ValueError, match="AppWorld dev task IDs|outside the dev panel"):
            fixture.module.run(fixture.args, task_ids=selected)
    assert not fixture.calls
    assert not fixture.workers


def test_appworld_default_pilot_and_full_match_original_panels(tmp_path, appworld_run):
    fixture = appworld_run
    fixture.args.workers = 16
    fixture.module.run(fixture.args)
    pilot = json.loads((tmp_path / "pilot-scores.json").read_bytes())
    assert set(pilot["scores"]) == set(fixture.module.pilot_ids(fixture.dev))

    fixture.args.stage = "full"
    fixture.module.run(fixture.args)
    full = json.loads((tmp_path / "scores.json").read_bytes())
    assert set(full["scores"]) == {row["id"] for row in fixture.dev}
    assert full["metrics"] == {"tgc": 0.5}
    assert fixture.workers == [4, 16]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
