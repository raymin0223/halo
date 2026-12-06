"""Exercise selected-evaluation dependencies and GPU lease lifetime with real CPU subprocesses."""

import importlib
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

RECIPE = Path(__file__).resolve().parents[3] / "competition/gemma12b"
STUB = """
import json, os, sys, time
from pathlib import Path
root, stage, expected_device, waits, outputs, code = json.loads(sys.argv[1])
root = Path(root)
assert os.environ["CUDA_VISIBLE_DEVICES"] == expected_device
(root / (stage + ".started")).touch()
for required in waits:
    deadline = time.monotonic() + 5
    while not (root / required).is_file():
        assert time.monotonic() < deadline, required
        time.sleep(.01)
for path in outputs:
    (root / path).touch()
sys.exit(code)
"""


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(RECIPE))
    return importlib.import_module("run_selected_evals")


def cmd(root, stage, *, gpu=False, waits=(), outputs=(), code=0):
    return [sys.executable, "-c", STUB, json.dumps([str(root), stage, "fake" if gpu else "", waits, outputs, code])]


def lease(root):
    @contextmanager
    def serving():
        (root / "servers.ready").touch()
        try:
            yield
        finally:
            (root / "servers.released").touch()

    return serving


def test_grading_overlaps_generation_and_releases_lease(tmp_path, runner):
    jobs = {
        "swe": cmd(tmp_path, "swe", gpu=True, outputs=["predictions"]),
        "app": cmd(tmp_path, "app", gpu=True, outputs=["app.scores"]),
        # This worker cannot finish unless both CPU streams start before generation ends.
        "panel": cmd(tmp_path, "panel", gpu=True, waits=["swe-named.started", "app-verify.started"]),
    }
    grades = {
        "swe-grade": (
            "swe",
            (tmp_path / "predictions").is_file,
            cmd(tmp_path, "swe-grade", waits=["app-verify.started"], outputs=["swe.scores"]),
        ),
        "app-verify": (
            "app",
            (tmp_path / "app.scores").is_file,
            cmd(tmp_path, "app-verify", waits=["servers.released"]),
        ),
        "swe-named": (
            "swe-grade",
            (tmp_path / "swe.scores").is_file,
            cmd(tmp_path, "swe-named", waits=["servers.released"]),
        ),
    }
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "fake"}
    state = {}
    assert runner.run_jobs(jobs, grades, lease(tmp_path), tmp_path, env, state, poll_seconds=0.01) == []
    assert (tmp_path / "servers.released").is_file()
    assert all(r[-1]["exit_code"] == 0 for r in state.values())
    assert json.loads((tmp_path / "stages.json").read_bytes()) == state


@pytest.mark.parametrize("exit_code", [0, 7])
def test_incomplete_seal_blocks_only_dependents_and_resumes(tmp_path, runner, exit_code):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "fake"}
    grades = {
        "swe-grade": ("swe", (tmp_path / "predictions").is_file, cmd(tmp_path, "swe-grade", outputs=["scores"])),
        "swe-named": ("swe-grade", (tmp_path / "scores").is_file, cmd(tmp_path, "swe-named")),
        "app-verify": ("app", (tmp_path / "app.scores").is_file, cmd(tmp_path, "app-verify")),
    }
    jobs = {
        "swe": cmd(tmp_path, "swe", gpu=True, code=exit_code),  # No sealed prediction file.
        "app": cmd(tmp_path, "app", gpu=True, outputs=["app.scores"]),
    }
    failed = runner.run_jobs(jobs, grades, lease(tmp_path), tmp_path, env, {}, poll_seconds=0.01)
    assert set(failed) == ({"swe"} if exit_code else set()) | {"swe-grade", "swe-named"}
    state = json.loads((tmp_path / "stages.json").read_bytes())
    assert state["app-verify"][-1]["exit_code"] == 0 and "pid" not in state["swe-grade"][-1]
    # A previous process can seal its original predictions before resume. No model stage or GPU lease is needed.
    (tmp_path / "predictions").touch()
    assert (
        runner.run_jobs(
            {}, grades, lambda: pytest.fail("Unexpected GPU acquisition"), tmp_path, env, state, poll_seconds=0.01
        )
        == []
    )
    assert len(state["swe"]) == len(state["app"]) == 1
    assert state["swe-grade"][-1]["exit_code"] == state["swe-named"][-1]["exit_code"] == 0


def test_interrupt_kills_child_process_group_and_journals_attempt(tmp_path, runner, monkeypatch):
    original_sleep = time.sleep

    def interrupt(_):
        monkeypatch.setattr(time, "sleep", original_sleep)
        raise KeyboardInterrupt

    monkeypatch.setattr(time, "sleep", interrupt)
    jobs = {"panel": [sys.executable, "-c", "import time; time.sleep(60)"]}
    with pytest.raises(KeyboardInterrupt):
        runner.run_jobs(jobs, {}, lease(tmp_path), tmp_path, os.environ, {})
    row = json.loads((tmp_path / "stages.json").read_bytes())["panel"][0]
    assert row["interrupted"] and row["exit_code"] < 0
    assert (tmp_path / "servers.released").is_file()
    with pytest.raises(ProcessLookupError):
        os.kill(row["pid"], 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
