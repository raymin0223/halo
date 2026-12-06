"""Exercise worker limits, previously sealed reports, and a retry after a native grader failure."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from competition.gemma12b import swe_grading
from competition.gemma12b.agents import swe


def test_worker_option_and_archive_identity(monkeypatch):
    monkeypatch.delenv(swe_grading.WORKERS_ENV, raising=False)
    assert swe_grading.grade_workers() == swe_grading.DEFAULT_WORKERS
    monkeypatch.setenv(swe_grading.WORKERS_ENV, "3")
    parser = argparse.ArgumentParser()
    swe_grading.add_grade_workers(parser)
    assert swe_grading.grade_workers(parser.parse_args([]).swe_grade_workers) == 3
    assert swe_grading.grade_workers(parser.parse_args(["--swe-grade-workers", "8"]).swe_grade_workers) == 8
    for bad in ("0", "eight", "49"):
        monkeypatch.setenv(swe_grading.WORKERS_ENV, bad)
        with pytest.raises(ValueError, match="1 to 48"):
            swe_grading.grade_workers()

    # Only these exact source revisions can reuse the recorded manifests.
    fresh = hashlib.sha256(Path(swe.__file__).read_bytes()).hexdigest()
    for old in (swe_grading.NATIVE_BEFORE, swe_grading.BM25_VERBATIM, "different"):
        expected = {"grader_sha256": fresh}
        swe_grading.preserve_grader(expected, {"grader_sha256": old}, "grader_sha256")
        assert expected["grader_sha256"] == (fresh if old == "different" else old)


def test_interrupted_native_regrade_retains_proof(tmp_path, monkeypatch):
    run_id = "example"
    good, bad = "complete", "pending"
    log = tmp_path / "logs/run_evaluation" / run_id / "gemma"
    for issue in (good, bad):
        (log / issue).mkdir(parents=True)
    report = {
        "resolved": True,
        "patch_successfully_applied": True,
        "tests_status": {k: {"success": ["unit"], "failure": []} for k in ("FAIL_TO_PASS", "PASS_TO_PASS")},
    }
    valid = log / good / "report.json"
    valid.write_text(json.dumps({good: report}))
    stale = log / bad / "run_instance.log"
    marker = "2026-12-03 00:00:00,000 - INFO - >>>>> Patch Apply Failed:\n"
    stale.write_text(marker)
    (log / bad / "report.json").write_text("[]")
    monkeypatch.setenv(swe_grading.WORKERS_ENV, "8")
    result = tmp_path / f"gemma.{run_id}.json"
    normal = {"empty_patch_ids": [], "unresolved_ids": [], "resolved_ids": [good]}
    archive = tmp_path / "incomplete-grading"

    def native(cmd, *, cwd, check):
        if "swebench.harness.run_evaluation" not in cmd:
            assert cwd == tmp_path and check
            return
        assert check
        assert cmd[cmd.index("--max_workers") + 1] == "8"
        assert cmd[cmd.index("--timeout") + 1] == "1800"
        assert not stale.exists() and valid.is_file()
        assert next(archive.rglob("run_instance.log")).read_text() == marker
        # The native command can exit zero with no current patch log when the Docker daemon fails.
        result.write_text(json.dumps({**normal, "error_ids": [bad]}))

    monkeypatch.setattr(swe.subprocess, "run", native)
    args = (tmp_path, {good, bad}, tmp_path / "p", tmp_path / "d", run_id)
    with pytest.raises(RuntimeError, match="Incomplete SWE-bench grading"):
        swe.grade_native(*args)
    assert not (tmp_path / "scores.json").exists()

    def finish(cmd, **kwargs):
        native(cmd, **kwargs)
        if "swebench.harness.run_evaluation" not in cmd:
            return
        assert cmd[cmd.index("--instance_ids") + 1 :] == [bad]
        (log / bad).mkdir()
        stale.write_text(marker)

    monkeypatch.setattr(swe.subprocess, "run", finish)
    swe.grade_native(*args)
    assert json.loads((tmp_path / "scores.json").read_text())["scores"] == {good: 1, bad: 0}
    attempts = [json.loads(s) for s in (tmp_path / "grading-attempts.jsonl").read_text().splitlines()]
    assert [a["max_workers"] for a in attempts] == [8, 8]


@pytest.mark.parametrize("low_result", ["pass", "timeout", "interrupted", "daemon_error"])
def test_one_targeted_native_timeout_retry(tmp_path, monkeypatch, low_result):
    run = "fixture"
    group = {"valid", "late", "empty", "rejected"}
    logs = tmp_path / "logs/run_evaluation" / run / "gemma"
    aggregate = tmp_path / f"gemma.{run}.json"
    calls = []
    exact = b"\n\nTimeout error: 1800 seconds exceeded."
    monkeypatch.setenv(swe_grading.WORKERS_ENV, "8")

    def native(cmd, *, cwd, check):
        assert check
        if "swebench.harness.run_evaluation" in cmd:
            calls.append(cmd)
            for key in group - {"empty"}:
                (logs / key).mkdir(exist_ok=True, parents=True)
            (logs / "rejected/run_instance.log").write_text(
                "2026-12-04 00:00:00,000 - INFO - >>>>> Patch Apply Failed:\n"
            )
            assert cmd[cmd.index("--timeout") + 1] == "1800"
            report = {
                "resolved": True,
                "patch_successfully_applied": True,
                "tests_status": {k: {"success": ["a"], "failure": []} for k in ("FAIL_TO_PASS", "PASS_TO_PASS")},
            }
            if len(calls) == 1:
                assert cwd == tmp_path and cmd[cmd.index("--max_workers") + 1] == "8"
                (logs / "valid/report.json").write_text(json.dumps({"valid": report}))
                (logs / "late/test_output.txt").write_bytes(b"log" + exact)
            else:
                assert (cwd / "logs").resolve() == (tmp_path / "logs").resolve()
                assert cmd[cmd.index("--instance_ids") + 1 :] == ["late"]
                assert cmd[cmd.index("--max_workers") + 1] == "1"
                assert not (logs / "late/test_output.txt").exists()
                if low_result == "pass" or len(calls) == 3:
                    (logs / "late/report.json").write_text(json.dumps({"late": report}))
                elif low_result == "timeout":
                    (logs / "late/test_output.txt").write_bytes(b"log" + exact)
                elif low_result == "interrupted":
                    raise subprocess.CalledProcessError(137, cmd)
        else:
            assert cwd == tmp_path and Path(cmd[1]).name == "swe_grading.py"
        fixed = (logs / "late/report.json").exists()
        aggregate.write_text(
            json.dumps(
                {
                    "error_ids": ["rejected"] + ([] if fixed else ["late"]),
                    "empty_patch_ids": ["empty"],
                    "unresolved_ids": [],
                    "resolved_ids": ["valid"] + (["late"] if fixed else []),
                }
            )
        )

    monkeypatch.setattr(swe.subprocess, "run", native)
    args = tmp_path, group, tmp_path / "pred", tmp_path / "data", run
    recoverable = low_result in {"daemon_error", "interrupted"}
    for i in range(2):  # The selected-eval launcher itself resumes an incomplete grading stage.
        if low_result == "pass" or (i and recoverable):
            swe.grade_native(*args)
            assert json.loads((tmp_path / "scores.json").read_bytes())["scores"] == {
                "valid": 1,
                "late": 1,
                "empty": 0,
                "rejected": 0,
            }
        else:
            expected = subprocess.CalledProcessError if low_result == "interrupted" else RuntimeError
            with pytest.raises(expected):
                swe.grade_native(*args)
            assert not (tmp_path / "scores.json").exists()
    assert len(calls) == (3 if recoverable else 2)
    attempts = [json.loads(line) for line in (tmp_path / "grading-attempts.jsonl").read_text().splitlines()]
    assert [(r["max_workers"], r["phase"]) for r in attempts] == [(8, "initial")] + [(1, "timeout_retry")] * (
        len(calls) - 1
    )
    assert attempts[-1]["instance_ids"] == ["late"]
    assert not swe.native_timeout(logs / "valid/report.json")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
