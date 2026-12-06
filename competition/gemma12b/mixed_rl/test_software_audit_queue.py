"""Verify the ordered queue exports and the evidence used for timeout exclusions."""

import csv
import json
from types import SimpleNamespace

import pytest

from competition.gemma12b.mixed_rl import software_audit_queue as audit


def test_export_adds_verified_results_and_preserves_pending_order(tmp_path, monkeypatch):
    queue = tmp_path / "queue"
    results = queue / "results"
    results.mkdir(parents=True)
    entries = [
        {"id": uid, "source": "swe_smith", "difficulty": level, "screen_pass": keep}
        for uid, level, keep in (
            ("new", "easy", True),
            ("retry_later", "easy", True),
            ("ready_next", "medium", True),
            ("timeout", "hard", True),
            ("screened", "hard", False),
        )
    ]
    (queue / "queue.jsonl").write_bytes(b"".join(audit.pool.canonical(row) + b"\n" for row in entries))
    (queue / "verified-swe-ids.txt").write_text("old\n")
    (queue / "data-preparation.json").write_text(json.dumps({"ready_e4b_release": "previous"}))
    (tmp_path / "catalog.json").write_text(json.dumps({"release": "active"}))
    for uid, status in (("new", "passed"), ("retry_later", "environment_error"), ("timeout", "gold_timeout")):
        (results / f"{uid}.json").write_text(
            json.dumps(
                {
                    "id": uid,
                    "status": status,
                    "controls_verified": status == "passed",
                    "pool_excluded": uid == "timeout",
                    "log": f"logs/{uid}.log",
                }
            )
        )
    active = [{"id": row["id"], "domain": "software"} for row in entries if row["id"] != "timeout"]
    active.append({"id": "old", "domain": "software"})
    verified = [row for row in active if row["id"] in {"old", "new"}]
    monkeypatch.setattr(audit.pool, "BASE", tmp_path)
    monkeypatch.setattr(audit.pool, "catalog", lambda key=None: ("active", active) if key is None else (key, verified))
    monkeypatch.setattr(audit.oprd100, "verified_e4b_release", lambda: "ready")

    audit.export(queue)

    assert (queue / "verified-swe-ids.txt").read_text().splitlines() == ["new", "old"]
    with (queue / "pending-swe-priority.tsv").open(newline="") as stream:
        assert [row["instance_id"] for row in csv.DictReader(stream, delimiter="\t")] == ["ready_next", "screened"]
    with (queue / "audit-errors.tsv").open(newline="") as stream:
        assert [row["instance_id"] for row in csv.DictReader(stream, delimiter="\t")] == ["retry_later"]
    summary = json.loads((queue / "data-preparation.json").read_bytes())
    assert summary["ready_e4b_release"] == "ready"
    assert summary["verified_swe"] == summary["remaining"] == 2
    assert summary["screen_filtered"] == 1
    summary.update(ready_e4b_release="previous", verified_ids_sha256=audit.pool.digest(b"old\n"))
    (queue / "data-preparation.json").write_bytes(audit.pool.canonical(summary))
    audit.export(queue)
    assert audit.read(queue / "data-preparation.json")["ready_e4b_release"] == "ready"
    monkeypatch.setattr(audit.oprd100, "verified_e4b_release", lambda: "refreshed")
    audit.export(queue, refresh=True)
    assert audit.read(queue / "data-preparation.json")["ready_e4b_release"] == "refreshed"


@pytest.mark.parametrize(("deadline", "limit"), [("source_test", 240), ("whole_case", 300)])
def test_timeout_exclusion_requires_the_bound_deadline(tmp_path, monkeypatch, deadline, limit):
    monkeypatch.setattr(audit.pool, "ROOT", tmp_path)
    monkeypatch.setattr(audit, "SWE", tmp_path / "software")
    asset = tmp_path / "asset"
    path = asset / "logs-negative/native-receipt.json"
    patch = audit.pool.digest(b"")
    pin = {"positive_diff_sha256": "gold", "dataset_revision": "revision", "fixture_sha256": "fixture"}
    raw = audit.pool.canonical(
        {
            "binding": pin,
            "patch_sha256": patch,
            "status": "timeout",
            "deadline": deadline,
            "source_timeout": limit,
            "guest_memory_gib": 8,
        }
    )
    audit.pool.atomic(path, raw)
    driver = SimpleNamespace(
        binding=lambda task: (pin, asset),
        software_reward=SimpleNamespace(control_directory=lambda asset: asset),
    )
    task = {"id": "case", "source": "swe_smith", "env": {"dataset_revision": "revision"}}
    observation = {
        "status": "timeout",
        "deadline": deadline,
        "limit_seconds": limit,
        "receipt": str(path.relative_to(tmp_path)),
        "receipt_sha256": audit.pool.digest(raw),
    }
    result = {"negative": observation}
    if deadline == "whole_case":
        assert audit.timeout_proof(driver, task, result) is None
        observation["test_seconds"] = 290
        path.with_name("run_instance.log").write_text("2026-12-06 - INFO - Test Runtime: 290 seconds\n")

    field, proof = audit.timeout_proof(driver, task, result)
    assert field == "excluded_swe_negative_timeouts"
    assert proof["deadline"] == deadline
    assert proof["timeout_seconds"] == limit
    assert proof["empty_patch_sha256"] == patch
    assert proof["grading_resources"]["guest_memory_gib"] == 8
    assert (tmp_path / proof["receipt"]).read_bytes() == raw
    observation["test_seconds"] = 290
    observation["deadline"] = "whole_case" if deadline == "source_test" else "source_test"
    with pytest.raises(ValueError, match="Native timeout evidence changed"):
        audit.timeout_proof(driver, task, result)


def test_recheck_preserves_failed_evidence_and_skips_finished_attempts(tmp_path, monkeypatch):
    monkeypatch.setattr(audit.pool, "ROOT", tmp_path)
    monkeypatch.setattr(audit, "SWE", tmp_path / "software")
    result_path = tmp_path / "results" / "case.json"
    receipt = tmp_path / "asset" / "native-receipt.json"
    audit.pool.atomic(receipt, b'{"status":"completed"}')
    audit.pool.atomic(receipt.with_name("test_output.txt"), b"original output")
    failed = {
        "id": "case",
        "attempt": 1,
        "status": "control_verification_error",
        "positive": {
            "receipt": str(receipt.relative_to(tmp_path)),
            "receipt_sha256": audit.pool.digest(receipt.read_bytes()),
        },
    }
    assert audit.pending_attempt(result_path, 1) == {}
    assert audit.pending_attempt(result_path, 2) is None
    audit.pool.atomic(result_path, audit.pool.canonical(failed))
    assert audit.pending_attempt(result_path, 1) is None
    assert audit.pending_attempt(result_path, 2) == failed
    audit.archive_attempt(tmp_path, failed)
    audit.pool.atomic(receipt, b'{"status":"timeout"}')
    archive = tmp_path / "repair-evidence" / "case" / "attempt-1"
    assert audit.read(archive / "result.json") == failed
    assert audit.read(archive / "positive" / receipt.name) == {"status": "completed"}
    assert (archive / "positive" / "test_output.txt").read_bytes() == b"original output"
    audit.pool.atomic(result_path, audit.pool.canonical({**failed, "attempt": 2}))
    assert audit.pending_attempt(result_path, 2) is None
    for outcome in ({"pool_excluded": True}, {"status": "excluded"}):
        audit.pool.atomic(result_path, audit.pool.canonical({**failed, **outcome}))
        assert audit.pending_attempt(result_path, 2) is None


def test_restarting_an_interrupted_attempt_preserves_its_log(tmp_path):
    log = tmp_path / "case.attempt-1.log"
    log.write_text("partial output from before the worker stopped")
    audit.archive_interrupted_log(log)
    log.write_text("new attempt output")

    (archived,) = tmp_path.glob("case.attempt-1.interrupted-*.log")
    assert archived.read_text() == "partial output from before the worker stopped"
    assert log.read_text() == "new attempt output"
