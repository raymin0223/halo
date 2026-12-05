"""Verify that a bound SWE deadline is inconclusive for exactly its original round."""

import json
from pathlib import Path

import pytest

from competition.gemma12b.mixed_rl import patches
from competition.gemma12b.mixed_rl.pool import digest

TASK = {"id": "issue", "source": "swe_smith", "env": {"dataset_revision": "revision"}}


def setup_fixture(tmp_path, monkeypatch):
    pin = {"dataset_revision": "revision", "fixture_sha256": "fixture"}
    monkeypatch.setattr(patches, "BASE", tmp_path)
    monkeypatch.setattr(patches, "native_inputs", lambda _: ({}, pin))
    monkeypatch.setattr(patches, "grade", lambda _, record: record["raw"])
    return pin


def timed_out(receipt, patch, pin):
    logs = receipt.with_name(f"logs-{receipt.stem}")
    logs.mkdir()
    (logs / "native-receipt.json").write_text(
        json.dumps(
            {"status": "timeout", "source_timeout": 240, "binding": pin, "patch_sha256": digest(patch.encode())}
        )
    )


def test_native_timeout_skips_the_final_retry_and_can_be_graded_in_future_rounds(tmp_path, monkeypatch):
    pin = setup_fixture(tmp_path, monkeypatch)
    batches = []

    def run(uid, spec, timeout, *, guest_socket):
        entries = [json.loads(line) for line in spec.read_text().splitlines()]
        diffs = [Path(entry["patch"]).read_text() for entry in entries]
        batches.append(diffs)
        for entry, diff in zip(entries, diffs, strict=True):
            receipt = Path(entry["receipt"])
            if diff == "slow" and len(batches) == 1:
                timed_out(receipt, diff, pin)
            else:
                receipt.write_text(json.dumps({"patch": diff, "raw": int(diff == "fast")}))
        return int(len(batches) == 1)

    monkeypatch.setattr(patches, "run_worker", run)
    first = tmp_path / "round-1"
    with pytest.raises(patches.SWETestTimeout, match=r"source_test deadline \(240 s\)"):
        patches.grade_patches(TASK, ["slow", "fast"], guest_socket="warm", round_folder=first)
    assert len(list((first / "swe-timeouts").glob("*.json"))) == 1
    with pytest.raises(patches.SWETestTimeout):
        patches.grade_patches(TASK, ["slow", "fast"], round_folder=first)
    assert batches == [["slow", "fast"]]
    assert patches.grade_patches(TASK, ["slow", "fast"], round_folder=tmp_path / "round-2") == [0, 1]
    assert batches == [["slow", "fast"], ["slow"]]


@pytest.mark.parametrize("binding, patch", [({"dataset_revision": "other"}, "slow"), (None, "another patch")])
def test_unbound_timeout_can_still_retry(tmp_path, monkeypatch, binding, patch):
    pin = setup_fixture(tmp_path, monkeypatch)
    calls = []

    def run(uid, spec, timeout, *, guest_socket):
        calls.append(True)
        receipt = Path(json.loads(spec.read_text())["receipt"])
        timed_out(receipt, patch, pin if binding is None else binding)
        return 1

    monkeypatch.setattr(patches, "run_worker", run)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Native SWE batch incomplete"):
            patches.grade_patches(TASK, ["slow"], round_folder=tmp_path / "round")
    assert len(calls) == 2
    assert not (tmp_path / "round/swe-timeouts").exists()
