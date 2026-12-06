"""Check the Verified worker queue against historical execution timings."""

import importlib
import json
from pathlib import Path

import pytest


def test_dispatch_by_runtime_preserves_records_and_uses_repository_fallback(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "competition/gemma12b"))
    order = importlib.import_module("swe_verified_order").ordered_dataset
    dataset = tmp_path / "grading-data.jsonl"
    rows = [
        {"repo": "a", "instance_id": "fast"},
        {"repo": "a", "instance_id": "unknown"},
        {"repo": "a", "instance_id": "slow"},
        {"repo": "b", "instance_id": "middle"},
    ]
    original = "\n".join(json.dumps(row) for row in rows).encode()
    dataset.write_bytes(original)
    logs = tmp_path / "logs"
    assert order(dataset, logs) == dataset
    for name, seconds in (("fast", "9.22"), ("slow", "1_108.87"), ("middle", "12.06")):
        directory = logs / name
        directory.mkdir(parents=True)
        (directory / "run_instance.log").write_text(f"2026-12-01 - INFO - Test runtime: {seconds} seconds\n")
    queued = order(dataset, logs)
    assert dataset.read_bytes() == original
    assert [json.loads(row) for row in queued.read_bytes().splitlines()] == [rows[i] for i in (2, 1, 3, 0)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
