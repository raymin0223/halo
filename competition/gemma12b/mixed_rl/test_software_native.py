"""Regression checks for overlapping SWE-smith pytest file lists."""

import json

from competition.gemma12b.mixed_rl import software_evidence
from competition.gemma12b.mixed_rl.software_native import unique_pytest_files
from competition.gemma12b.mixed_rl.software_reward import digest


def test_shared_test_file_runs_once():
    prefix = "conda activate testbed; pytest --verbose"

    def native(row, f2p_only):
        files = ["test_shared.py", "test_bug.py"]
        if not f2p_only:
            files += ["test_shared.py", "test_existing.py"]
        return prefix + " " + " ".join(files), files

    command, paths = unique_pytest_files(native, prefix, {})
    assert paths == ["test_shared.py", "test_bug.py", "test_existing.py"]
    assert command == prefix + " test_shared.py test_bug.py test_existing.py"
    assert unique_pytest_files(native, prefix, {}, f2p_only=True) == native({}, True)


def test_custom_selector_is_preserved():
    prefix = "pytest -k"
    original = ('pytest -k "a or b"', ["a", "b"])
    assert unique_pytest_files(lambda *a, **kw: original, prefix, {}) == original


def test_native_call_evidence_for_uninitialized_local():
    receipt = {
        "plugin_sha256": digest(software_evidence.PLUGIN.read_bytes()),
        "spec_sha256": "fixture",
        "exitstatus": 1,
        "call_failures": {"required_sql": "UnboundLocalError", "offline_db": "ConnectionError"},
    }
    assert software_evidence.failures(receipt, "fixture") == {"required_sql"}


def test_case_deadline_preserves_only_bound_native_diagnostics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "native"
    folder.mkdir()
    destination = tmp_path / "logs-model-patch"
    binding = {"dataset_revision": "fixture"}
    patch = b"model patch"
    limits = {"status": "deadline", "whole_case_timeout_seconds": 300}
    marker = tmp_path / "run-limits.json"

    (folder / "eval.sh").touch()
    marker.write_text(json.dumps(limits))
    software_evidence.preserve_case_deadline("run", folder, destination, binding, patch)
    assert not destination.exists()

    marker.write_text(json.dumps({**limits, "actual_container_limits": [{"NanoCpus": 2_000_000_000}]}))
    software_evidence.preserve_case_deadline("run", folder, destination, binding, patch)
    assert json.loads((destination / "native-receipt.json").read_text()) == {
        "status": "timeout",
        "source_timeout": 300,
        "deadline": "whole_case",
        "binding": binding,
        "patch_sha256": digest(patch),
    }
    assert not (tmp_path / "model-patch.json").exists()
