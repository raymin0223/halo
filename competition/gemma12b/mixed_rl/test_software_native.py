"""Regression checks for overlapping SWE-smith pytest file lists."""

from competition.gemma12b.mixed_rl.software_native import unique_pytest_files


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
    from competition.gemma12b.mixed_rl import software_evidence
    from competition.gemma12b.mixed_rl.software_reward import digest

    receipt = {
        "plugin_sha256": digest(software_evidence.PLUGIN.read_bytes()),
        "spec_sha256": "fixture",
        "exitstatus": 1,
        "call_failures": {"required_sql": "UnboundLocalError", "offline_db": "ConnectionError"},
    }
    assert software_evidence.failures(receipt, "fixture") == {"required_sql"}
