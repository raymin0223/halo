"""Check controlled changes to native SWE-Gym evaluation."""

import json

import pytest

from competition.gemma12b.mixed_rl import software_evidence, software_gym
from competition.gemma12b.mixed_rl.software_gym import reuse_pandas_extensions
from competition.gemma12b.mixed_rl.software_limits import GUEST_CPUS_ENV, PATCH_CPUS_ENV
from competition.gemma12b.mixed_rl.software_reward import grading_binding


def test_pure_python_and_compiled_patches():
    install = "python -m pip install -ve . --no-build-isolation -Ceditable-verbose=true"
    commands = [install, "pytest -rA"]
    row = {"repo": "pandas-dev/pandas", "base_commit": "c" * 40}

    def edit(path):
        return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-before\n+after\n".encode()

    rewritten = reuse_pandas_extensions(commands, row, edit("pandas/core/indexes/base.py"))
    assert rewritten == reuse_pandas_extensions(commands, row, b"")
    assert "git rev-parse HEAD" in rewritten[0] and install in rewritten[0] and rewritten[1] == commands[1]
    assert reuse_pandas_extensions(commands, row, edit("pandas/_libs/interval.pyx")) == commands
    assert reuse_pandas_extensions(commands, row, b"unparseable") == commands
    rename = b"diff --git a/old b/new\nsimilarity index 100%\nrename from old\nrename to pandas/core/new.py\n"
    assert reuse_pandas_extensions(commands, row, rename) == commands


def test_new_standalone_script_keeps_native_extensions():
    install = "python -m pip install -ve . --no-build-isolation -Ceditable-verbose=true"
    row = {"repo": "pandas-dev/pandas", "base_commit": "d" * 40}
    script = b"diff --git a/reproduce_issue.py b/reproduce_issue.py\nnew file mode 100644\n--- /dev/null\n+++ b/reproduce_issue.py\n@@ -0,0 +1 @@\n+x = 0\n"
    assert reuse_pandas_extensions([install], row, script) != [install]
    for excluded in (b"setup.py", b"conftest.py", b"pandas.py", b"sitecustomize.py"):
        assert reuse_pandas_extensions([install], row, script.replace(b"reproduce_issue.py", excluded)) == [install]
    assert reuse_pandas_extensions([install], row, script.replace(b"100644", b"120000")) == [install]


def test_mypy_internal_error_requires_the_specific_pytest_failure():
    output = """________________ testCannotCreateTypedDictWithDecoratedFunction ________________
data: /testbed/test-data/unit/check-typeddict.test:224:
SystemExit: 2
----------------------------- Captured stdout call -----------------------------
  File "/testbed/mypy/messages.py", line 2422, in find_type_overlaps
  File "/testbed/mypy/nodes.py", line 3178, in __getattribute__
AssertionError: fallback can't be filled out until semanal
----------------------------- Captured stderr call -----------------------------
main:5: error: INTERNAL ERROR -- Please try using mypy master on GitHub:
==================================== PASSES ====================================
"""
    assert software_gym.observed_mypy_internal_failure(output)
    assert not software_gym.observed_mypy_internal_failure(output.replace("SystemExit: 2", "SystemExit: 1"))
    assert not software_gym.observed_mypy_internal_failure(output.replace("/testbed/mypy/nodes.py", "/other/nodes.py"))
    assert not software_gym.observed_mypy_internal_failure(
        output.replace(
            "----------------------------- Captured stdout call", "_______ testUnrelated _______\nCaptured stdout call"
        )
    )


def test_mypy_system_exit_bound_to_fixture_and_native_observer(monkeypatch):
    iid, commit = software_gym.MYPY_TYPEDDICT_CASE
    node = software_gym.MYPY_TYPEDDICT_NODE
    row = {"instance_id": iid, "base_commit": commit, "FAIL_TO_PASS": [node], "PASS_TO_PASS": ["other_test"]}
    pin = {"dataset_revision": "gym"}
    task = {"id": iid, "source": "swe_gym", "env": {"dataset_revision": "gym"}}
    monkeypatch.setattr(software_gym, "source", lambda _: (row, pin))
    patch_hash = software_gym.digest(b"")
    observer = {
        "spec_sha256": software_gym.digest(software_gym.gate_spec(row)),
        "plugin_sha256": software_gym.digest(software_evidence.PLUGIN.read_bytes()),
        "exitstatus": 1,
        "call_failures": {node: "SystemExit"},
    }
    report = {
        "binding": pin,
        "patch_sha256": patch_hash,
        "status": "completed",
        "native": {
            "patch_successfully_applied": True,
            "resolved": False,
            "tests_status": {"FAIL_TO_PASS": {"failure": [node]}, "PASS_TO_PASS": {"failure": []}},
        },
        "assertion_failures": [],
        "actual_failures": observer,
        "mypy_typeddict_internal_failure": True,
    }
    evidence = {"patch": "", "patch_sha256": patch_hash, "report": report}
    assert software_gym.verdict(task, evidence) == 0.0
    for invalid in (
        {**report, "mypy_typeddict_internal_failure": False},
        {**report, "actual_failures": {**observer, "spec_sha256": "other"}},
        {**report, "actual_failures": {**observer, "plugin_sha256": "other"}},
        {**report, "actual_failures": {**observer, "call_failures": {"other_test": "SystemExit"}}},
    ):
        with pytest.raises(ValueError, match="No confirmed"):
            software_gym.verdict(task, {**evidence, "report": invalid})
    row["base_commit"] = "8" * 40
    with pytest.raises(ValueError, match="No confirmed"):
        software_gym.verdict(task, evidence)


def test_gym_syntax_failure_requires_changed_source_and_failed_official_collection(monkeypatch):
    node = "tests/test_upstream.py::test_expected"
    iid = "maintainer__package-1"
    row = {"instance_id": iid, "FAIL_TO_PASS": [node], "PASS_TO_PASS": []}
    pin = {"dataset_revision": "gym"}
    task = {"id": iid, "source": "swe_gym", "env": {"dataset_revision": "gym"}}
    monkeypatch.setattr(software_gym, "source", lambda _: (row, pin))
    old, new = "a" * 40, "b" * 40
    patch = (
        f"diff --git a/src/example.py b/src/example.py\nindex {old}..{new} 100644\n"
        "--- a/src/example.py\n+++ b/src/example.py\n@@ -1 +1 @@\n-x = 1\n+if :\n"
    )
    patch_hash = software_gym.digest(patch.encode())
    observer = {
        "spec_sha256": software_gym.digest(software_gym.gate_spec(row)),
        "plugin_sha256": software_evidence.CURRENT_PLUGIN_SHA256,
        "exitstatus": 2,
        "call_failures": {},
        "collection_syntax_errors": {
            "tests/test_upstream.py": {"source": "src/example.py", "blob": new, "kind": "SyntaxError"},
        },
    }
    report = {
        "binding": pin,
        "patch_sha256": patch_hash,
        "status": "completed",
        "native": {
            "patch_successfully_applied": True,
            "resolved": False,
            "tests_status": {"FAIL_TO_PASS": {"failure": [node]}, "PASS_TO_PASS": {"failure": []}},
        },
        "assertion_failures": [],
        "actual_failures": observer,
    }
    evidence = {"patch": patch, "patch_sha256": patch_hash, "report": report}
    assert software_gym.verdict(task, evidence) == 0.0
    for invalid in (
        {**observer, "exitstatus": 3},
        {**observer, "spec_sha256": "another fixture"},
        {**observer, "plugin_sha256": "untrusted"},
        {**observer, "collection_syntax_errors": {"test_extra.py": {"blob": new, "source": "src/example.py"}}},
        {
            **observer,
            "collection_syntax_errors": {
                "tests/test_upstream.py": {"blob": old, "source": "src/example.py", "kind": "SyntaxError"},
            },
        },
    ):
        bad = {**evidence, "report": {**report, "actual_failures": invalid}}
        with pytest.raises(ValueError, match="No confirmed"):
            software_gym.verdict(task, bad)


def test_gym_controls_keep_legacy_fixture_paths_and_bind_allocation(tmp_path, monkeypatch):
    iid = "maintainer__package-1"
    bug = "tests/test_bug.py::test_reported_bug"
    row = {"FAIL_TO_PASS": [bug], "PASS_TO_PASS": []}
    pin = {"dataset_revision": "gym", "positive_diff_sha256": software_gym.digest(b"gold")}
    task = {"id": iid, "source": "swe_gym", "env": {"dataset_revision": "gym"}}
    monkeypatch.setattr(software_gym, "source", lambda _: (row, pin))
    monkeypatch.setattr(software_gym, "directory", lambda _: tmp_path)
    (tmp_path / "positive.diff").write_text("gold")
    (tmp_path / "empty.diff").write_text("")

    def run_control(iid, path, output, *, calibrating):
        assert calibrating and path.parent == tmp_path
        patch = path.read_text()
        digest = software_gym.digest(patch.encode())
        evidence = {
            "patch": patch,
            "patch_sha256": digest,
            "report": {
                "binding": grading_binding(pin),
                "patch_sha256": digest,
                "status": "completed",
                "native": {
                    "patch_successfully_applied": True,
                    "resolved": bool(patch),
                    "tests_status": {
                        "FAIL_TO_PASS": {"success": [bug] if patch else [], "failure": [] if patch else [bug]},
                        "PASS_TO_PASS": {"success": [], "failure": []},
                    },
                },
                "assertion_failures": [] if patch else [bug],
            },
        }
        output.write_text(json.dumps(evidence))
        return software_gym.verdict(task, evidence)

    monkeypatch.setattr(software_gym, "run", run_control)
    monkeypatch.setenv(GUEST_CPUS_ENV, "4")
    monkeypatch.setenv(PATCH_CPUS_ENV, "2")
    software_gym.controls(iid)
    assert software_gym.has_controls(iid)
    legacy = (tmp_path / "positive.json").read_bytes()

    monkeypatch.setenv(PATCH_CPUS_ENV, "4")
    assert not software_gym.has_controls(iid)
    software_gym.controls(iid)
    assert software_gym.has_controls(iid)
    high = json.loads((tmp_path / "controls-4cpu/positive.json").read_bytes())
    assert high["report"]["binding"]["grading_resources"] == {"cpus": 4, "memory_gib": 8}
    assert software_gym.verdict(task, high) == 1.0
    with pytest.raises(ValueError, match="binding mismatch"):
        software_gym.verdict(task, json.loads(legacy))
    assert (tmp_path / "positive.json").read_bytes() == legacy

    monkeypatch.setenv(GUEST_CPUS_ENV, "8")
    assert not software_gym.has_controls(iid)
    software_gym.controls(iid)
    assert software_gym.has_controls(iid)
    larger = json.loads((tmp_path / "controls-4cpu-8vcpu/positive.json").read_bytes())
    assert larger["report"]["binding"]["grading_resources"] == {"cpus": 4, "memory_gib": 8, "guest_cpus": 8}
    assert software_gym.verdict(task, larger) == 1.0
    with pytest.raises(ValueError, match="binding mismatch"):
        software_gym.verdict(task, high)
