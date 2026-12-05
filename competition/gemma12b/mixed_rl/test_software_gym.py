"""Check controlled changes to native SWE-Gym evaluation."""

import pytest

from competition.gemma12b.mixed_rl import software_evidence, software_gym
from competition.gemma12b.mixed_rl.software_gym import reuse_pandas_extensions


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
