"""Regression checks for overlapping SWE-smith pytest file lists."""

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import pytest

from competition.gemma12b.mixed_rl import software_evidence, software_offline_data, software_reward
from competition.gemma12b.mixed_rl.software_limits import MODIN_PATCH_CPUS_SETUP
from competition.gemma12b.mixed_rl.software_native import (
    dvc_celery_test_command,
    go_reset_control_command,
    pydantic_test_command,
    smith_python_path,
    unique_pytest_files,
)
from competition.gemma12b.mixed_rl.software_reward import (
    ARROW_NATIVE_ORDER_CASE,
    TENACITY_NATIVE_ORDER_CASE,
    digest,
    smith_gate_spec,
)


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


def test_pydantic_reuses_only_the_matching_locked_environment():
    prefix = "/root/.local/bin/uv run pytest --disable-warnings --color=no --tb=no --verbose"
    original = prefix + " tests/test_types.py"
    command, paths = pydantic_test_command(lambda *_a, **_kw: (original, ["tests/test_types.py"]), prefix, {})
    assert paths == ["tests/test_types.py"]
    assert "| sha256sum --check --status; then" in command
    assert "/testbed/.venv/bin/python -c" in command
    assert command.endswith(f"else\n  {original}\nfi")
    assert original.replace("uv run ", "uv run --no-sync --offline ") in command
    subprocess.run(["bash", "-n"], input=command, text=True, check=True)


def test_dvc_trace_keeps_the_original_bound_command():
    prefix = "pytest --verbose --tb=no"
    profile = SimpleNamespace(get_test_cmd=lambda *_a, **_kw: (prefix + " test_queue.py", ["test_queue.py"]))
    profile.get_test_cmd = partial(dvc_celery_test_command, profile.get_test_cmd, prefix)
    assert profile.get_test_cmd({}) == ("pytest --verbose --tb=long test_queue.py", ["test_queue.py"])


def test_dvc_cli_imports_stdlib_copy_from_a_temp_repo(tmp_path):
    workspace = tmp_path / "dvc-repo"
    workspace.mkdir()
    (workspace / "copy.py").write_text("raise RuntimeError('DVC test script imported as stdlib')\n")
    cli = tmp_path / "command.py"
    cli.write_text("import logging.handlers\n")
    python_path = smith_python_path(["/opt"], ":/vendor:", software_reward.DVC_CELERY_SETUP)
    assert python_path == "/opt:/vendor"
    subprocess.run(
        [sys.executable, "-S", str(cli)],
        cwd=workspace,
        env={**os.environ, "PYTHONPATH": python_path},
        check=True,
    )


def test_monai_bootstrap_stages_only_the_missing_pinned_wheels(tmp_path, monkeypatch):
    directory = tmp_path / "smith-fixtures/monai"
    image, image_digest = software_offline_data.SMITH_MONAI_PYTEST_IMAGE
    binding = {"public_image": image, "image_id": image_digest, "upstream_repo": "Project-MONAI/MONAI"}
    expected = software_offline_data.smith_wheels(directory, binding)
    assert [path.name for path, _, _, _ in expected] == [
        "pytest-8.3.4-py3-none-any.whl",
        "iniconfig-2.0.0-py3-none-any.whl",
        "pluggy-1.5.0-py3-none-any.whl",
    ]
    assert not software_offline_data.smith_wheels(directory, {**binding, "image_id": "other"})
    payloads = {url: path.name.encode() for path, _, url, _ in expected}
    staged = tuple((path, field, url, digest(payloads[url])) for path, field, url, _ in expected)
    monkeypatch.setattr(software_offline_data, "smith_wheels", lambda *_: staged)
    downloads = []

    @contextmanager
    def fetch(url, *, timeout):
        assert timeout > 0
        downloads.append(url)
        yield SimpleNamespace(raise_for_status=lambda: None, content=payloads[url])

    monkeypatch.setattr(software_offline_data.requests, "get", fetch)
    software_offline_data.prepare(directory, binding)
    software_offline_data.prepare(directory, binding)
    assert downloads == list(payloads)
    for path, field, url, checksum in staged:
        assert binding[field] == checksum
        assert path.read_bytes() == payloads[url]


def test_native_call_evidence_for_uninitialized_local():
    receipt = {
        "plugin_sha256": digest(software_evidence.PLUGIN.read_bytes()),
        "spec_sha256": "fixture",
        "exitstatus": 1,
        "call_failures": {"required_sql": "UnboundLocalError", "offline_db": "ConnectionError"},
    }
    assert software_evidence.failures(receipt, "fixture") == {"required_sql"}


def test_name_error_requires_a_typed_call_phase_witness():
    receipt = {
        "plugin_sha256": software_evidence.CURRENT_PLUGIN_SHA256,
        "spec_sha256": "fixture",
        "exitstatus": 1,
        "call_failures": {"missing_local_name": "NameError", "type_unknown": "NameError"},
        "local_error_types": {"missing_local_name": "builtins.NameError"},
    }
    assert software_evidence.failures(receipt, "fixture") == {"missing_local_name"}
    assert software_evidence.failures({**receipt, "exitstatus": 2}, "fixture") == set()
    assert software_evidence.failures({**receipt, "plugin_sha256": "unknown"}, "fixture") == set()


def test_go_evidence_requires_completed_consistent_test_outcomes():
    output = """
=== RUN   TestPass
--- PASS: TestPass (0.00s)
=== RUN   TestFail
--- FAIL: TestFail (0.01s)
=== RUN   TestDuplicate
--- PASS: TestDuplicate (0.00s)
=== RUN   TestDuplicate
--- FAIL: TestDuplicate (0.00s)
=== RUN   TestInterrupted
--- FAIL: TestNeverStarted (0.00s)
"""
    required = {"TestPass", "TestFail", "TestDuplicate", "TestInterrupted", "TestNeverStarted"}
    assert software_evidence.go_test_outcomes(output, required) == {"TestPass": "PASS", "TestFail": "FAIL"}


@pytest.mark.parametrize("case", [TENACITY_NATIVE_ORDER_CASE, ARROW_NATIVE_ORDER_CASE])
def test_order_dependent_cases_use_native_order_only_for_pinned_fixtures(case):
    iid, commit = case
    row = {"FAIL_TO_PASS": ["bug"], "PASS_TO_PASS": ["regression"]}
    pin = {"instance_id": iid, "base_commit": commit}
    assert json.loads(smith_gate_spec(row, pin)) == {
        "fail_to_pass": ["bug"],
        "pass_to_pass": ["regression"],
        "order_verified": False,
    }
    assert json.loads(smith_gate_spec(row, {**pin, "base_commit": "different"}))["order_verified"] is True


@pytest.mark.parametrize("changed", [None, "instance_id", "base_commit", "fixture_sha256", "image_id"])
def test_autograd_numpy_dispatch_is_bound_to_the_exact_fixture(monkeypatch, changed):
    pin = dict(
        zip(
            ("instance_id", "base_commit", "fixture_sha256", "image_id"),
            software_reward.AUTOGRAD_AVX2_CASE,
            strict=True,
        )
    )
    if changed is not None:
        pin[changed] = "different"
    row = {"instance_id": pin["instance_id"], "FAIL_TO_PASS": ["bug"], "PASS_TO_PASS": ["regression"]}
    monkeypatch.setattr(software_reward, "staged", lambda _: (row, pin))
    monkeypatch.setattr(software_reward, "legacy_binding", dict)
    monkeypatch.setattr(software_reward, "fixture", lambda: (None, {"loaded_daemon_image_id": "default"}, None))

    native_row, binding = software_reward.native_inputs(pin["instance_id"])

    assert native_row == row
    assert binding["gate_spec_sha256"] == digest(smith_gate_spec(row, pin))
    assert json.loads(smith_gate_spec(row, pin)).get("observe_autograd_xdist", False) == (changed is None)
    assert binding.get("numpy_disable_cpu_features") == ("AVX2" if changed is None else None)


@pytest.mark.parametrize("changed", [None, "public_image", "image_id"])
@pytest.mark.parametrize(
    ("image_pin", "runtime_setup"),
    [
        (software_reward.MODIN_RAY_IMAGE, MODIN_PATCH_CPUS_SETUP),
        (software_reward.PYDANTIC_UV_IMAGE, software_reward.PYDANTIC_UV_SETUP),
    ],
)
def test_runtime_setup_binds_the_exact_smith_image(monkeypatch, changed, image_pin, runtime_setup):
    image, image_digest = image_pin
    pin = {"public_image": image, "image_id": image_digest, "fixture_sha256": "fixture"}
    if changed is not None:
        pin[changed] = "different"
    row = {"FAIL_TO_PASS": ["bug"], "PASS_TO_PASS": ["regression"]}
    monkeypatch.setattr(software_reward, "staged", lambda _: (row, pin))
    monkeypatch.setattr(software_reward, "legacy_binding", dict)
    monkeypatch.setattr(software_reward, "fixture", lambda: (None, {"loaded_daemon_image_id": "default"}, None))

    native_row, binding = software_reward.native_inputs("smith-case")

    assert native_row == row
    assert binding["gate_spec_sha256"] == digest(smith_gate_spec(row, pin))
    assert binding.get("runtime_setup") == (runtime_setup if changed is None else None)


def test_go_reset_control_runs_the_required_test_and_the_full_suite():
    command, paths = go_reset_control_command(lambda *_a, **_kw: ("go test -v ./...", ["queue"]), {})
    assert "go test -v -run '^TestReset$' ./queue;" in command
    assert command.endswith("; go test -v ./...")
    assert paths == ["queue"]


def test_go_adjudication_requires_stock_test_outcomes_and_native_report(monkeypatch):
    row = {"FAIL_TO_PASS": ["TestBug"], "PASS_TO_PASS": ["TestExisting"]}
    pin = {"dataset_revision": "smith"}
    monkeypatch.setattr(software_reward, "native_inputs", lambda _: (row, pin))
    task = {"id": "go-case", "source": "swe_smith", "env": pin}
    patch_hash = digest(b"")
    native = {
        "patch_exists": True,
        "resolved": False,
        "tests_status": {
            "FAIL_TO_PASS": {"failure": ["TestBug"], "success": []},
            "PASS_TO_PASS": {"failure": [], "success": ["TestExisting"]},
        },
    }
    report = {
        "patch_sha256": patch_hash,
        "binding": pin,
        "status": "completed",
        "native": native,
        "gate": {},
        "go_tests": {"TestBug": "FAIL", "TestExisting": "PASS"},
    }
    evidence = {"patch": "", "patch_sha256": patch_hash, "report": report}
    assert software_reward.adjudicate(task, evidence) == 0.0
    del report["go_tests"]["TestExisting"]
    with pytest.raises(ValueError, match="No explicit required Go test failure"):
        software_reward.adjudicate(task, evidence)
    native["resolved"] = True
    native["tests_status"]["FAIL_TO_PASS"] = {"success": ["TestBug"], "failure": []}
    with pytest.raises(ValueError, match="Incomplete successful"):
        software_reward.adjudicate(task, evidence)
    report["go_tests"] = {"TestBug": "PASS", "TestExisting": "PASS"}
    assert software_reward.adjudicate(task, evidence) == 1.0

    task["id"], pin["base_commit"] = software_reward.RISTRETTO_TREE_CASE
    row["FAIL_TO_PASS"] = ["TestTree"]
    native["resolved"] = False
    native["tests_status"]["FAIL_TO_PASS"] = {"failure": ["TestTree"], "success": []}
    report["go_tests"] = {"TestTree": "FAIL"}
    assert software_reward.adjudicate(task, evidence) == 0.0
    report["go_tests"] = {}
    with pytest.raises(ValueError, match="No explicit required Go test failure"):
        software_reward.adjudicate(task, evidence)

    task["id"], pin["base_commit"] = software_reward.BIGCACHE_RESET_CASE
    row["FAIL_TO_PASS"] = ["TestReset"]
    native["tests_status"]["FAIL_TO_PASS"] = {"failure": ["TestReset"], "success": []}
    report["go_tests"] = {"TestReset": "FAIL"}
    with pytest.raises(ValueError, match="No explicit required Go test failure"):
        software_reward.adjudicate(task, evidence)
    report["isolated_go_failure"] = "TestReset"
    assert software_reward.adjudicate(task, evidence) == 0.0


def test_preserved_diagnostics_only_contain_logs_from_the_current_attempt(tmp_path):
    complete = tmp_path / "complete"
    interrupted = tmp_path / "interrupted"
    complete.mkdir()
    interrupted.mkdir()
    destination = tmp_path / "diagnostics"
    (complete / "test_output.txt").write_text("passed")
    (complete / "report.json").write_text("{}")
    software_evidence.preserve(complete, destination, {"status": "completed"})

    (interrupted / "run_instance.log").write_text("deadline reached before test output")
    software_evidence.preserve(interrupted, destination, {"status": "timeout"})
    assert sorted(p.name for p in destination.iterdir()) == ["native-receipt.json", "run_instance.log"]
    assert json.loads((destination / "native-receipt.json").read_text()) == {"status": "timeout"}
    assert (destination / "run_instance.log").read_text() == "deadline reached before test output"


def test_case_deadline_preserves_only_bound_native_diagnostics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "native"
    folder.mkdir()
    destination = tmp_path / "logs-model-patch"
    binding = {"dataset_revision": "fixture"}
    patch = b"model patch"
    limits = {"status": "deadline", "whole_case_timeout_seconds": 300, "source_test_script_timeout_seconds": 240}
    marker = tmp_path / "run-limits.json"

    (folder / "eval.sh").touch()
    marker.write_text(json.dumps(limits))
    software_evidence.preserve_case_deadline("run", folder, destination, binding, patch)
    assert not destination.exists()

    marker.write_text(json.dumps({**limits, "actual_container_limits": [{"NanoCpus": 2_000_000_000}]}))
    software_evidence.preserve_case_deadline("run", folder, destination, binding, patch)
    receipt = destination / "native-receipt.json"
    expected = {
        "status": "timeout",
        "source_timeout": 300,
        "deadline": "whole_case",
        "binding": binding,
        "patch_sha256": digest(patch),
    }
    assert json.loads(receipt.read_text()) == expected
    software_evidence.preserve_case_deadline("run", folder, destination, binding, patch, source_timed_out=True)
    assert json.loads(receipt.read_text()) == {**expected, "source_timeout": 240, "deadline": "source_test"}
    assert not (tmp_path / "model-patch.json").exists()


def test_cached_control_requires_evidence_within_the_common_test_limit(tmp_path):
    log = tmp_path / "run_instance.log"
    assert not software_evidence.completed_within_test_limit({}, log)
    assert not software_evidence.completed_within_test_limit({"source_timeout": 290}, log)
    assert software_evidence.completed_within_test_limit({"source_timeout": 240}, log)
    log.write_text("2026-12-05 - INFO - Test runtime: 240.01 seconds\n")
    assert not software_evidence.completed_within_test_limit({"source_timeout": 240}, log)
    log.write_text("2026-12-05 - INFO - Test runtime: 239.99 seconds\n")
    assert software_evidence.completed_within_test_limit({"source_timeout": 290}, log)
