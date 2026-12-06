"""Check that application-specific failures match the same node in both pinned controls."""

import copy
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from competition.gemma12b.mixed_rl import (
    prepare_round,
    software_evidence,
    software_gym,
    software_native,
    software_pytest_evidence,
    software_rollout,
)
from competition.gemma12b.mixed_rl import software_reward as rewards
from competition.gemma12b.mixed_rl.prepare_round import control_disposition
from competition.gemma12b.mixed_rl.software_limits import GUEST_CPUS_ENV, NATIVE_TEST_SECONDS, PATCH_CPUS_ENV
from competition.gemma12b.mixed_rl.software_pytest_evidence import RequiredFailures


def _bound_controls(tmp_path, monkeypatch, node, baseline_error, *, base_commit=None):
    pin = {"positive_diff_sha256": rewards.digest(b"gold"), "gate_spec_sha256": "spec"}
    if base_commit is not None:
        pin["base_commit"] = base_commit
    plugin = rewards.digest(software_evidence.PLUGIN.read_bytes())
    neg = {
        "status": "completed",
        "binding": pin,
        "patch_sha256": rewards.digest(b""),
        "gate": {"spec_sha256": "spec"},
        "native": {"resolved": False, "tests_status": {"FAIL_TO_PASS": {"failure": [node]}}},
        "actual_failures": {
            "spec_sha256": "spec",
            "plugin_sha256": plugin,
            "exitstatus": 1,
            "call_failures": {node: baseline_error.rsplit(".", 1)[-1]},
            "local_error_types": {node: baseline_error},
        },
    }
    gold = {
        "status": "completed",
        "binding": pin,
        "patch_sha256": pin["positive_diff_sha256"],
        "gate": {
            "spec_sha256": "spec",
            "observed": {node: dict.fromkeys(("setup", "call", "teardown"), "passed")},
        },
        "native": {"resolved": True, "tests_status": {"FAIL_TO_PASS": {"success": [node]}}},
    }
    for tag, record in (("positive", gold), ("negative", neg)):
        folder = tmp_path / ("logs-" + tag)
        folder.mkdir()
        (folder / "native-receipt.json").write_text(json.dumps(record))
    monkeypatch.setattr(rewards, "asset_dir", lambda _: tmp_path)
    return pin, copy.deepcopy(neg)


@pytest.fixture
def graded(tmp_path, monkeypatch):
    return _bound_controls(tmp_path, monkeypatch, "validates", "example.MultipleInvalid")


def test_scoped_equivalent_error(graded):
    pin, record = graded
    assert rewards.matched_control_failure("id", pin, {"validates"}, record)
    record["actual_failures"]["local_error_types"]["validates"] = "other.MultipleInvalid"
    assert not rewards.matched_control_failure("id", pin, {"validates"}, record)


def test_scoped_recursion_requires_required_node_and_matching_controls(tmp_path, monkeypatch):
    uid, base = rewards.PARSIMONIOUS_EQUALITY_CASE
    node = rewards.PARSIMONIOUS_EQUALITY_NODE
    pin, record = _bound_controls(tmp_path, monkeypatch, node, "builtins.AssertionError", base_commit=base)
    patch = "diff --git a/parsimonious/expressions.py b/parsimonious/expressions.py\n"
    actual = record["actual_failures"]
    actual["call_failures"][node] = "RecursionError"
    actual["local_error_types"][node] = "builtins.RecursionError"
    assert rewards.matched_control_failure(uid, pin, {node}, record, patch)
    assert not rewards.matched_control_failure(uid, pin, {node}, record)
    assert not rewards.matched_control_failure("another", pin, {node}, record, patch)
    assert not rewards.matched_control_failure(uid, pin, set(), record, patch)
    with monkeypatch.context() as scope:
        scope.setitem(actual["call_failures"], node, "OtherError")
        assert not rewards.matched_control_failure(uid, pin, {node}, record, patch)
    with monkeypatch.context() as scope:
        scope.setitem(actual, "plugin_sha256", "untrusted")
        assert not rewards.matched_control_failure(uid, pin, {node}, record, patch)
    path = tmp_path / "logs-positive/native-receipt.json"
    gold = json.loads(path.read_bytes())
    del gold["gate"]["observed"][node]["teardown"]
    path.write_text(json.dumps(gold))
    assert not rewards.matched_control_failure(uid, pin, {node}, record, patch)


def test_pdfminer_struct_error_requires_the_pinned_candidate_and_required_node(monkeypatch):
    uid, base = rewards.PDFMINER_JBIG2_CASE
    node = rewards.PDFMINER_JBIG2_NODE
    pin = {"dataset_revision": "revision", "base_commit": base, "gate_spec_sha256": "spec"}
    row = {"FAIL_TO_PASS": [node], "PASS_TO_PASS": []}
    patch = "diff --git a/pdfminer/jbig2.py b/pdfminer/jbig2.py\n"
    patch_hash = rewards.digest(patch.encode())
    observed = {
        "spec_sha256": "spec",
        "plugin_sha256": software_evidence.CURRENT_PLUGIN_SHA256,
        "exitstatus": 1,
        "call_failures": {node: "error"},
        "local_error_types": {node: "struct.error"},
    }
    report = {
        "binding": pin,
        "patch_sha256": patch_hash,
        "status": "completed",
        "native": {
            "patch_exists": True,
            "resolved": False,
            "tests_status": {"FAIL_TO_PASS": {"failure": [node]}, "PASS_TO_PASS": {"failure": []}},
        },
        "gate": {"spec_sha256": "spec", "exitstatus": 1},
        "actual_failures": observed,
    }
    task = {"id": uid, "source": "swe_smith", "env": {"dataset_revision": "revision"}}
    evidence = {"patch": patch, "patch_sha256": patch_hash, "report": report}
    monkeypatch.setattr(rewards, "native_inputs", lambda _: (row, pin))
    monkeypatch.setattr(rewards, "matched_control_failure", lambda *_: False)
    assert rewards.adjudicate(task, evidence, calibrated_candidate=True) == 0
    with pytest.raises(ValueError, match="No confirmed"):
        rewards.adjudicate(task, evidence)
    for key, untrusted in (("exitstatus", 2), ("plugin_sha256", "untrusted"), ("spec_sha256", "different")):
        with monkeypatch.context() as scope:
            scope.setitem(observed, key, untrusted)
            with pytest.raises(ValueError, match="No confirmed"):
                rewards.adjudicate(task, evidence, calibrated_candidate=True)


@pytest.mark.parametrize("change", ["wrong_control", "gold_incomplete", "candidate_infrastructure", "wrong_node"])
def test_reject_unproven(graded, tmp_path, change):
    pin, record = graded
    if change in {"wrong_control", "gold_incomplete"}:
        path = tmp_path / "logs-positive/native-receipt.json"
        gold = json.loads(path.read_bytes())
        if change == "wrong_control":
            gold["patch_sha256"] = "different"
        else:
            del gold["gate"]["observed"]["validates"]["teardown"]
        path.write_text(json.dumps(gold))
    elif change == "candidate_infrastructure":
        record["actual_failures"]["local_error_types"].clear()
    else:
        record["native"]["tests_status"]["FAIL_TO_PASS"]["failure"] = ["another"]
    assert not rewards.matched_control_failure("id", pin, {"validates"}, record)


def test_observer_excludes_chained_infrastructure_errors():
    node = SimpleNamespace(nodeid="validator")
    observer = RequiredFailures({"validator"}, "manifest")

    class ValidationFailure(Exception):
        pass

    error = ValidationFailure("wrong shape")
    error.__cause__ = ConnectionError("offline")
    call = SimpleNamespace(when="call", excinfo=SimpleNamespace(value=error))
    list(observer.pytest_runtest_makereport(node, call))
    assert not observer.local_errors
    assert observer.exceptions[node.nodeid] == "ValidationFailure"


def test_autograd_xdist_worker_attests_only_to_the_original_unbound_local(tmp_path):
    worker = software_pytest_evidence.AutogradXdistFailures({"bug", "explicit"}, "manifest")
    for node, body in (
        ("bug", "return result\n    result = []"),
        ("explicit", "raise UnboundLocalError(\"local variable 'result' referenced before assignment\")"),
    ):
        source = "def fwd_grad_concatenate_args():\n    " + body
        namespace = {"__name__": "autograd.numpy.numpy_jvps"}
        exec(compile(source, str(tmp_path / "autograd/numpy/numpy_jvps.py"), "exec"), namespace)
        with pytest.raises(UnboundLocalError) as error:
            namespace["fwd_grad_concatenate_args"]()
        item = SimpleNamespace(nodeid=node, config=SimpleNamespace(rootpath=tmp_path))
        call = SimpleNamespace(when="call", excinfo=SimpleNamespace(value=error.value))
        hook = worker.pytest_runtest_makereport(item, call)
        next(hook)
        with pytest.raises(StopIteration):
            hook.send(SimpleNamespace(get_result=lambda: SimpleNamespace(failed=True)))
    session = SimpleNamespace(config=SimpleNamespace(workeroutput={}))
    worker.pytest_sessionfinish(session)
    assert session.config.workeroutput == {"halo_swe_autograd": {"spec_sha256": "manifest", "failures": ["bug"]}}


@pytest.mark.parametrize("problem", [None, "crash", "spec", "teardown", "wrong_node", "duplicate", "exitcode"])
def test_autograd_xdist_controller_requires_a_bound_clean_worker_result(tmp_path, monkeypatch, problem):
    controller = RequiredFailures({"bug", "other"}, "manifest", autograd_xdist={"bug"})
    monkeypatch.setattr(software_pytest_evidence, "Path", lambda _: tmp_path / "receipt.json")
    controller.phases["bug"] = {
        "setup": "passed",
        "call": "failed",
        "teardown": "failed" if problem == "teardown" else "passed",
    }
    worker = SimpleNamespace(
        workeroutput={
            "exitstatus": 0 if problem == "exitcode" else 1,
            "halo_swe_autograd": {
                "spec_sha256": "another" if problem == "spec" else "manifest",
                "failures": ["other"] if problem == "wrong_node" else ["bug"],
            },
        }
    )
    controller.pytest_testnodedown(worker, "worker died" if problem == "crash" else None)
    if problem == "duplicate":
        controller.pytest_testnodedown(worker, None)
    controller.pytest_sessionfinish(SimpleNamespace(testsfailed=1), 1)
    receipt = json.loads((tmp_path / "receipt.json").read_bytes())
    assert receipt["call_failures"] == ({"bug": "UnboundLocalError"} if problem is None else {})


def test_observer_confirms_qrcode_guard_only_when_png_writer_is_available(monkeypatch):
    png = ModuleType("png")
    png.Writer = object()
    monkeypatch.setitem(sys.modules, "png", png)
    image = ModuleType("qrcode.image.pure")
    exec(
        "class PyPNGImage:\n"
        "    def new_image(self):\n"
        "        raise ImportError('PyPNG library not installed.')\n",
        vars(image),
    )
    observer = RequiredFailures({"guard", "missing_package", "unrelated_import"}, "manifest")
    for node, writer in (("guard", png.Writer), ("missing_package", None)):
        image.PngWriter = writer
        with pytest.raises(ImportError) as failure:
            image.PyPNGImage().new_image()
        call = SimpleNamespace(when="call", excinfo=SimpleNamespace(value=failure.value))
        list(observer.pytest_runtest_makereport(SimpleNamespace(nodeid=node), call))
    with pytest.raises(ImportError) as unrelated:
        raise ImportError("PyPNG library not installed.")
    call = SimpleNamespace(when="call", excinfo=SimpleNamespace(value=unrelated.value))
    list(observer.pytest_runtest_makereport(SimpleNamespace(nodeid="unrelated_import"), call))
    assert observer.local_errors == {"guard": "builtins.ImportError"}


@pytest.mark.parametrize(
    ("checker", "field"),
    [(pytest.raises(TypeError), "missing_expected_exceptions"), (pytest.warns(Warning), "missing_expected_warnings")],
)
def test_observer_verifies_missing_expected_outcome(tmp_path, monkeypatch, checker, field):
    with pytest.raises(pytest.fail.Exception) as missing, checker:
        pass
    with pytest.raises(pytest.fail.Exception) as explicit:
        pytest.fail(str(missing.value))

    receipt_path = tmp_path / "receipt.json"
    monkeypatch.setattr(software_pytest_evidence, "Path", lambda _: receipt_path)
    observer = RequiredFailures({"missing", "explicit", "broken_teardown"}, "manifest")
    for node, error in (("missing", missing.value), ("explicit", explicit.value), ("broken_teardown", missing.value)):
        item = SimpleNamespace(nodeid=node)
        call = SimpleNamespace(when="call", excinfo=SimpleNamespace(value=error))
        list(observer.pytest_runtest_makereport(item, call))
        observer.phases[node] = {
            "setup": "passed",
            "call": "failed",
            "teardown": "failed" if node == "broken_teardown" else "passed",
        }
    observer.pytest_sessionfinish(SimpleNamespace(testsfailed=3), 1)

    record = json.loads(receipt_path.read_bytes())
    assert record["call_failures"] == {"missing": "Failed", "explicit": "Failed"}
    assert record[field] == ["missing"]
    record["plugin_sha256"] = software_evidence.CURRENT_PLUGIN_SHA256
    assert software_evidence.failures(record, "manifest") == {"missing"}
    assert not software_evidence.failures(record, "different manifest")
    record["plugin_sha256"] = "12d7a966da5b5be795de793eb8ecf5ac70f5a232fdb5a5daee119975bc4bfe86"
    assert software_evidence.failures(record, "manifest") == {"missing"}
    record["plugin_sha256"] = "325f67b5732431e5769c98e3d8bd9ad68c58f2ae1321622c56fdd6ab54138a3a"
    assert software_evidence.failures(record, "manifest") == (
        {"missing"} if field == "missing_expected_exceptions" else set()
    )
    record["plugin_sha256"] = "7f46db38ba89e4f3ab3623eda15074600b7f39ce31384d54b22fa21c64b856c6"
    record["call_failures"]["legacy_assertion"] = "AssertionError"
    assert software_evidence.failures(record, "manifest") == {"legacy_assertion"}


def test_observer_rejects_missing_warning_that_masks_infrastructure_failure():
    with pytest.raises((pytest.fail.Exception, OSError)) as missing, pytest.warns(Warning):
        raise OSError("grading filesystem unavailable")
    assert software_pytest_evidence.missing_expectation_kind(missing.value) is None


def test_observer_recognizes_function_form_of_pytest_raises():
    with pytest.raises(pytest.fail.Exception) as missing:
        pytest.raises(TypeError, lambda: None)
    assert software_pytest_evidence.missing_expectation_kind(missing.value) == "exception"

    with pytest.raises(pytest.fail.Exception) as explicit:
        pytest.raises(TypeError, lambda: pytest.fail(str(missing.value)))
    assert software_pytest_evidence.missing_expectation_kind(explicit.value) is None


def test_observer_recognizes_pytest_fail_callable_object(monkeypatch):
    class Fail:
        Exception = pytest.fail.Exception

        def __call__(self, reason):
            raise self.Exception(reason)

    fail = Fail()
    context = pytest.raises(TypeError)
    monkeypatch.setattr(pytest, "fail", fail)
    monkeypatch.setitem(type(context).__exit__.__globals__, "fail", fail)
    with pytest.raises(Fail.Exception) as missing, context:
        pass
    assert software_pytest_evidence.missing_expectation_kind(missing.value) == "exception"

    with pytest.raises(Fail.Exception) as explicit:
        fail(str(missing.value))
    assert software_pytest_evidence.missing_expectation_kind(explicit.value) is None


def test_collection_observer_works_with_python38_path_and_exception_apis(tmp_path, monkeypatch):
    class LegacyPath:
        def __init__(self, path):
            self.path = Path(path)

        def __fspath__(self):
            return str(self.path)

        def __getattr__(self, name):
            if name == "is_relative_to":
                raise AttributeError(name)
            return getattr(self.path, name)

    monkeypatch.setattr(software_pytest_evidence, "Path", LegacyPath)
    root = tmp_path / "checkout"
    root.mkdir()
    node = SimpleNamespace(config=SimpleNamespace(rootpath=root), nodeid="tests/test_required.py")
    observer = RequiredFailures(set(), "manifest")
    report = pytest.CollectReport(node.nodeid, "failed", "failed collection", [])
    body = b"if :\n"
    for path in (tmp_path / "outside.py", root / "source.py"):
        path.write_bytes(body)
        exc = SyntaxError("invalid syntax", (str(path), 1, 4, body.decode()))
        observer.pytest_exception_interact(node, SimpleNamespace(excinfo=SimpleNamespace(value=exc)), report)
        if path.parent == tmp_path:
            assert not observer.syntax_faults
    assert observer.syntax_faults[node.nodeid] == {
        "source": "source.py",
        "blob": software_pytest_evidence.git_blob(body),
        "kind": "SyntaxError",
        "line": 1,
        "reason": "invalid syntax",
    }

    class LegacyAttributeError(Exception):
        pass

    monkeypatch.setattr(software_pytest_evidence, "AttributeError", LegacyAttributeError, raising=False)
    assert software_pytest_evidence.missing_module_attribute(node, LegacyAttributeError("missing")) is None


def test_exclude_only_bound_successful_pytest_with_missing_gold_nodes(tmp_path, monkeypatch):
    pin = {"dataset_revision": "release", "positive_diff_sha256": "gold", "gate_spec_sha256": "spec"}
    monkeypatch.setattr(rewards, "native_inputs", lambda _: ({"FAIL_TO_PASS": ["case[None]"]}, pin))
    monkeypatch.setattr(rewards, "asset_dir", lambda _: tmp_path)
    task = {"source": "swe_smith", "id": "issue", "env": {"dataset_revision": "release"}}
    receipt = {
        "binding": pin,
        "patch_sha256": "gold",
        "status": "completed",
        "gate": {
            "exitstatus": 0,
            "fallback_reason": "required_collection_incomplete_or_ambiguous",
            "spec_sha256": "spec",
        },
        "native": {
            "resolved": False,
            "patch_exists": True,
            "tests_status": {"FAIL_TO_PASS": {"failure": ["case[None]"]}},
        },
    }
    path = tmp_path / "logs-positive/native-receipt.json"
    path.parent.mkdir()
    path.write_text(json.dumps(receipt))
    assert "1 required F2P" in control_disposition(task)
    receipt["binding"] = {"dataset_revision": "stale"}
    path.write_text(json.dumps(receipt))
    assert control_disposition(task) is None


def test_gold_timeout_archive_survives_a_later_calibration(tmp_path, monkeypatch):
    pin = {"dataset_revision": "release", "fixture_sha256": "fixture", "positive_diff_sha256": rewards.digest(b"gold")}
    task = {"source": "swe_smith", "id": "issue", "env": {"dataset_revision": "release"}}
    fixture = tmp_path / "fixture"
    path = fixture / "logs-positive/native-receipt.json"
    path.parent.mkdir(parents=True)
    (fixture / "positive.diff").write_bytes(b"gold")
    monkeypatch.delenv(PATCH_CPUS_ENV, raising=False)
    monkeypatch.delenv(GUEST_CPUS_ENV, raising=False)
    monkeypatch.setattr(rewards, "native_inputs", lambda _: ({}, pin))
    monkeypatch.setattr(rewards, "asset_dir", lambda _: fixture)
    monkeypatch.setattr(rewards, "deleted_actor_sources", lambda *_: [])
    monkeypatch.setattr(prepare_round, "ROOT", tmp_path)
    monkeypatch.setattr(prepare_round, "BASE", tmp_path / "pool")

    receipt = {"status": "timeout", "binding": pin, "patch_sha256": pin["positive_diff_sha256"], "source_timeout": 240}
    raw = json.dumps(receipt).encode()
    path.write_bytes(raw)
    assert "positive control exceeded" in control_disposition(task, fresh_since=0)
    folder = tmp_path / "pool/software/gold-timeouts" / rewards.digest(raw)
    record = json.loads((folder / "record.json").read_bytes())
    assert record["id"] == "issue" and record["deadline"] == "source_test" and record["timeout_seconds"] == 240
    assert record["report_sha256"] == rewards.digest(raw)
    candidates = tmp_path / "pool/software/swe-timeout-exclusion-candidates.tsv"
    assert candidates.read_text().splitlines()[1:] == ["issue\tswe_smith\t240"]
    prepare_round.record_timeout_exclusion_candidate(record)
    assert candidates.read_text().splitlines()[1:] == ["issue\tswe_smith\t240"]

    receipt["patch_sha256"] = rewards.digest(b"candidate")
    path.write_text(json.dumps(receipt))
    assert control_disposition(task, fresh_since=0) is None
    assert (tmp_path / record["receipt"]).read_bytes() == raw
    assert list(folder.parent.iterdir()) == [folder]


def test_prepare_reuses_a_timeout_from_a_concurrent_request_but_retries_older_timeouts(tmp_path, monkeypatch):
    iid = "maintainer__package-1"
    gold = b"gold"
    pin = {"dataset_revision": "release", "fixture_sha256": "fixture", "positive_diff_sha256": rewards.digest(gold)}
    task = {"id": iid, "source": "swe_gym", "env": {"dataset_revision": "release"}}
    path = tmp_path / "logs-positive/native-receipt.json"
    path.parent.mkdir()
    (tmp_path / "positive.diff").write_bytes(gold)
    receipt = {
        "status": "timeout",
        "binding": pin,
        "patch_sha256": rewards.digest(gold),
        "source_timeout": NATIVE_TEST_SECONDS,
    }
    path.write_text(json.dumps(receipt))
    timeout_written_at = path.stat().st_mtime_ns
    clock = SimpleNamespace(time_ns=lambda: timeout_written_at - 1)
    monkeypatch.setattr(prepare_round, "time", clock)
    monkeypatch.setattr(prepare_round, "ROOT", tmp_path)
    monkeypatch.setattr(prepare_round, "BASE", tmp_path / "pool")
    monkeypatch.setattr(software_gym, "source", lambda _: ({}, pin))
    monkeypatch.setattr(software_gym, "directory", lambda _: tmp_path)
    monkeypatch.delenv(PATCH_CPUS_ENV, raising=False)
    monkeypatch.delenv(GUEST_CPUS_ENV, raising=False)
    attempts = []
    monkeypatch.setattr(rewards, "is_ready", lambda _: "--gold-first" in attempts)
    monkeypatch.setattr(subprocess, "run", lambda command, **_: attempts.append(command[-1]))

    with pytest.raises(prepare_round.FixtureUnscorable, match="positive control exceeded its source_test deadline"):
        prepare_round.prepare(task, warm_snapshot=False, gold_first=True)
    assert attempts == []

    clock.time_ns = lambda: timeout_written_at + 1
    assert prepare_round.prepare(task, warm_snapshot=False, gold_first=True) == iid
    assert attempts == ["--prepare", "--gold-first"]


def test_observer_reads_unittest_exception_after_pytest_builds_report():
    node = SimpleNamespace(nodeid="test_case")
    observer = RequiredFailures({node.nodeid}, "manifest")
    call = SimpleNamespace(when="call", excinfo=None)
    hook = observer.pytest_runtest_makereport(node, call)
    next(hook)
    call.excinfo = SimpleNamespace(value=AttributeError("missing object field"))
    with pytest.raises(StopIteration):
        next(hook)
    assert observer.local_errors == {node.nodeid: "builtins.AttributeError"}


def test_exclude_control_when_native_harness_reverts_gold_edit(tmp_path, monkeypatch):
    file, node = "src/inline.py", "src/inline.py::test_feature"
    gold = f"--- a/{file}\n+++ b/{file}\n".encode()
    pin = {"dataset_revision": "release", "positive_diff_sha256": rewards.digest(gold), "gate_spec_sha256": "spec"}
    monkeypatch.setattr(rewards, "native_inputs", lambda _: ({"FAIL_TO_PASS": [node]}, pin))
    monkeypatch.setattr(rewards, "asset_dir", lambda _: tmp_path)
    (tmp_path / "positive.diff").write_bytes(gold)
    folder = tmp_path / "logs-positive"
    folder.mkdir()
    (folder / "native-receipt.json").write_text(
        json.dumps(
            {
                "binding": pin,
                "patch_sha256": pin["positive_diff_sha256"],
                "status": "completed",
                "gate": {"spec_sha256": "spec", "decision": "required_failure", "first_failure": node},
                "native": {
                    "resolved": False,
                    "patch_exists": True,
                    "tests_status": {"FAIL_TO_PASS": {"failure": [node]}},
                },
            }
        )
    )
    task = {"source": "swe_smith", "id": "issue", "env": {"dataset_revision": "release"}}
    log = folder / "run_instance.log"
    log.write_text("timestamp - INFO - Reverted changes to test files in container: tests/test_other.py\n")
    assert control_disposition(task) is None
    log.write_text(f"timestamp - INFO - Reverted changes to test files in container: {file}\n")
    assert control_disposition(task) == f"issue native grader restored {file} after applying the gold patch"
    (tmp_path / "positive.diff").write_bytes(b"changed patch")
    assert control_disposition(task) is None


def test_smith_controls_and_verdicts_are_bound_to_grader_allocation(tmp_path, monkeypatch):
    iid = "smith__profile"
    row = {"instance_id": iid, "FAIL_TO_PASS": ["bug"], "PASS_TO_PASS": ["regression"]}
    pin = {"fixture_sha256": "fixture", "dataset_revision": "release", "positive_diff_sha256": rewards.digest(b"gold")}
    task = {"source": "swe_smith", "id": iid, "env": {"dataset_revision": "release"}}
    monkeypatch.setattr(rewards, "staged", lambda _: (row, pin))
    monkeypatch.setattr(rewards, "legacy_binding", dict)
    monkeypatch.setattr(rewards, "fixture", lambda: (None, {"loaded_daemon_image_id": "image"}, None))
    monkeypatch.setattr(rewards, "asset_dir", lambda _: tmp_path)
    monkeypatch.setattr(software_native, "asset_dir", lambda _: tmp_path)
    (tmp_path / "positive.diff").write_text("gold")
    (tmp_path / "empty.diff").write_text("")

    def run_control(iid, path, output, *, control_run):
        assert control_run and path.parent == tmp_path
        _, binding = rewards.native_inputs(iid)
        patch = path.read_text()
        patch_hash = rewards.digest(patch.encode())
        evidence = {
            "patch": patch,
            "patch_sha256": patch_hash,
            "report": {
                "binding": binding,
                "patch_sha256": patch_hash,
                "status": "completed",
                "source_timeout": NATIVE_TEST_SECONDS,
                "native": {
                    "patch_exists": True,
                    "resolved": bool(patch),
                    "tests_status": {
                        "FAIL_TO_PASS": {"success": ["bug"] if patch else [], "failure": [] if patch else ["bug"]},
                        "PASS_TO_PASS": {"success": ["regression"], "failure": []},
                    },
                },
                "gate": {
                    "spec_sha256": binding["gate_spec_sha256"],
                    "decision": "required_failure",
                    "first_failure": "bug",
                    "exitstatus": 1,
                    "failure_exception": "AssertionError",
                    "observed": {"bug": {"setup": "passed", "call": "failed", "teardown": "passed"}},
                },
            },
        }
        output.write_text(json.dumps(evidence))

    monkeypatch.setattr(software_native, "run", run_control)
    monkeypatch.setenv(GUEST_CPUS_ENV, "4")
    monkeypatch.setenv(PATCH_CPUS_ENV, "2")
    software_native.calibrate(iid)
    legacy = (tmp_path / "positive.json").read_bytes()
    assert "grading_resources" not in json.loads(legacy)["report"]["binding"]

    monkeypatch.setenv(PATCH_CPUS_ENV, "4")
    assert not rewards.has_controls(iid)
    software_native.calibrate(iid)
    high = json.loads((tmp_path / "controls-4cpu/positive.json").read_bytes())
    assert high["report"]["binding"]["grading_resources"] == {"cpus": 4, "memory_gib": 8}
    assert rewards.grade(task, high) == 1.0
    with pytest.raises(ValueError, match="Mismatched"):
        rewards.grade(task, json.loads(legacy))

    monkeypatch.setenv(GUEST_CPUS_ENV, "8")
    assert not rewards.has_controls(iid)
    software_native.calibrate(iid)
    larger = json.loads((tmp_path / "controls-4cpu-8vcpu/positive.json").read_bytes())
    assert larger["report"]["binding"]["grading_resources"] == {"cpus": 4, "memory_gib": 8, "guest_cpus": 8}
    assert rewards.grade(task, larger) == 1.0
    with pytest.raises(ValueError, match="Mismatched"):
        rewards.grade(task, high)

    monkeypatch.setenv(GUEST_CPUS_ENV, "4")
    assert rewards.grade(task, high) == 1.0
    with pytest.raises(ValueError, match="Mismatched"):
        rewards.grade(task, larger)

    monkeypatch.setenv(PATCH_CPUS_ENV, "2")
    assert (tmp_path / "positive.json").read_bytes() == legacy
    assert rewards.grade(task, json.loads(legacy)) == 1.0
    with pytest.raises(ValueError, match="Mismatched"):
        rewards.grade(task, high)


def test_software_actor_uses_controller_grading_profile(tmp_path, monkeypatch):
    monkeypatch.setenv(GUEST_CPUS_ENV, "8")
    monkeypatch.setenv(PATCH_CPUS_ENV, "4")
    guest = SimpleNamespace(instance="test__issue", acquire=lambda _: "mock-socket")

    def run_actor(args, *, env, **kwargs):
        assert args[-1] == "mock-socket"
        assert env[GUEST_CPUS_ENV] == "8"
        assert env[PATCH_CPUS_ENV] == "4"
        (tmp_path / "actor-evidence.json").write_text(json.dumps({"patch": ""}))

    monkeypatch.setattr(software_rollout.subprocess, "run", run_actor)
    assert software_rollout.run_software({"id": guest.instance}, None, 0, tmp_path, guest=guest) == {"patch": ""}


def test_prepare_uses_native_controls_after_optional_snapshot_failure(monkeypatch):
    attempts = []
    monkeypatch.setattr(rewards, "is_ready", lambda _: "--controls" in attempts)
    monkeypatch.setattr(rewards, "restore_verified_controls", lambda _: False)
    monkeypatch.setattr(prepare_round, "control_disposition", lambda _, **kwargs: None)

    def run(command, **_):
        attempts.append(command[-1])
        if command[-1] == "--warm-bounded":
            raise subprocess.CalledProcessError(75, command)

    monkeypatch.setattr(subprocess, "run", run)
    task = {"source": "swe_smith", "id": "issue"}
    assert prepare_round._prepare(task) == "issue"
    assert attempts == ["issue", "--warm-bounded", "--controls"]
