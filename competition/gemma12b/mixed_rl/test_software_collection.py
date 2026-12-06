"""Bind an interrupted native pytest collection to the exact test file a candidate added."""

import hashlib
import json
import os
import subprocess
import sys

import pytest

from competition.gemma12b.mixed_rl import software_evidence, software_reward


def observe(tmp_path, *, required="test_a::test_bug", flags=(), exitstatus=2):
    tmp_path.joinpath("conftest.py").write_text(
        "from pathlib import Path\nimport software_pytest_evidence as observer\n"
        "observer.Path = lambda p: Path('observer.json') if p == '/tmp/halo-swe-actual-exceptions.json' else Path(p)\n"
    )
    (tmp_path / "spec.json").write_text(json.dumps({"fail_to_pass": [required], "pass_to_pass": []}))
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            "pytest.ini",
            "--rootdir=.",
            "-p",
            "no:cacheprovider",
            "-p",
            "software_pytest_evidence",
            "--tb=no",
            "-q",
            *flags,
            ".",
        ],
        cwd=tmp_path,
        capture_output=True,
        timeout=20,
        env={
            **os.environ,
            "PYTHONPATH": str(software_evidence.PLUGIN.parent),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "HALO_SWE_GATE_SPEC": str(tmp_path / "spec.json"),
        },
    )
    assert result.returncode == exitstatus, result.stdout
    actual = json.loads((tmp_path / "observer.json").read_text())
    return actual


@pytest.mark.parametrize(
    ("body", "field"),
    [
        (b"import sys\nclass Broken(sys.missing_type):\n    pass\n", "collection_attribute_errors"),
        (b"unused = list(None)\n", "collection_new_test_type_errors"),
        (b"from trio._deprecate import retired\nretired()\n", "collection_new_test_trio_warnings"),
        (
            b"import trio\nfrom trio._deprecate import retired\nretired()\n",
            "collection_new_test_trio_warnings",
        ),
    ],
)
def test_native_new_test_collection_error(tmp_path, monkeypatch, body, field):
    repo = tmp_path / "branches.git"
    subprocess.run(["git", "init", "-q", "--bare", str(repo)], check=True)
    tree = subprocess.check_output(["git", "--git-dir", str(repo), "mktree"], input=b"").strip()
    existing_blob = subprocess.check_output(
        ["git", "--git-dir", str(repo), "hash-object", "-w", "--stdin"], input=b"old"
    ).strip()
    existing_tree = (
        subprocess.check_output(
            ["git", "--git-dir", str(repo), "mktree"], input=b"100644 blob " + existing_blob + b"\ttest_new.py\n"
        )
        .decode()
        .strip()
    )
    with monkeypatch.context() as env:
        for key in ("AUTHOR", "COMMITTER"):
            env.setenv(f"GIT_{key}_NAME", "Tester")
            env.setenv(f"GIT_{key}_EMAIL", "tester@example.org")
        commit = (
            subprocess.check_output(["git", "--git-dir", str(repo), "commit-tree", tree, "-m", "base"])
            .decode()
            .strip()
        )
    monkeypatch.setattr(software_reward, "asset_dir", lambda _: tmp_path)
    if field == "collection_new_test_trio_warnings":
        package = tmp_path / "trio"
        package.mkdir()
        if body.startswith(b"import trio"):
            package.joinpath("__init__.py").write_text(
                "from ._deprecate import TrioDeprecationWarning\nTrioDeprecationWarning.__module__ = __name__\n"
            )
        else:
            package.joinpath("__init__.py").touch()
        package.joinpath("_deprecate.py").write_text(
            "import warnings\n"
            "class TrioDeprecationWarning(FutureWarning): pass\n"
            "def retired(): warnings.warn('retired API', TrioDeprecationWarning)\n"
        )
    (tmp_path / "test_new.py").write_bytes(body)
    (tmp_path / "test_ok.py").write_text("def test_original(): pass\n")
    patch = subprocess.run(
        ["git", "diff", "--no-index", "--full-index", "/dev/null", "test_new.py"],
        cwd=tmp_path,
        capture_output=True,
        check=False,
    ).stdout.decode()
    actual = observe(tmp_path, flags=("-W", "error"))
    blob = hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest()
    assert actual[field] == {"test_new.py": blob}
    actual["plugin_sha256"] = software_reward.digest(software_evidence.PLUGIN.read_bytes())
    evidence = {
        "patch": patch,
        "report": {
            "binding": {"base_commit": commit, "gate_spec_sha256": actual["spec_sha256"]},
            "native": {"resolved": False},
            "gate": {"exitstatus": 2},
            "actual_failures": actual,
        },
    }
    assert software_reward.candidate_collection_failure("issue", evidence)
    with monkeypatch.context() as change:
        change.setitem(evidence["report"]["binding"], "base_commit", existing_tree)
        assert not software_reward.candidate_collection_failure("issue", evidence)
    for key, wrong in (("plugin_sha256", "untrusted"), ("exitstatus", 1), ("spec_sha256", "other")):
        with monkeypatch.context() as change:
            change.setitem(actual, key, wrong)
            assert not software_reward.candidate_collection_failure("issue", evidence)
    with monkeypatch.context() as change:
        change.setitem(evidence, "patch", patch.replace(blob, "f" * 40))
        assert not software_reward.candidate_collection_failure("issue", evidence)
    with monkeypatch.context() as change:
        change.setitem(actual, field, {"../test_new.py": blob})
        assert not software_reward.candidate_collection_failure("issue", evidence)
    with monkeypatch.context() as change:
        change.setitem(actual, field, {"test_new.py": blob, "test_ok.py": blob})
        assert not software_reward.candidate_collection_failure("issue", evidence)


def test_unverified_collection_error_keeps_group_unscored():
    assert not software_reward.candidate_collection_failure(
        "issue", {"report": {"binding": {}, "native": {"resolved": False}, "gate": {"exitstatus": 2}}}
    )


@pytest.mark.parametrize("extra_collection_error", [False, True])
def test_missing_original_name_at_unchanged_test_import(tmp_path, monkeypatch, extra_collection_error):
    monkeypatch.setattr(software_reward, "asset_dir", lambda _: tmp_path)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    git = ["git", "-C", str(checkout)]
    subprocess.run([*git, "init", "-q", "--separate-git-dir", str(tmp_path / "branches.git")], check=True)
    symbol = "MODE_FIXED" if extra_collection_error else "StableClass"
    source = "MODE_FIXED = 1\n" if extra_collection_error else "class StableClass: pass\n"
    (checkout / "source.py").write_text(source)
    (checkout / "test_official.py").write_text(f"from source import {symbol}\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run(
        [*git, "-c", "user.name=Tester", "-c", "user.email=t@example.org", "commit", "-qm", "fixture"], check=True
    )
    base = subprocess.check_output([*git, "rev-parse", "HEAD"]).decode().strip()
    (checkout / "source.py").write_text("class OtherClass: pass\n")
    if extra_collection_error:
        (checkout / "test_scratch.py").write_text("from source import UNKNOWN_MODE\n")
        subprocess.run([*git, "add", "-N", "test_scratch.py"], check=True)
    diff = subprocess.check_output([*git, "diff", "--full-index"]).decode()
    actual = observe(checkout)
    fault = actual["collection_missing_classes"]["test_official.py"]
    assert fault["symbol"] == symbol
    if extra_collection_error:
        assert actual["collection_missing_classes"]["test_scratch.py"]["symbol"] == "UNKNOWN_MODE"
    actual["plugin_sha256"] = software_reward.digest(software_evidence.PLUGIN.read_bytes())
    native = {
        "resolved": False,
        "tests_status": {"FAIL_TO_PASS": {"failure": ["test_official.py::test_one"]}, "PASS_TO_PASS": {"failure": []}},
    }
    evidence = {
        "patch": diff,
        "report": {
            "binding": {"base_commit": base, "gate_spec_sha256": actual["spec_sha256"]},
            "native": native,
            "gate": {"exitstatus": 2},
            "actual_failures": actual,
        },
    }
    assert software_reward.candidate_collection_failure("issue", evidence)
    for field, wrong in (
        ("symbol", "MissingDependency"),
        ("source", "../source.py"),
        ("source_blob", "f" * 40),
        ("test_blob", "a" * 40),
    ):
        with monkeypatch.context() as change:
            change.setitem(fault, field, wrong)
            assert not software_reward.candidate_collection_failure("issue", evidence)
    with monkeypatch.context() as change:
        change.setitem(native["tests_status"]["FAIL_TO_PASS"], "failure", [])
        assert not software_reward.candidate_collection_failure("issue", evidence)
    with monkeypatch.context() as change:
        change.setitem(actual, "plugin_sha256", software_evidence.COLLECTION_PLUGIN_SHA256)
        assert not software_reward.candidate_collection_failure("issue", evidence)


def test_missing_external_dependency_stays_unscored(tmp_path):
    (tmp_path / "test_official.py").write_text("from missing_external_package import ExternalClass\n")
    assert "collection_missing_classes" not in observe(tmp_path)


def test_importing_syntax_error_requires_exact_source_and_official_test(tmp_path, monkeypatch):
    monkeypatch.setattr(software_reward, "asset_dir", lambda _: tmp_path)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    git = ["git", "-C", str(checkout)]
    subprocess.run([*git, "init", "-q", "--separate-git-dir", str(tmp_path / "branches.git")], check=True)
    source = checkout / "module.py"
    source.write_text("value = 1\n")
    (checkout / "test_official.py").write_text("import module\n")
    (checkout / "test_second.py").write_text("from module import value\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run(
        [*git, "-c", "user.name=Tester", "-c", "user.email=t@example.org", "commit", "-qm", "base"], check=True
    )
    base = subprocess.check_output([*git, "rev-parse", "HEAD"]).decode().strip()
    source.write_text("value = @@@\n")
    patch = subprocess.check_output([*git, "diff", "--full-index"]).decode()
    node = "test_official.py::test_example"
    actual = observe(checkout, required=node)
    actual["plugin_sha256"] = software_reward.digest(software_evidence.PLUGIN.read_bytes())
    assert actual["collection_syntax_errors"]["test_official.py"]["source"] == "module.py"
    assert set(actual["collection_syntax_errors"]) == {"test_official.py", "test_second.py"}
    report = {
        "binding": {"base_commit": base, "gate_spec_sha256": actual["spec_sha256"]},
        "actual_failures": actual,
        "native": {
            "resolved": False,
            "tests_status": {"FAIL_TO_PASS": {"failure": [node]}, "PASS_TO_PASS": {"failure": []}},
        },
        "gate": {"exitstatus": 2},
    }
    evidence = {"report": report, "patch": patch}
    assert software_reward.candidate_collection_failure("iid", evidence)
    with monkeypatch.context() as change:
        change.setitem(actual["collection_syntax_errors"]["test_official.py"], "blob", "a" * 40)
        assert not software_reward.candidate_collection_failure("iid", evidence)
    with monkeypatch.context() as change:
        change.setitem(report["native"]["tests_status"]["FAIL_TO_PASS"], "failure", [])
        assert not software_reward.candidate_collection_failure("iid", evidence)


def test_repeated_missing_local_attribute_checks_exact_patched_module(tmp_path, monkeypatch):
    monkeypatch.setattr(software_reward, "asset_dir", lambda _: tmp_path)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    git = ["git", "-C", str(checkout)]
    subprocess.run([*git, "init", "-q", "--separate-git-dir", str(tmp_path / "branches.git")], check=True)
    source = checkout / "module.py"
    source.write_text("class Kept: pass\nclass Removed: pass\n")
    for name in ("test_first.py", "test_second.py"):
        (checkout / name).write_text("import module\nobj = module.Removed\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run(
        [*git, "-c", "user.name=Tester", "-c", "user.email=t@example.org", "commit", "-qm", "base"], check=True
    )
    base = subprocess.check_output([*git, "rev-parse", "HEAD"]).decode().strip()
    source.write_text("class Kept: pass\n")
    patch = subprocess.check_output([*git, "diff", "--full-index"]).decode()
    node = "test_first.py::test_bug"
    actual = observe(checkout, required=node)
    actual["plugin_sha256"] = software_reward.digest(software_evidence.PLUGIN.read_bytes())
    faults = actual["collection_missing_module_attributes"]
    assert faults["test_first.py"] == faults["test_second.py"]
    assert faults["test_first.py"]["symbol"] == "Removed"
    report = {
        "binding": {"base_commit": base, "gate_spec_sha256": actual["spec_sha256"]},
        "actual_failures": actual,
        "native": {
            "resolved": False,
            "tests_status": {"FAIL_TO_PASS": {"failure": [node]}, "PASS_TO_PASS": {"failure": []}},
        },
        "gate": {"exitstatus": 2},
    }
    evidence = {"report": report, "patch": patch}
    assert software_reward.candidate_collection_failure("iid", evidence)
    for symbol in ("Kept", "NeverDefined"):
        with monkeypatch.context() as change:
            for fault in faults.values():
                change.setitem(fault, "symbol", symbol)
            assert not software_reward.candidate_collection_failure("iid", evidence)


def test_doctest_only_actual_boolean_mismatch_is_new_proof(tmp_path, monkeypatch):
    node = "tests.md::tests.md"
    (tmp_path / "tests.md").write_text(">>> 1 == 2\nTrue\n")
    record = observe(tmp_path, required=node, flags=("--doctest-glob=*.md",), exitstatus=1)
    record["plugin_sha256"] = software_reward.digest(software_evidence.PLUGIN.read_bytes())
    assert software_evidence.failures(record, record["spec_sha256"]) == {node}
    for key, value in (("expected", "False\n"), ("actual", "could not connect\n")):
        with monkeypatch.context() as change:
            change.setitem(record["doctest_mismatches"][node], key, value)
            assert not software_evidence.failures(record, record["spec_sha256"])
    record["call_failures"][node] = "UnexpectedException"
    assert not software_evidence.failures(record, record["spec_sha256"])
