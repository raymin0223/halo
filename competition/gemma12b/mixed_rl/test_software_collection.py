"""Bind an interrupted native pytest collection to the exact test file a candidate added."""

import hashlib
import json
import os
import subprocess
import sys

from competition.gemma12b.mixed_rl import software_evidence, software_reward


def test_native_new_test_attribute_error(tmp_path, monkeypatch):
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
    tmp_path.joinpath("conftest.py").write_text(
        "from pathlib import Path\nimport software_pytest_evidence as observer\n"
        "observer.Path = lambda p: Path('observer.json') if p == '/tmp/halo-swe-actual-exceptions.json' else Path(p)\n"
    )
    monkeypatch.setattr(software_reward, "asset_dir", lambda _: tmp_path)
    (tmp_path / "spec.json").write_text('{"fail_to_pass": ["test_a::test_bug"], "pass_to_pass": []}')
    body = b"import sys\nclass Broken(sys.missing_type):\n    pass\n"
    (tmp_path / "test_new.py").write_bytes(body)
    (tmp_path / "test_ok.py").write_text("def test_original(): pass\n")
    patch = subprocess.run(
        ["git", "diff", "--no-index", "--full-index", "/dev/null", "test_new.py"],
        cwd=tmp_path,
        capture_output=True,
        check=False,
    ).stdout.decode()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            "/dev/null",
            "--rootdir=.",
            "-p",
            "no:cacheprovider",
            "-p",
            "software_pytest_evidence",
            "--tb=no",
            "-q",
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
    assert result.returncode == 2, result.stdout
    actual = json.loads((tmp_path / "observer.json").read_text())
    blob = hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest()
    assert actual["collection_attribute_errors"] == {"test_new.py": blob}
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
    assert software_reward.added_test_collection_failure("issue", evidence)
    with monkeypatch.context() as change:
        change.setitem(evidence["report"]["binding"], "base_commit", existing_tree)
        assert not software_reward.added_test_collection_failure("issue", evidence)
    for field, wrong in (("plugin_sha256", "untrusted"), ("exitstatus", 1), ("spec_sha256", "other")):
        with monkeypatch.context() as change:
            change.setitem(actual, field, wrong)
            assert not software_reward.added_test_collection_failure("issue", evidence)
    with monkeypatch.context() as change:
        change.setitem(evidence, "patch", patch.replace(blob, "f" * 40))
        assert not software_reward.added_test_collection_failure("issue", evidence)
    with monkeypatch.context() as change:
        change.setitem(actual, "collection_attribute_errors", {"../test_new.py": blob})
        assert not software_reward.added_test_collection_failure("issue", evidence)
    with monkeypatch.context() as change:
        change.setitem(actual, "collection_attribute_errors", {"test_new.py": blob, "test_ok.py": blob})
        assert not software_reward.added_test_collection_failure("issue", evidence)


def test_unverified_collection_error_keeps_group_unscored():
    assert not software_reward.added_test_collection_failure(
        "issue", {"report": {"binding": {}, "native": {"resolved": False}, "gate": {"exitstatus": 2}}}
    )
