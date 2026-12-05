"""Match the native bootstrap traceback against the exact candidate in its pinned repository."""

import hashlib
import json
import subprocess

import pytest

from competition.gemma12b.mixed_rl import software_syntax


@pytest.fixture
def case(tmp_path):
    git = ["git", "-C", str(tmp_path)]
    subprocess.run([*git, "init", "-q"], check=True)
    module = tmp_path / "package/core.py"
    module.parent.mkdir()
    module.write_text("setting = 1\n")
    subprocess.run([*git, "add", "package/core.py"], check=True)
    subprocess.run(
        [*git, "-c", "user.name=Tester", "-c", "user.email=t@example.org", "commit", "-qm", "base"], check=True
    )
    pin = {"base_commit": subprocess.check_output([*git, "rev-parse", "HEAD"]).decode().strip()}
    module.write_text("setting = 'unfinished\n")
    patch = subprocess.check_output([*git, "diff", "--full-index"]).decode()
    with pytest.raises(SyntaxError) as raised:
        compile(module.read_bytes(), str(module), "exec")
    log = tmp_path / "test_output.txt"
    log.write_text(
        "+ : '>>>>> Start Test Output'\n+ pytest -v package/tests/test_main.py\n"
        "ImportError while loading conftest '/testbed/package/conftest.py'.\n"
        "package/api.py:81: in <module>\n    from package.core import setting\n"
        'E     File "/testbed/package/core.py", line 1\n'
        f"E       setting = 'unfinished\nE                 ^\nE   SyntaxError: {raised.value.msg}\n"
        "+ /opt/miniconda3/envs/testbed/bin/ninja\n+ : '>>>>> End Test Output'\n"
    )
    trace = software_syntax.bootstrap_trace(log)
    assert trace
    return tmp_path / ".git", pin, {"package/tests/test_main.py::test_native"}, patch, trace


def test_patch_and_native_line_agree(case):
    assert software_syntax.verified(*case)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("line 1\n", "line 2\n"),
        ("SyntaxError:", "IndentationError:"),
        ("'unfinished\n", "'changed\n"),
        ("pytest -v package/tests/test_main.py", "pytest -v other/test_case.py"),
        ("/testbed/package/core.py", "/testbed/external/core.py"),
        ("loading conftest", "loading remote environment"),
    ],
)
def test_missing_or_unrelated_native_proof_stays_unscored(case, old, new):
    *args, trace = case
    assert not software_syntax.verified(*args, trace.replace(old, new))


def test_mismatched_patch_or_revision_stays_unscored(case):
    repo, pin, required, patch, trace = case
    assert not software_syntax.verified(
        repo, pin, required, patch.replace("+setting = 'unfinished", "+setting = 1"), trace
    )
    assert not software_syntax.verified(repo, {"base_commit": "0" * 40}, required, patch, trace)


def test_default_discovery_is_bound_to_both_conftest_control_runs(tmp_path):
    repo = tmp_path / "branches.git"
    pin = {"gate_spec_sha256": "spec", "positive_diff_sha256": "gold"}
    node = "test_core.py::test_core"
    command = "pytest --disable-warnings --color=no --tb=no --verbose"
    for label, sha, resolved in (("negative", hashlib.sha256(b"").hexdigest(), False), ("positive", "gold", True)):
        folder = tmp_path / ("logs-" + label)
        folder.mkdir()
        (folder / "test_output.txt").write_text("+ " + command + "\n")
        (folder / "native-receipt.json").write_text(
            json.dumps(
                {
                    "binding": pin,
                    "patch_sha256": sha,
                    "status": "completed",
                    "native": {"resolved": resolved},
                    "gate": {"spec_sha256": "spec", "observed": {node: {"setup": "passed", "call": "passed"}}},
                }
            )
        )
    args = repo, pin, {node}
    assert software_syntax.default_discovery(*args, "", command, "conftest.py")
    assert not software_syntax.default_discovery(*args, "", command, "pkg/conftest.py")
    assert not software_syntax.default_discovery(*args, "+++ b/conftest.py", command, "conftest.py")
    assert not software_syntax.default_discovery(*args, "", command + " -k other", "conftest.py")
    (tmp_path / "logs-negative/test_output.txt").write_text("+ pytest -k unrelated\n")
    assert not software_syntax.default_discovery(*args, "", command, "conftest.py")
