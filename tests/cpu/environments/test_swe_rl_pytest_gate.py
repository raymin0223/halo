"""Run the training-only required-test gate using a disposable, real pytest suite."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from competition.gemma12b import swe_rl_pytest_gate

NAMES = ["other_a", "p2p", "f2p_a", "other_b", "f2p_b"]
ORDER = ["f2p_b", "f2p_a", "p2p", "other_a", "other_b"]


def node(name):
    return f"test_fixture.py::test_{name}"


@pytest.mark.parametrize(
    ("failing", "order_verified", "missing", "executed", "first", "fallback"),
    [
        ("f2p_a", True, False, ORDER[:2], "f2p_a", None),
        ("connection", True, False, ORDER, None, "required_failure_without_comparable_assertion"),
        ("p2p", True, False, ORDER[:3], "p2p", None),
        ("other_a", True, False, ORDER, None, None),
        ("", True, False, ORDER, None, None),
        ("", True, True, NAMES, None, "required_collection_incomplete_or_ambiguous"),
        ("", False, False, NAMES, None, "unverified_order"),
    ],
)
def test_required_selection(tmp_path, failing, order_verified, missing, executed, first, fallback):
    file = tmp_path / "test_fixture.py"
    file.write_text(
        "from pathlib import Path\nimport os\n\n"
        + "\n".join(
            f"def test_{name}():\n"
            f"    with Path('calls').open('a') as handle: handle.write('{name}\\n')\n"
            f"    if os.environ['FAIL_ONE'] == 'connection' and '{name}' == 'f2p_b': raise ConnectionError('transient')\n"
            f"    assert os.environ['FAIL_ONE'] != '{name}'\n"
            for name in NAMES
        )
    )
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "fail_to_pass": [node("f2p_b"), node("f2p_a")],
                "pass_to_pass": [node("p2p")] + ([node("uncollected")] if missing else []),
                "order_verified": order_verified,
            }
        )
    )
    output = tmp_path / "proof.json"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "swe_rl_pytest_gate", "-q", "--tb=no", str(file)],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTEST_ADDOPTS": "",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTHONPATH": os.pathsep.join(
                [str(Path(swe_rl_pytest_gate.__file__).parent), os.getenv("PYTHONPATH", "")]
            ),
            "HALO_SWE_GATE_SPEC": str(spec),
            "HALO_SWE_GATE_REPORT": str(output),
            "FAIL_ONE": failing,
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == int(bool(failing)), result.stdout + result.stderr
    assert (tmp_path / "calls").read_text().splitlines() == executed
    proof = json.loads(output.read_text())
    assert proof["decision"] == ("required_failure" if first else "native_full_suite")
    assert proof["first_failure"] == (node(first) if first else None)
    assert proof["failure_exception"] == ("AssertionError" if first else None)
    assert proof["fallback_reason"] == fallback
    assert proof["spec_sha256"] == hashlib.sha256(spec.read_bytes()).hexdigest()
    expected = [] if missing or not order_verified else [n for n in executed if n.startswith(("f2p", "p2p"))]
    assert set(proof["observed"]) == {node(n) for n in expected}
    for n in expected:
        assert proof["observed"][node(n)] == {
            "setup": "passed",
            "call": "failed" if n == failing or (failing == "connection" and n == "f2p_b") else "passed",
            "teardown": "passed",
        }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
