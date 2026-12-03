"""Instrument direct pytest only; decode checks against the original SWE-bench repository parser."""

import base64
import hashlib
import json
import re
import shlex
from dataclasses import replace
from pathlib import Path

from swebench.harness.grading import get_logs_eval

AGENTS = Path(__file__).resolve().parent
SHARED = AGENTS.parent / "swe_rl_pytest_gate.py"
PLUGIN = AGENTS / "swe_verified_pytest_plugin.py"


def command(spec):
    keys = [*spec.FAIL_TO_PASS, *spec.PASS_TO_PASS]
    if not spec.FAIL_TO_PASS or len(keys) != len(set(keys)) or not all("::" in k for k in keys):
        return None
    cmds = [c for c in spec.eval_script_list if re.fullmatch(r"pytest(?: [a-zA-Z0-9_./=:-]+)+", c)]
    return cmds[0] if len(cmds) == 1 and "-rA" in shlex.split(cmds[0]) else None


def specification(spec):
    return json.dumps(
        {"order_verified": True, "fail_to_pass": list(spec.FAIL_TO_PASS), "pass_to_pass": list(spec.PASS_TO_PASS)},
        separators=(",", ":"),
    ).encode()


def instrument(spec, marker):
    cmd = command(spec)
    assert cmd is not None
    tmp = f"/tmp/halo_verified_{marker.rstrip('_')}"
    files = {
        "swe_verified_pytest_plugin.py": PLUGIN.read_bytes(),
        "swe_rl_pytest_gate.py": SHARED.read_bytes(),
        "spec.json": specification(spec),
    }
    setup = [f"mkdir -m 700 {tmp}"]
    for name, contents in files.items():
        setup.append(f"echo {base64.b64encode(contents).decode()} | base64 -d > {tmp}/{name}")
    before = ": '>>>>> Start Test Output'"
    end = ": '>>>>> End Test Output'"
    commands = list(spec.eval_script_list)
    if commands.count(before) != 1 or commands.count(end) != 1:
        raise ValueError("Unexpected official SWE-bench test output boundary")
    commands[commands.index(before) : commands.index(before)] = setup
    commands[commands.index(cmd)] = (
        f"PYTHONPATH={tmp}${{PYTHONPATH:+:$PYTHONPATH}} "
        f"HALO_SWE_GATE_SPEC={tmp}/spec.json HALO_SWE_GATE_REPORT={tmp}/proof.json "
        + cmd.replace("pytest ", "pytest -p swe_verified_pytest_plugin ", 1)
    )
    commands.insert(
        commands.index(end) + 1,
        f"{{ set +x; test ! -s {tmp}/proof.json || "
        f"{{ printf '%s' {marker}; base64 -w0 {tmp}/proof.json; printf '\\n'; }}; set -x; }}",
    )
    return replace(spec, eval_script_list=commands)


def verify(spec, prediction, log_path, proof):
    status, valid = get_logs_eval(spec, log_path)
    node = proof.get("first_failure")
    if (
        valid
        and proof.get("spec_sha256") == hashlib.sha256(specification(spec)).hexdigest()
        and proof.get("decision") == "required_failure"
        and proof.get("failure_exception") == "AssertionError"
        and proof.get("exitstatus") == 1
        and not proof.get("fallback_reason")
        and node in [*spec.FAIL_TO_PASS, *spec.PASS_TO_PASS]
        and status.get(node) == "FAILED"
        and proof.get("observed", {}).get(node) == {"setup": "passed", "call": "failed", "teardown": "passed"}
    ):
        return node
    return None


def complete(spec, log_path, proof):
    if (
        proof.get("spec_sha256") != hashlib.sha256(specification(spec)).hexdigest()
        or proof.get("order") != "native"
        or proof.get("decision") != "native_full_suite"
        or not proof.get("all_executed")
        or not proof.get("native_prefix")
        or proof.get("exitstatus") not in (0, 1)
    ):
        return False
    status, valid = get_logs_eval(spec, log_path)
    return valid and all(status.get(key) in {"PASSED", "FAILED"} for key in [*spec.FAIL_TO_PASS, *spec.PASS_TO_PASS])
