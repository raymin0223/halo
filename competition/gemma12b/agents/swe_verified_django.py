"""Confirm serial Django required assertions against SWE-bench's original names and parser."""

import base64
import hashlib
import json
import re
import shlex
from dataclasses import replace
from pathlib import Path

from swebench.harness.constants import END_TEST_OUTPUT, START_TEST_OUTPUT
from swebench.harness.grading import get_eval_report, get_logs_eval

HELPER = Path(__file__).with_name("swe_verified_unittest.py")
START = f": '{START_TEST_OUTPUT}'"
END = f": '{END_TEST_OUTPUT}'"
RUN = re.compile(r"\./tests/runtests\.py --verbosity 2 --settings=test_sqlite --parallel 1(?: [\w.]+)+")
HEADER = re.compile(r"(?m)^Ran (\d+) tests? in [^\n]+$")


def command(spec):
    required = spec.FAIL_TO_PASS + spec.PASS_TO_PASS
    if spec.repo != "django/django" or not spec.FAIL_TO_PASS or len(required) != len(set(required)):
        return None
    lines = spec.eval_script_list
    if lines.count(START) != 1 or lines.count(END) != 1:
        return None
    i = lines.index(START)
    if lines.index(END) != i + 2 or not RUN.fullmatch(lines[i + 1]):
        return None
    return lines[i + 1]


def config(spec):
    data = {
        "instance_id": spec.instance_id,
        "command": command(spec),
        "required": sorted(spec.FAIL_TO_PASS + spec.PASS_TO_PASS),
    }
    return json.dumps(data, separators=(",", ":"), sort_keys=True).encode()


def instrument(spec, marker):
    cmd = command(spec)
    if not cmd:
        raise ValueError("Expected the original serial Django test command")
    if "\n" in marker or not marker:
        raise ValueError("Invalid proof marker")
    payload = base64.b64encode(HELPER.read_bytes()).decode()
    schema = base64.b64encode(config(spec)).decode()
    setup = [
        "set +x",
        "halo_witness=$(mktemp -d /tmp/halo-verified-django.XXXXXXXXXX)",
        f'printf %s {shlex.quote(payload)} | base64 -d > "$halo_witness/witness.py"',
        f'printf %s {shlex.quote(schema)} | base64 -d > "$halo_witness/config.json"',
        "set -x",
    ]
    case = 'python3 "$halo_witness/witness.py" "$halo_witness/config.json" "$halo_witness/result.json" ' + cmd
    emit = (
        "set +x\n"
        'if test -s "$halo_witness/result.json"; then\n'
        f'  printf "%s" {shlex.quote(marker)}; base64 -w0 "$halo_witness/result.json"; printf "\\n";\n'
        "fi\nset -x"
    )
    lines = list(spec.eval_script_list)
    i = lines.index(START)
    lines[i : i + 3] = [*setup, START, case, END, emit]
    return replace(spec, eval_script_list=lines)


def common(spec, path, proof):
    if (
        not command(spec)
        or not isinstance(proof, dict)
        or proof.get("spec_sha256") != hashlib.sha256(config(spec)).hexdigest()
    ):
        return False
    if proof.get("runs") != 1 or proof.get("natural_order") is not True:
        return False
    log = Path(path).read_text(errors="replace")
    if log.count(START_TEST_OUTPUT) != 1 or log.count(END_TEST_OUTPUT) != 1:
        return False
    content = log.split(START_TEST_OUTPUT, 1)[1].split(END_TEST_OUTPUT, 1)[0]
    n = proof.get("finished_count")
    if not isinstance(n, int) or n < 1 or proof.get("started_count") != n or HEADER.findall(content) != [str(n)]:
        return False
    return content


def verify(spec, prediction, log_path, proof):
    content = common(spec, log_path, proof)
    if (
        not content
        or proof.get("decision") != "required_failure"
        or proof.get("exitstatus") != 1
        or proof.get("failure_unique") is not True
    ):
        return None
    name = proof.get("first_failure")
    groups = [group for group in ("FAIL_TO_PASS", "PASS_TO_PASS") if name in getattr(spec, group)]
    if (
        len(groups) != 1
        or proof.get("failure_exception") != "AssertionError"
        or proof.get("observed", {}).get(name) != {"call": "failed"}
    ):
        return None
    display = proof.get("failure_display")
    if not isinstance(display, str) or not display:
        return None
    section = re.search(
        r"(?ms)^FAIL: "
        + re.escape(display)
        + (r"\n" + re.escape(name) if name != display else "")
        + r"\n-+\n(.*?)(?=^={10,}|^Ran \d+ tests? in |\Z)",
        content,
    )
    if not section or not re.search(r"(?m)^AssertionError(?:$|:)", section[1]):
        return None
    native, present = get_logs_eval(spec, log_path)
    if not present:
        return None
    if not (native.get(name) == "FAILED" and re.search(r"(?m)^" + re.escape(name) + r" \.\.\. FAIL$", content)):
        # Django may flush buffered database startup output between the verbose case name and its FAIL.
        # The stock parser indexes its independent "FAIL: method (class)" header under the bare method.
        method = name.split(" (", 1)[0]
        marker = re.escape(name) + r" \.\.\. Testing against Django installed in [^\n]+\n"
        split = re.search(r"(?ms)^" + marker + r"(.*?)^FAIL\n", content)
        if (
            display != name
            or " (" not in name
            or native.get(name) is not None
            or native.get(method) != "FAILED"
            or re.findall(r"(?m)^FAIL: (.+)$", content) != [name]
            or not split
            or re.search(r"(?m)^.* \.\.\. |^(?:FAIL|ERROR|ok)$", split[1])
            or not re.search(r"(?m)^  File [^\n]+, in " + re.escape(method) + r"$", section[1])
        ):
            return None
    report = get_eval_report(spec, prediction, log_path, True)[spec.instance_id]
    if report.get("resolved") is not False or name not in report.get("tests_status", {}).get(groups[0], {}).get(
        "failure", []
    ):
        return None
    return name


def complete(spec, log_path, proof):
    content = common(spec, log_path, proof)
    if not content or proof.get("decision") != "native_full_suite" or proof.get("exitstatus") != 0:
        return False
    if (
        proof.get("collected_count") != proof["finished_count"]
        or proof.get("first_failure") is not None
        or not re.search(r"(?m)^OK(?: \([^\n)]*\))?\s*$", content)
    ):
        return False
    native, present = get_logs_eval(spec, log_path)
    required = set(spec.FAIL_TO_PASS + spec.PASS_TO_PASS)
    return (
        bool(required)
        and present
        and all(
            native.get(name) == "PASSED" and proof.get("observed", {}).get(name) in (None, {"call": "passed"})
            for name in required
        )
    )
