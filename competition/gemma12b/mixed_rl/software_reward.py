"""Score controller-owned final-patch receipts from the isolated SWE native grader."""

# Native plugins and their incompatible SWE harnesses are imported only in their isolated worker.
# ruff: noqa: PLC0415

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from competition.gemma12b.mixed_rl import software_evidence

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "private_record/phase1/jobs/smith-prettytable-grader-20261204"
FIXTURE_ID = "prettytable__prettytable.ca90b055.combine_file__9f0r8icw"


def digest(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def fixture():
    raw = (FIXTURE / "fixture.json").read_bytes()
    row = json.loads(raw)[0]
    control = json.loads((FIXTURE / "results.json").read_bytes())
    ordered = json.loads((FIXTURE / "ordered-gate-results.json").read_bytes())
    if (
        row["instance_id"] != FIXTURE_ID
        or not control["complete"]
        or not ordered["complete"]
        or control["issue"] != FIXTURE_ID
        or ordered["fixture"] != FIXTURE_ID
        or digest(raw) != control["fixture_sha256"]
        or [case["native_status"] for case in ordered["cases"]]
        != [{"status": "completed", "resolved": False}, {"status": "completed", "resolved": True}]
    ):
        raise ValueError("Native controls are incomplete or disagree with the pinned fixture")
    return row, control, ordered


def legacy_binding():
    _, control, ordered = fixture()
    return {
        "instance_id": FIXTURE_ID,
        "source": "swe_smith",
        "dataset_revision": control["dataset_revision"],
        "base_commit": control["bug_commit_with_tests"],
        "agent_base_commit": control["issue_branch_head"],
        "image_id": control["private_grading_image_id"],
        "fixture_sha256": control["fixture_sha256"],
        "harness_revision": control["harness_revision"],
        "plugin_sha256": ordered["plugin_sha256"],
        "gate_spec_sha256": ordered["gate_spec_sha256"],
    }


FAMILY = ROOT / "private_record/phase1/mixed-rl/software/prettytable"


def asset_dir(iid):
    if not iid or not all(c.isalnum() or c in "._-" for c in iid) or iid.startswith("."):
        raise ValueError("Invalid Smith task ID")
    return (FAMILY if iid.startswith("prettytable__prettytable.ca90b055.") else FAMILY.parent / "smith-fixtures") / iid


def bundle_for(iid):
    path = asset_dir(iid)
    return (FAMILY if path.parent == FAMILY else path) / "fixture.bundle"


def staged(iid):
    path = asset_dir(iid)
    raw = (path / "fixture.json").read_bytes()
    pin = json.loads((path / "binding.json").read_bytes())
    row = json.loads(raw)[0]
    if (
        row["instance_id"] != iid
        or pin["instance_id"] != iid
        or digest(raw) != pin["fixture_sha256"]
        or digest(bundle_for(iid).read_bytes()) != pin["branch_bundle_sha256"]
    ):
        raise ValueError("Prepared fixture changed since admission")
    return row, pin


def native_inputs(iid):
    row, pin = staged(iid)
    spec = json.dumps(
        {"fail_to_pass": row["FAIL_TO_PASS"], "pass_to_pass": row["PASS_TO_PASS"], "order_verified": True}
    ).encode()
    base = legacy_binding()
    return row, {**base, "image_id": fixture()[1]["loaded_daemon_image_id"], **pin, "gate_spec_sha256": digest(spec)}


def has_controls(iid):
    path = asset_dir(iid) / "controls.json"
    if not path.is_file():
        return False
    receipt = json.loads(path.read_bytes())
    _, expected = native_inputs(iid)
    if receipt["binding"] != expected:
        return False
    task = {"id": iid, "source": "swe_smith", "env": {"dataset_revision": expected["dataset_revision"]}}
    for label, score, patch_hash in (
        ("negative", 0.0, digest(b"")),
        ("positive", 1.0, expected["positive_diff_sha256"]),
    ):
        data = (path.parent / (label + ".json")).read_bytes()
        if digest(data) != receipt[label + "_sha256"]:
            return False
        evidence = json.loads(data)
        if evidence["patch_sha256"] != patch_hash or adjudicate(task, evidence) != score:
            return False
    return True


def is_ready(task):
    """Recheck current native controls; a materialized pool can predate on-demand admission."""
    try:
        if task["source"] == "swe_gym":
            from competition.gemma12b.mixed_rl import software_gym

            return software_gym.has_controls(task["id"])
        return task["source"] == "swe_smith" and has_controls(task["id"])
    except (KeyError, OSError, ValueError, TypeError):
        return False


def grade(task, evidence):
    """Return raw 0/1 from controller-owned evidence or raise if the case remains ungradeable."""
    if not is_ready(task):
        raise ValueError("Native controls pending for this instance")
    if task["source"] == "swe_gym":
        from competition.gemma12b.mixed_rl import software_gym

        return software_gym.verdict(task, evidence)
    return adjudicate(task, evidence)


def adjudicate(task, evidence):
    """Validate a bound native receipt, including for the pre-admission controls themselves."""
    if task["source"] != "swe_smith":
        raise ValueError("This native adapter is for SWE-smith")
    row, expectation = native_inputs(task["id"])
    if task["env"]["dataset_revision"] != expectation["dataset_revision"]:
        raise ValueError("Task revision does not match the validated environment")
    patch_hash = digest(evidence["patch"].encode("utf-8"))
    if evidence["patch_sha256"] != patch_hash:
        raise ValueError("Final patch digest mismatch")
    report = evidence["report"]
    if report["binding"] != expectation or report["patch_sha256"] != patch_hash or report["status"] != "completed":
        raise ValueError("Mismatched or incomplete grader receipt")
    native, gate = report["native"], report["gate"]
    if gate.get("spec_sha256") != expectation["gate_spec_sha256"] or not native.get("patch_exists"):
        raise ValueError("Missing required native evidence")
    required = {name: set(row[name]) for name in ("FAIL_TO_PASS", "PASS_TO_PASS")}
    if native.get("resolved") is True:
        for name, ids in required.items():
            result = native["tests_status"][name]
            if set(result["success"]) != ids or result["failure"]:
                raise ValueError("Incomplete successful native report")
        return 1.0
    failed = gate.get("first_failure")
    if (
        native.get("resolved") is False
        and gate.get("decision") == "required_failure"
        and gate.get("exitstatus") == 1
        and gate.get("failure_exception") == "AssertionError"
        and not gate.get("fallback_reason")
        and failed in required["FAIL_TO_PASS"] | required["PASS_TO_PASS"]
        and gate["observed"].get(failed) == {"setup": "passed", "call": "failed", "teardown": "passed"}
    ):
        return 0.0
    actual = software_evidence.failures(report.get("actual_failures"), expectation["gate_spec_sha256"])
    if native.get("resolved") is False and any(
        actual.intersection(required[key], native["tests_status"][key]["failure"]) for key in required
    ):
        return 0.0
    raise ValueError("No confirmed required assertion failure or complete native pass")
