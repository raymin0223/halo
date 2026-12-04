"""Honor environment skips shared with the bound native gold control."""

import copy
import json

import pytest

from competition.gemma12b.mixed_rl import software_reward as rewards


@pytest.fixture
def graded(tmp_path, monkeypatch):
    pin = {"dataset_revision": "rev", "positive_diff_sha256": rewards.digest(b"gold"), "gate_spec_sha256": "spec"}
    row = {"FAIL_TO_PASS": ["bug"], "PASS_TO_PASS": ["works", "optional"]}
    task = {"id": "issue", "source": "swe_smith", "env": {"dataset_revision": "rev"}}
    monkeypatch.setattr(rewards, "native_inputs", lambda _: (row, pin))
    monkeypatch.setattr(rewards, "asset_dir", lambda _: tmp_path)
    report = {
        "binding": pin,
        "patch_sha256": pin["positive_diff_sha256"],
        "status": "completed",
        "native": {
            "resolved": True,
            "patch_exists": True,
            "tests_status": {
                "FAIL_TO_PASS": {"success": ["bug"], "failure": []},
                "PASS_TO_PASS": {"success": ["works"], "failure": []},
            },
        },
        "gate": {
            "decision": "native_full_suite",
            "exitstatus": 0,
            "spec_sha256": "spec",
            "observed": {"optional": {"setup": "passed", "call": "skipped", "teardown": "passed"}},
        },
    }
    folder = tmp_path / "logs-positive"
    folder.mkdir()
    (folder / "native-receipt.json").write_text(json.dumps(report))
    candidate = copy.deepcopy(report)
    candidate["patch_sha256"] = rewards.digest(b"fix")
    return task, {"patch": "fix", "patch_sha256": candidate["patch_sha256"], "report": candidate}


def test_native_pass_with_preexisting_regression_skip(graded):
    assert rewards.adjudicate(*graded) == 1


@pytest.mark.parametrize("change", ["new_skip", "missing_proof", "skipped_bug", "other_gold", "failed_test"])
def test_incomplete_evidence_cannot_earn_native_pass(graded, tmp_path, change):
    task, evidence = graded
    report = evidence["report"]
    if change == "new_skip":
        report["native"]["tests_status"]["PASS_TO_PASS"]["success"] = []
        report["gate"]["observed"]["works"] = report["gate"]["observed"]["optional"]
    elif change == "missing_proof":
        report["gate"]["observed"].clear()
    elif change == "skipped_bug":
        report["native"]["tests_status"]["FAIL_TO_PASS"]["success"] = []
        report["gate"]["observed"]["bug"] = report["gate"]["observed"]["optional"]
    elif change == "other_gold":
        path = tmp_path / "logs-positive/native-receipt.json"
        data = json.loads(path.read_bytes())
        data["patch_sha256"] = "another control"
        path.write_text(json.dumps(data))
    else:
        report["native"]["tests_status"]["PASS_TO_PASS"]["failure"] = ["works"]
    with pytest.raises(ValueError, match="Incomplete successful"):
        rewards.adjudicate(task, evidence)
