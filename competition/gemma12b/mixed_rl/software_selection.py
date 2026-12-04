"""Verify full versus required-only native controls before using the shorter pandas SQL run."""

import json
from pathlib import Path

from competition.gemma12b.mixed_rl.pool import atomic, canonical, digest

PLUGIN = Path(__file__).with_name("software_pytest_required.py")
FIXTURE = "d1b9f229ef9c7db7f074ec6aeaef52e60ce5a9f28c1b36dcf0a5116a591cc07d"


def identity(folder, pin):
    return {
        "binding": pin,
        "selector_sha256": digest(PLUGIN.read_bytes()),
        "full_controls_sha256": digest((folder / "controls.json").read_bytes()),
    }


def approved(folder, pin):
    file = folder / "selected-native-controls" / "equivalence.json"
    if pin.get("fixture_sha256") != FIXTURE or not file.is_file() or not (folder / "controls.json").is_file():
        return False
    try:
        receipt = json.loads(file.read_bytes())
        return receipt.get("identity") == identity(folder, pin) and all(
            digest((file.parent / (tag + ".json")).read_bytes()) == receipt["reduced_receipts"][tag]
            for tag in ("negative", "positive")
        )
    except (OSError, KeyError, ValueError):
        return False


def observed(report, row):
    gates = report["gate"]["observed"]
    states = report["native"]["tests_status"]
    comparison = {}
    for group in ("FAIL_TO_PASS", "PASS_TO_PASS"):
        passed, failed = set(states[group]["success"]), set(states[group]["failure"])
        required = set(row[group])
        if passed & failed or passed | failed != required:
            raise ValueError(f"Incomplete native controls for {group}")
        for node in required:
            phases = gates.get(node, {})
            if set(phases) != {"setup", "call", "teardown"}:
                raise ValueError(f"Incomplete phase observation at {node}")
            comparison[node] = ["passed" if node in passed else "failed", phases]
    return comparison


def verify(folder, row, pin, native_run):
    if pin.get("fixture_sha256") != FIXTURE:
        raise ValueError("Required-only comparison is enabled only for the pinned pandas SQL fixture")
    dest = folder / "selected-native-controls"
    dest.mkdir(exist_ok=True)
    receipt = {"identity": identity(folder, pin), "reduced_receipts": {}, "per_node_sha256": {}}
    for tag, patch in (("positive", "positive.diff"), ("negative", "empty.diff")):
        native_run(row["instance_id"], folder / patch, dest / (tag + ".json"), control_run=True, select_required=True)
        raw = (dest / (tag + ".json")).read_bytes()
        full = json.loads((folder / (tag + ".json")).read_bytes())
        reduced = json.loads(raw)
        if (
            full["report"]["binding"] != pin
            or reduced["report"]["binding"] != pin
            or full["patch_sha256"] != reduced["patch_sha256"]
        ):
            raise ValueError("Control comparison inputs changed")
        comparison = observed(full["report"], row)
        if full["report"]["native"]["resolved"] != reduced["report"]["native"]["resolved"] or comparison != observed(
            reduced["report"], row
        ):
            raise ValueError(f"Native required-node verdicts or phases differ for {tag}")
        receipt["reduced_receipts"][tag] = digest(raw)
        receipt["per_node_sha256"][tag] = digest(canonical(comparison))
    atomic(dest / "equivalence.json", canonical(receipt))
