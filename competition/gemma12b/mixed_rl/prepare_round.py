"""Prepare just the four sampled SWE fixtures and run their controls before generation."""

# ruff: noqa: PLC0415, T201

import argparse
import fcntl
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from competition.gemma12b.mixed_rl.pool import BASE, ROOT, atomic, canonical, catalog, digest, verify_group
from competition.gemma12b.mixed_rl.software_limits import NATIVE_TEST_SECONDS, patch_cpus
from competition.gemma12b.mixed_rl.software_reward import control_directory, grading_binding


class FixtureUnscorable(RuntimeError):
    """Native control evidence makes this specific issue ineligible in the current round."""


def record_timeout_exclusion_candidate(record):
    if record["deadline"] != "source_test" or record["timeout_seconds"] != NATIVE_TEST_SECONDS:
        return
    path = BASE / "software/swe-timeout-exclusion-candidates.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        header = "instance_id\tsource\tgold_timeout_seconds\n"
        lines = path.read_text().splitlines()[1:] if path.exists() else []
        candidates = {line.split("\t", 1)[0]: line for line in lines}
        candidates[record["id"]] = f'{record["id"]}\t{record["source"]}\t{NATIVE_TEST_SECONDS}'
        atomic(path, (header + "".join(line + "\n" for line in sorted(candidates.values()))).encode())


def archive_gold_timeout(task, pin, fixture_dir, receipt_path, raw):
    """Preserve a verified positive-control timeout independently of future calibrations."""
    receipt = json.loads(raw)
    gold = fixture_dir / "positive.diff"
    expected_path = control_directory(fixture_dir) / "logs-positive/native-receipt.json"
    deadline, seconds = receipt.get("deadline", "source_test"), receipt.get("source_timeout")
    if (
        receipt_path != expected_path
        or receipt.get("status") != "timeout"
        or receipt.get("binding") != pin
        or pin["dataset_revision"] != task["env"]["dataset_revision"]
        or receipt.get("patch_sha256") != pin["positive_diff_sha256"]
        or deadline not in {"source_test", "whole_case"}
        or type(seconds) is not int
        or seconds <= 0
        or not gold.is_file()
        or digest(gold.read_bytes()) != pin["positive_diff_sha256"]
    ):
        return None
    report_sha = digest(raw)
    folder = BASE / "software/gold-timeouts" / report_sha
    archived = folder / "native-receipt.json"
    record = {
        "id": task["id"],
        "source": task["source"],
        "dataset_revision": pin["dataset_revision"],
        "fixture_sha256": pin["fixture_sha256"],
        "gold_sha256": pin["positive_diff_sha256"],
        "report_sha256": report_sha,
        "deadline": deadline,
        "timeout_seconds": seconds,
        "receipt": str(archived.relative_to(ROOT)),
        "original_receipt": str(receipt_path.relative_to(ROOT)),
        "grading_resources": pin.get("grading_resources", {"cpus": 2, "memory_gib": 4, "guest_cpus": 4}),
    }
    atomic(archived, raw)
    atomic(folder / "record.json", canonical(record))
    record_timeout_exclusion_candidate(record)
    return record


def reverted_gold_file(folder, pin, node):
    """Identify a required inline test whose file was restored after applying the gold patch."""
    file, separator, _ = node.partition("::")
    if not separator:
        return None
    try:
        gold = (folder / "positive.diff").read_bytes()
        log = (control_directory(folder) / "logs-positive/run_instance.log").read_text()
    except FileNotFoundError:
        return None
    if digest(gold) != pin["positive_diff_sha256"] or f"+++ b/{file}".encode() not in gold.splitlines():
        return None
    marker = " - INFO - Reverted changes to test files in container: "
    if any(marker in line and file in line.split(marker, 1)[1].split() for line in log.splitlines()):
        return file
    return None


def control_disposition(task, *, fresh_since=None):
    """Only attribute a failure to a fixture when the source, image and control patch match."""
    from competition.gemma12b.mixed_rl import software_gym, software_reward

    iid = task["id"]
    try:
        if task["source"] == "swe_gym":
            _, pin = software_gym.source(iid)
            pin = grading_binding(pin)
            fixture_dir = software_gym.directory(iid)
        else:
            row, pin = software_reward.native_inputs(iid)
            fixture_dir = software_reward.asset_dir(iid)
        folder = control_directory(fixture_dir)
    except (FileNotFoundError, KeyError, ValueError):
        return None
    if pin["dataset_revision"] != task["env"]["dataset_revision"]:
        return None
    if task["source"] == "swe_smith" and (missing := software_reward.deleted_actor_sources(iid, row, pin)):
        return f"{iid} test removal deleted Python implementation files from the actor checkout: {missing}"
    for label, expected in (("positive", pin["positive_diff_sha256"]), ("negative", digest(b""))):
        path = folder / ("logs-" + label) / "native-receipt.json"
        if not path.is_file():
            continue
        raw = path.read_bytes()
        record = json.loads(raw)
        if record.get("binding") != pin or record.get("patch_sha256") != expected:
            continue
        if label == "positive" and task["source"] == "swe_smith" and record.get("status") == "completed":
            native = record.get("native", {})
            gate = record.get("gate", {})
            if (
                native.get("resolved") is False
                and native.get("patch_exists")
                and gate.get("spec_sha256") == pin["gate_spec_sha256"]
            ):
                failures = native.get("tests_status", {}).get("FAIL_TO_PASS", {}).get("failure", [])
                required_missing = set(failures) & set(row["FAIL_TO_PASS"])
                if (
                    required_missing
                    and gate.get("exitstatus") == 0
                    and gate.get("fallback_reason") == "required_collection_incomplete_or_ambiguous"
                ):
                    return (
                        f"{iid} gold control passed pytest but the native grader missed "
                        f"{len(required_missing)} required F2P IDs"
                    )
                node = gate.get("first_failure")
                if (
                    gate.get("decision") == "required_failure"
                    and node in required_missing
                    and (file := reverted_gold_file(fixture_dir, pin, node))
                ):
                    return f"{iid} native grader restored {file} after applying the gold patch"
        if fresh_since is not None and path.stat().st_mtime_ns >= fresh_since and record.get("status") == "timeout":
            deadline = record.get("deadline", "source_test")
            if deadline == "source_test" and record["source_timeout"] != NATIVE_TEST_SECONDS:
                continue
            if label == "positive":
                archive_gold_timeout(task, pin, fixture_dir, path, raw)
            return f"{iid} {label} control exceeded its {deadline} deadline ({record['source_timeout']} s)"
    return None


def prepare(task, *, warm_snapshot=True, gold_first=False):
    """Coalesce warmup and native controls across simultaneous attempts on the same issue."""
    requested_at = time.time_ns()
    locks = BASE / "software/preparation-locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / digest(task["id"].encode())).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        uid = _prepare(task, warm_snapshot=warm_snapshot, gold_first=gold_first, requested_at=requested_at)
        if patch_cpus() == 2 and uid == "pandas-dev__pandas.95280573.func_pm_ctrl_shuffle__bvaujk44":
            from competition.gemma12b.mixed_rl import software_reward, software_selection

            _, pin = software_reward.native_inputs(uid)
            if pin.get("fixture_sha256") == software_selection.FIXTURE and not software_selection.approved(
                software_reward.asset_dir(uid), pin
            ):
                worker = Path(__file__).with_name("software_worker.sh")
                try:
                    subprocess.run(
                        ["bash", str(worker), "--instance", uid, "--verify-required-selection"],
                        check=True,
                        cwd=ROOT,
                        timeout=2100,
                    )
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                    print(
                        f"Full native tests remain active after optional selector comparison failed: {exc}", flush=True
                    )
        return uid


def _prepare(task, *, warm_snapshot=True, gold_first=False, requested_at=None):
    from competition.gemma12b.mixed_rl.software_reward import is_ready, restore_verified_controls

    uid = task["id"]
    if is_ready(task) or restore_verified_controls(task):
        return uid
    if reason := control_disposition(task, fresh_since=requested_at):
        raise FixtureUnscorable(reason)
    module = {"swe_gym": "software_gym", "swe_smith": "software_smith"}[task["source"]]
    command = [
        str(ROOT / "private_record/.venv-swe/bin/python"),
        "-m",
        "competition.gemma12b.mixed_rl." + module,
        "--instance",
        uid,
    ]
    if task["source"] == "swe_gym":
        command.append("--prepare")
    subprocess.run(command, check=True, cwd=ROOT, timeout=3600)
    if reason := control_disposition(task):
        raise FixtureUnscorable(reason)
    worker = ["bash", str(Path(__file__).with_name("software_worker.sh")), "--instance", uid]
    if warm_snapshot:
        try:
            subprocess.run([*worker, "--warm-bounded"], check=True, cwd=ROOT, timeout=2100)
        except subprocess.CalledProcessError as exc:
            if exc.returncode != 75:
                raise
            print(f"Optional warm snapshot unavailable for {uid}. Running native controls.", flush=True)
    started = time.time_ns()
    controls = [*worker, "--controls"]
    if gold_first and task["source"] == "swe_gym":
        controls.append("--gold-first")
    try:
        subprocess.run(controls, check=True, cwd=ROOT, timeout=2100)
    except subprocess.CalledProcessError:
        if reason := control_disposition(task, fresh_since=started):
            raise FixtureUnscorable(reason) from None
        raise
    # Both native workers validate their saved controls before returning success.
    # Use that verdict, which shares the observer version that produced the receipts.
    return uid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    manifest = json.loads(args.round.read_bytes())
    _, rows = catalog(manifest["release"])
    for group in manifest["groups"]:
        verify_group(manifest, group)
    selected = {g["id"] for g in manifest["groups"] if g["domain"] == "software"}
    targets = [r for r in rows if r["id"] in selected and r["domain"] == "software"]
    if len(targets) != len(selected) or not targets:
        raise ValueError("Round contains unknown or missing SWE fixtures")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for uid in pool.map(prepare, targets):
            print(uid, flush=True)
