"""Prepare just the four sampled SWE fixtures and run their controls before generation."""

# ruff: noqa: PLC0415, T201

import argparse
import fcntl
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from competition.gemma12b.mixed_rl.pool import BASE, ROOT, catalog, digest, verify_group


class FixtureUnscorable(RuntimeError):
    """Native control evidence makes this specific issue ineligible in the current round."""


def control_disposition(task, *, fresh_since=None):
    """Only attribute a failure to a fixture when the source, image and control patch match."""
    from competition.gemma12b.mixed_rl import software_gym, software_reward

    iid = task["id"]
    try:
        if task["source"] == "swe_gym":
            row, pin = software_gym.source(iid)
            folder = software_gym.directory(iid)
        else:
            row, pin = software_reward.native_inputs(iid)
            folder = software_reward.asset_dir(iid)
    except (FileNotFoundError, KeyError, ValueError):
        return None
    if pin["dataset_revision"] != task["env"]["dataset_revision"]:
        return None
    for label, expected in (("positive", pin["positive_diff_sha256"]), ("negative", digest(b""))):
        path = folder / ("logs-" + label) / "native-receipt.json"
        if not path.is_file():
            continue
        record = json.loads(path.read_bytes())
        if record.get("binding") != pin or record.get("patch_sha256") != expected:
            continue
        if fresh_since is not None and path.stat().st_mtime_ns >= fresh_since and record.get("status") == "timeout":
            deadline = record.get("deadline", "source_test")
            return f"{iid} {label} control exceeded its {deadline} deadline ({record['source_timeout']} s)"
        if label != "positive" or record.get("native", {}).get("resolved") is not True:
            continue
        gate = record.get("gate", {})
        required = ("FAIL_TO_PASS", "PASS_TO_PASS")
        if task["source"] != "swe_smith" or gate.get("spec_sha256") != pin["gate_spec_sha256"]:
            continue
        outcomes = record["native"]["tests_status"]
        absent = {test for k in required for test in set(row[k]) - set(outcomes[k]["success"])}
        if absent and all(gate.get("observed", {}).get(t, {}).get("call") == "skipped" for t in absent):
            return f"{iid} gold control skipped {len(absent)} required tests"
    return None


def prepare(task):
    """Coalesce warmup and native controls across simultaneous attempts on the same issue."""
    locks = BASE / "software/preparation-locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / digest(task["id"].encode())).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _prepare(task)


def _prepare(task):
    from competition.gemma12b.mixed_rl.software_reward import is_ready

    uid = task["id"]
    if is_ready(task):
        return uid
    if reason := control_disposition(task):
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
    worker = ["bash", str(Path(__file__).with_name("software_worker.sh")), "--instance", uid]
    subprocess.run([*worker, "--warm-bounded"], check=True, cwd=ROOT, timeout=2100)
    started = time.time_ns()
    try:
        subprocess.run([*worker, "--controls"], check=True, cwd=ROOT, timeout=2100)
    except subprocess.CalledProcessError:
        if reason := control_disposition(task, fresh_since=started):
            raise FixtureUnscorable(reason) from None
        raise
    if not is_ready(task):
        raise RuntimeError(f"Native controls missing after preparation: {uid}")
    return uid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    release, rows = catalog()
    manifest = json.loads(args.round.read_bytes())
    if release != manifest["release"]:
        raise ValueError("Cannot warm a round from a different catalog")
    for group in manifest["groups"]:
        verify_group(manifest, group)
    selected = {g["id"] for g in manifest["groups"] if g["domain"] == "software"}
    targets = [r for r in rows if r["id"] in selected and r["domain"] == "software"]
    if len(targets) != len(selected) or not targets:
        raise ValueError("Round contains unknown or missing SWE fixtures")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for uid in pool.map(prepare, targets):
            print(uid, flush=True)
