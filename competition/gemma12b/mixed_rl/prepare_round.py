"""Prepare just the four sampled SWE fixtures and run their controls before generation."""

# ruff: noqa: PLC0415, T201

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from competition.gemma12b.mixed_rl.pool import ROOT, catalog, verify_group


def prepare(task):
    from competition.gemma12b.mixed_rl.software_reward import is_ready

    uid = task["id"]
    if is_ready(task):
        return uid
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
    subprocess.run([*worker, "--controls"], check=True, cwd=ROOT, timeout=2100)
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
