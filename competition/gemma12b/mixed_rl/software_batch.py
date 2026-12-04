"""Grade a same-issue batch inside one warm worker; each patch gets a fresh isolated container."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", required=True)
    parser.add_argument(
        "--batch", type=Path, required=True, help="JSONL records with absolute patch and receipt paths"
    )
    args = parser.parse_args()
    if not os.environ.get("DOCKER_HOST", "").startswith("unix:///tmp/halo-swe-"):
        raise ValueError("Use software_worker.sh to start a private guest")
    jobs, planned = [], set()
    for line in args.batch.read_text().splitlines():
        job = json.loads(line)
        patch, receipt = Path(job["patch"]), Path(job["receipt"])
        if not patch.is_absolute() or not patch.is_file() or not receipt.is_absolute() or receipt in planned:
            raise ValueError("Missing patch, relative path, or repeated output path")
        planned.add(receipt)
        jobs.append((patch, receipt))
    # The outer scheduler owns the eight slots. Run failed/duplicate retries in fresh containers.
    by_patch = {}
    failed = []
    for patch, receipt in jobs:
        raw = patch.read_bytes()
        if raw in by_patch:
            tmp = receipt.with_suffix(receipt.suffix + ".tmp")
            tmp.write_bytes(by_patch[raw].read_bytes())
            tmp.replace(receipt)
            continue
        module = (
            "software_gym"
            if args.instance.rsplit("-", 1)[-1].isdigit() and "." not in args.instance
            else "software_native"
        )
        cmd = [
            sys.executable,
            "-m",
            "competition.gemma12b.mixed_rl." + module,
            "--instance",
            args.instance,
            str(patch),
            str(receipt),
        ]
        result = subprocess.run(cmd)
        if result.returncode == 0:
            by_patch[raw] = receipt
        else:
            failed.append(str(patch))
    if failed:
        raise SystemExit(f"Unresolved receipts for {len(failed)} patches")


if __name__ == "__main__":
    main()
