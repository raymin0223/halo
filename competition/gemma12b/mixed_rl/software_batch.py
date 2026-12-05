"""Grade a same-issue batch inside one warm worker; each patch gets a fresh isolated container."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory


def run_local(iid, jobs):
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
            if iid.rsplit("-", 1)[-1].isdigit() and "." not in iid
            else "software_native"
        )
        cmd = [
            sys.executable,
            "-m",
            "competition.gemma12b.mixed_rl." + module,
            "--instance",
            iid,
            str(patch),
            str(receipt),
        ]
        result = subprocess.run(cmd)
        if result.returncode == 0:
            by_patch[raw] = receipt
        else:
            failed.append(str(patch))
    return bool(failed)


def run_extra(iid, jobs):
    with TemporaryDirectory(prefix="extra-", dir=jobs[0][1].parent) as temp:
        spec = Path(temp) / "jobs.jsonl"
        spec.write_text("".join(json.dumps({"patch": str(p), "receipt": str(r)}) + "\n" for p, r in jobs))
        worker = Path(__file__).with_name("software_worker.sh")
        return subprocess.run(["bash", str(worker), "--instance", iid, "--batch", str(spec)]).returncode


def grade_batch(iid, jobs, borrow_guest):
    if not borrow_guest or len(jobs) < 4 or len({p.read_bytes() for p, _ in jobs}) != len(jobs):
        return run_local(iid, jobs)
    with ThreadPoolExecutor(1) as pool:
        extra = pool.submit(run_extra, iid, jobs[1::2])
        status = run_local(iid, jobs[::2])
        spare_status = extra.result()
    if spare_status == 75:
        # The eight machine-wide slots were occupied; finish on the warm guest.
        spare_status = run_local(iid, jobs[1::2])
    return status or spare_status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--borrow-guest", action="store_true")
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
    if grade_batch(args.instance, jobs, args.borrow_guest):
        raise SystemExit("Native batch has unresolved patch receipts")


if __name__ == "__main__":
    main()
