"""Grade final diffs from one issue inside one warm guest, checking cached receipts before reuse."""

import fcntl
import json
import os
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from competition.gemma12b.mixed_rl.pool import BASE, ROOT, atomic, canonical, digest
from competition.gemma12b.mixed_rl.software_gym import directory as gym_directory
from competition.gemma12b.mixed_rl.software_reward import asset_dir, grade

WORKER = Path(__file__).with_name("software_worker.sh")


def checked(task, patch, data):
    record = json.loads(data)
    if record["patch"] != patch:
        raise ValueError("Receipt belongs to a different patch")
    return grade(task, record)


def run_worker(uid, jobs, timeout, guest_socket=None):
    cmd = ["bash", str(WORKER)]
    if guest_socket is not None:
        cmd += ["--reuse-guest", str(guest_socket)]
    cmd += ["--instance", uid, "--batch", str(jobs)]
    with jobs.with_name("worker.log").open("wb") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            raise


def run_jobs(uid, work, jobs, guest_socket):
    work.mkdir(exist_ok=True)
    spec = work / "jobs.jsonl"
    spec.write_text("".join(json.dumps(job) + "\n" for job in jobs))
    return run_worker(uid, spec, timeout=900 + 600 * len(jobs), guest_socket=guest_socket)


def grade_batch(uid, work, jobs, guest_socket):
    if len(jobs) < 4 or guest_socket is None:
        return run_jobs(uid, work, jobs, guest_socket)
    primary, secondary = jobs[::2], jobs[1::2]
    with ThreadPoolExecutor(1) as pool:
        extra = pool.submit(run_jobs, uid, work / "extra", secondary, None)
        status = run_jobs(uid, work, primary, guest_socket)
        spare_status = extra.result()
    if spare_status == 75:
        # The worker pool was occupied. These jobs can still use the original issue guest.
        spare_status = run_jobs(uid, work / "retry", secondary, guest_socket)
    return status or spare_status


def retain_diagnostics(folder, receipt):
    source = receipt.with_name("logs-" + receipt.stem)
    for name in ("native-receipt.json", "test_output.txt", "run_instance.log"):
        path = source / name
        if path.is_file() and path.stat().st_size <= 2 * 1024**2:
            atomic(folder / "diagnostics" / receipt.stem / name, path.read_bytes())


def grade_patches(task, patches, *, guest_socket=None):
    """Return aligned raw rewards. An incomplete batch invalidates its on-policy group."""
    if not patches:
        return []
    uid = task["id"]
    folder = BASE / "software/patch-cache" / digest(canonical([uid, task["env"]["dataset_revision"]]))
    folder.mkdir(parents=True, exist_ok=True)
    results = {}
    with (folder / "worker.lock").open("a") as lock, TemporaryDirectory() as temp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        work = Path(temp)
        jobs = []
        for patch in dict.fromkeys(patches):
            h = digest(patch.encode())
            cached = folder / (h + ".json")
            source = cached
            if not patch and not cached.is_file():
                controls = gym_directory(uid) if task["source"] == "swe_gym" else asset_dir(uid)
                source = controls / "negative.json"
            if source.is_file():
                try:
                    data = source.read_bytes()
                    results[patch] = checked(task, patch, data)
                    if source != cached:
                        atomic(cached, data)
                    continue
                except (ValueError, KeyError):
                    pass
            path = work / (h + ".diff")
            path.write_bytes(patch.encode())
            jobs.append({"patch": str(path), "receipt": str(work / (h + ".json"))})
        if jobs:
            status = grade_batch(uid, work, jobs, guest_socket)
            for job in jobs:
                receipt = Path(job["receipt"])
                if receipt.is_file():
                    data = receipt.read_bytes()
                    patch = Path(job["patch"]).read_bytes().decode()
                    results[patch] = checked(task, patch, data)
                    atomic(folder / receipt.name, data)
                else:
                    retain_diagnostics(folder, receipt)
            if status or len(results) != len(set(patches)):
                raise RuntimeError(f"Native SWE batch incomplete for {uid} (worker exit {status})")
    return [results[p] for p in patches]
