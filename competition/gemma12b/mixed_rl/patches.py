"""Grade final diffs from one issue inside one warm guest, checking cached receipts before reuse."""

import fcntl
import json
import os
import signal
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from competition.gemma12b.mixed_rl.pool import BASE, ROOT, atomic, canonical, digest
from competition.gemma12b.mixed_rl.software_gym import directory as gym_directory
from competition.gemma12b.mixed_rl.software_limits import guest_cpus, patch_cpus
from competition.gemma12b.mixed_rl.software_reward import asset_dir, control_directory, grade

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


def retain_diagnostics(folder, receipt):
    source = receipt.with_name("logs-" + receipt.stem)
    for name in ("native-receipt.json", "test_output.txt", "run_instance.log"):
        path = source / name
        if path.is_file() and path.stat().st_size <= 2 * 1024**2:
            atomic(folder / "diagnostics" / receipt.stem / name, path.read_bytes())


def retain_worker_log(folder, spec, jobs):
    log = spec.with_name("worker.log")
    if log.is_file():
        key = digest(canonical(sorted(Path(job["receipt"]).stem for job in jobs)))
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 32 * 1024))
            atomic(folder / "diagnostics" / "batches" / f"{key}.log", stream.read())


def grade_patches(task, patches, *, guest_socket=None):
    """Return aligned raw rewards. An incomplete batch invalidates its on-policy group."""
    if not patches:
        return []
    uid = task["id"]
    identity = [uid, task["env"]["dataset_revision"]]
    cpus = patch_cpus()
    if cpus != 2:
        identity.append(cpus)
    guest = guest_cpus()
    if guest != 4:
        identity.append(guest)
    folder = BASE / "software/patch-cache" / digest(canonical(identity))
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
                source = control_directory(controls) / "negative.json"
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
            spec = work / "jobs.jsonl"
            spec.write_text("".join(json.dumps(job) + "\n" for job in jobs))
            try:
                status = run_worker(uid, spec, timeout=900 + 600 * len(jobs), guest_socket=guest_socket)
            except subprocess.TimeoutExpired:
                retain_worker_log(folder, spec, jobs)
                raise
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
                retain_worker_log(folder, spec, jobs)
                raise RuntimeError(f"Native SWE batch incomplete for {uid} (worker exit {status})")
    return [results[p] for p in patches]
