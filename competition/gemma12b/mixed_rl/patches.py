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
from competition.gemma12b.mixed_rl.software_gym import source as gym_source
from competition.gemma12b.mixed_rl.software_limits import guest_cpus, patch_cpus
from competition.gemma12b.mixed_rl.software_reward import (
    asset_dir,
    control_directory,
    grade,
    grading_binding,
    native_inputs,
)

WORKER = Path(__file__).with_name("software_worker.sh")


class SWETestTimeout(RuntimeError):
    """A bound native test deadline invalidated the issue for this round."""

    def __init__(self, uid, proof):
        deadline = proof.get("deadline", "source_test")
        super().__init__(
            f"{uid} patch {proof['patch_sha256'][:12]} exceeded its {deadline} deadline ({proof['source_timeout']} s)"
        )


def timeout_proof(task, path, patch_hashes):
    try:
        proof = json.loads(path.read_bytes())
        if (
            not isinstance(proof, dict)
            or proof.get("status") != "timeout"
            or proof.get("patch_sha256") not in patch_hashes
            or type(proof.get("source_timeout")) is not int
            or proof["source_timeout"] <= 0
            or proof.get("deadline", "source_test") not in {"whole_case", "source_test"}
        ):
            return None
        if task["source"] == "swe_gym":
            _, binding = gym_source(task["id"])
            binding = grading_binding(binding)
        else:
            _, binding = native_inputs(task["id"])
        if proof.get("binding") == binding and binding["dataset_revision"] == task["env"]["dataset_revision"]:
            return proof
    except (KeyError, OSError, TypeError, ValueError):
        pass
    return None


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


def grade_patches(task, patches, *, guest_socket=None, round_folder=None):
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
    key = digest(canonical(identity))
    folder = BASE / "software/patch-cache" / key
    timeout_path = round_folder / "swe-timeouts" / f"{key}.json" if round_folder is not None else None
    folder.mkdir(parents=True, exist_ok=True)
    results = {}
    with (folder / "worker.lock").open("a") as lock, TemporaryDirectory() as temp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        distinct = {patch: digest(patch.encode()) for patch in dict.fromkeys(patches)}
        if timeout_path is not None and (proof := timeout_proof(task, timeout_path, set(distinct.values()))):
            raise SWETestTimeout(uid, proof)
        work = Path(temp)
        jobs = []
        for patch, h in distinct.items():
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
            timed_out = None
            for job in jobs:
                receipt = Path(job["receipt"])
                if receipt.is_file():
                    data = receipt.read_bytes()
                    patch = Path(job["patch"]).read_bytes().decode()
                    results[patch] = checked(task, patch, data)
                    atomic(folder / receipt.name, data)
                else:
                    retain_diagnostics(folder, receipt)
                    native = receipt.with_name("logs-" + receipt.stem) / "native-receipt.json"
                    timed_out = timed_out or timeout_proof(task, native, {receipt.stem})
            if timed_out is not None:
                if timeout_path is not None:
                    atomic(timeout_path, canonical(timed_out))
                retain_worker_log(folder, spec, jobs)
                raise SWETestTimeout(uid, timed_out)
            if status or len(results) != len(distinct):
                retain_worker_log(folder, spec, jobs)
                raise RuntimeError(f"Native SWE batch incomplete for {uid} (worker exit {status})")
    return [results[p] for p in patches]
