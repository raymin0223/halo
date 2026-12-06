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
from competition.gemma12b.mixed_rl.software_limits import NATIVE_TEST_SECONDS, guest_cpus, patch_cpus
from competition.gemma12b.mixed_rl.software_reward import (
    asset_dir,
    control_directory,
    grade,
    grading_binding,
    native_inputs,
)

WORKER = Path(__file__).with_name("software_worker.sh")


class SWETestTimeout(RuntimeError):
    """A bound native deadline left a patch ungraded for this round."""

    def __init__(self, uid, proof):
        deadline = proof.get("deadline", "source_test")
        super().__init__(
            f"{uid} patch {proof['patch_sha256'][:12]} exceeded its {deadline} deadline ({proof['source_timeout']} s)"
        )


class IncompleteSWEBatch(RuntimeError):
    """A normal batch exit left some patches without a verifiable outcome."""

    def __init__(self, message, outcomes):
        super().__init__(message)
        self.outcomes = outcomes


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


def grade_patches(task, patches, *, guest_socket=None, round_folder=None, allow_timeouts=False):
    """Return aligned raw rewards, optionally using None for proven patch timeouts."""
    if not patches:
        return []
    uid = task["id"]
    identity = [uid, task["env"]["dataset_revision"], NATIVE_TEST_SECONDS]
    cpus = patch_cpus()
    if cpus != 2:
        identity.append(cpus)
    guest = guest_cpus()
    if guest != 4:
        identity.append(guest)
    key = digest(canonical(identity))
    folder = BASE / "software/patch-cache" / key
    timeout_dir = round_folder / "swe-timeouts" / key if round_folder is not None else None
    folder.mkdir(parents=True, exist_ok=True)
    results = {}
    with (folder / "worker.lock").open("a") as lock, TemporaryDirectory() as temp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        distinct = {patch: digest(patch.encode()) for patch in dict.fromkeys(patches)}
        timeouts = {}
        if timeout_dir is not None:
            # Earlier warmups stored one proof per issue.
            if proof := timeout_proof(task, timeout_dir.with_suffix(".json"), set(distinct.values())):
                timeouts[proof["patch_sha256"]] = proof
            for h in distinct.values():
                if h not in timeouts and (proof := timeout_proof(task, timeout_dir / f"{h}.json", {h})):
                    timeouts[h] = proof
        if timeouts and not allow_timeouts:
            raise SWETestTimeout(uid, next(iter(timeouts.values())))
        work = Path(temp)
        jobs = []
        for patch, h in distinct.items():
            if h in timeouts:
                continue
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
                except (ValueError, KeyError, TypeError):
                    pass
            diagnostic = folder / "diagnostics" / h / "native-receipt.json"
            if diagnostic.is_file():
                try:
                    report = json.loads(diagnostic.read_bytes())
                    receipt = canonical({"patch": patch, "patch_sha256": h, "report": report})
                    results[patch] = checked(task, patch, receipt)
                except (ValueError, KeyError, TypeError):
                    pass
                else:
                    atomic(cached, receipt)
                    continue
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
            batch_timeouts = {}
            for job in jobs:
                receipt = Path(job["receipt"])
                if receipt.is_file():
                    patch = Path(job["patch"]).read_bytes().decode()
                    data = receipt.read_bytes()
                    try:
                        results[patch] = checked(task, patch, data)
                    except (KeyError, TypeError, ValueError):
                        retain_diagnostics(folder, receipt)
                        continue
                    atomic(folder / receipt.name, data)
                else:
                    retain_diagnostics(folder, receipt)
                    native = receipt.with_name("logs-" + receipt.stem) / "native-receipt.json"
                    if proof := timeout_proof(task, native, {receipt.stem}):
                        batch_timeouts[receipt.stem] = proof
                        if timeout_dir is not None:
                            atomic(timeout_dir / receipt.name, canonical(proof))
            timeouts.update(batch_timeouts)
            # The batch worker exits 1 when a native run has an unresolved receipt.
            expected_exit = status == 0 or (status == 1 and batch_timeouts)
            incomplete = not expected_exit or len(results) + len(timeouts) != len(distinct)
            if incomplete or batch_timeouts:
                retain_worker_log(folder, spec, jobs)
            if incomplete:
                message = f"Native SWE batch incomplete for {uid} (worker exit {status})"
                if status in (0, 1) and len(results) + len(timeouts) < len(distinct):
                    outcomes = {
                        i: None if distinct[p] in timeouts else results[p]
                        for i, p in enumerate(patches)
                        if p in results or distinct[p] in timeouts
                    }
                    raise IncompleteSWEBatch(message, outcomes)
                raise RuntimeError(message)
            if batch_timeouts and not allow_timeouts:
                raise SWETestTimeout(uid, next(iter(batch_timeouts.values())))
    return [None if distinct[p] in timeouts else results[p] for p in patches]
