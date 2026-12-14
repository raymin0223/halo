"""Watch one shared queue and run a disposable, local-only set of rollout replicas per policy."""

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from uuid import uuid4

from competition.gemma12b.mixed_rl import online
from competition.gemma12b.mixed_rl.gpu_guard import GpuGuard
from competition.gemma12b.mixed_rl.oprd_replay import policy_revision
from competition.gemma12b.mixed_rl.pool import ROOT, atomic, canonical, catalog, digest, verify_group
from competition.gemma12b.mixed_rl.rollout_queue import (
    HEARTBEAT_SECONDS,
    episode_key,
    fresh,
    is_long,
    queue_lock,
    staging,
)

logger = logging.getLogger(__name__)
STARTUP_TIMEOUT = 1500
EPISODE_TIMEOUT = 3 * 3600


def read_manifest(offer):
    manifest = json.loads((Path(offer["folder"]) / "round.json").read_bytes())
    if digest(canonical(manifest)) != offer["manifest_sha256"]:
        raise ValueError("Round manifest changed after publication")
    for group in manifest["groups"]:
        verify_group(manifest, group)
    return manifest


def select_work(manifest, keys, gpu_count):
    """Give the two-pass actor first claim, then a customer if needed, then other depths."""
    keys = set(keys)
    groups = []
    for group in manifest["groups"]:
        if group["domain"] == "software":
            continue
        draws = [draw for draw in group["rollouts"] if episode_key(group, draw) in keys]
        if draws:
            groups.append(dict(group, rollouts=draws))
    groups.sort(key=lambda group: (not is_long(group), group["domain"] == "support"))
    roles = set()
    selected = []
    for group in groups:
        needed = {group["loop_num_passes"]}
        if group["domain"] == "support":
            needed.add(0)
        if len(roles | needed) <= gpu_count:
            selected.append(group)
            roles.update(needed)
    return selected


def _episode(work, manifest, group, draw, task, student, customer, options):
    kwargs = online.episode_options(options, task)
    try:
        return online.collect_staged(work, manifest, group, draw, task, student, customer, **kwargs)
    except Exception:
        logger.exception("Returning failed episode %s to trainer", episode_key(group, draw))
        return "retry"


def run_assignments(directory, offer, worker, manifest, groups, tasks, students, customer, rebalance, capacity):
    work = staging(offer, worker)
    progress = work / "progress.json"
    episodes = {episode_key(g, draw): (g, draw) for g in groups for draw in g["rollouts"]}
    running = {}
    finished = {}
    bound = False
    atomic(progress, canonical({"finished": finished}))
    with ThreadPoolExecutor(sum(capacity.values())) as pool:
        while True:
            state = fresh(directory / "active.json")
            if state.get("ticket") != offer["ticket"]:
                return
            if state["worker"] != worker:
                if bound:
                    return
                # The trainer may still be loading its own student replicas.
                os.utime(progress)
                sleep(0.5)
                continue
            bound = True
            changed = False
            for key, (future, start) in list(running.items()):
                if future.done():
                    finished[key] = future.result()
                    del running[key]
                    changed = True
                elif monotonic() - start > EPISODE_TIMEOUT:
                    raise TimeoutError(f"Timed out waiting for episode {key}")
            if changed:
                atomic(progress, canonical({"finished": finished}))
            else:
                os.utime(progress)
            for key in state["assigned"]:
                if key in running or key in finished:
                    continue
                group, draw = episodes[key]
                future = pool.submit(
                    _episode,
                    work,
                    manifest,
                    group,
                    draw,
                    tasks[group["id"]],
                    students[group["loop_num_passes"]],
                    customer,
                    offer["options"],
                )
                running[key] = future, monotonic()
            remaining = [
                episodes[key][0]
                for key in state["pending"] + state["assigned"]
                if key in episodes and key not in finished
            ]
            ready = Counter(episodes[key][0]["loop_num_passes"] for key in running)
            rebalance(
                ready,
                Counter(g["loop_num_passes"] for g in remaining),
                sum(g["domain"] == "support" for g in remaining),
            )
            if not remaining and not state["assigned"]:
                return
            sleep(0.5)


def _watch_parent(parent):
    # The worker is its own session leader. A lost supervisor must release its local replicas too.
    while os.getppid() == parent:
        sleep(1)
    os.killpg(os.getpid(), signal.SIGTERM)


def admit_session(directory, offer, parent):
    """Optionally allow just one GPU session per supervisor and round ticket."""
    folder = Path(offer["folder"])
    if not (folder.parent.parent / "pause-on-aux-retry").is_file():
        return True
    # The supervisor holds the queue lock and creates the ticket directory before
    # spawning us. Check in the child so an already-running supervisor also honors it.
    marker = folder / "auxiliary" / offer["ticket"] / f"started-{parent}"
    try:
        marker.touch(exist_ok=False)
    except FileExistsError:
        # A failed session can leave pending draws. Pause before starting any more
        # CUDA processes. The trainer will reclaim the unfinished assignments.
        control = directory / "control.json"
        policy = json.loads(control.read_bytes()) if control.exists() else {}
        atomic(control, canonical(dict(policy, enabled=False)))
        logger.warning("Paused auxiliary queue after session loss for ticket %s", offer["ticket"])
        return False
    return True


def run_session(directory, worker):
    if os.getsid(0) != os.getpid():
        raise RuntimeError("Rollout sessions require a dedicated process group")
    offer = fresh(directory / "active.json")
    status = fresh(directory / "worker.json")
    if not offer or status.get("worker") != worker or status["ticket"] != offer["ticket"]:
        return
    if not admit_session(directory, offer, status["parent"]):
        return
    Thread(target=_watch_parent, args=(status["parent"],), daemon=True).start()
    manifest = read_manifest(offer)
    checkpoint = Path(offer["checkpoint"])
    if policy_revision(checkpoint) != manifest["policy"]:
        raise ValueError("Auxiliary checkpoint differs from the rollout policy")
    _, rows = catalog(manifest["release"])
    tasks = {task["id"]: task for task in rows}
    work = staging(offer, worker)
    groups = select_work(manifest, status["keys"], len(status["gpus"]))
    with ExitStack() as stack:
        students, customer, rebalance = online.round_servers(
            stack,
            checkpoint,
            manifest["policy"],
            work,
            dict(manifest, groups=groups),
            customer_max_tokens=offer["options"]["customer_max_tokens"],
            auxiliary_gpus=status["gpus"],
        )
        run_assignments(
            directory, offer, worker, manifest, groups, tasks, students, customer, rebalance, status["capacity"]
        )


def _stop(proc):
    # Only this child's newly-created process group is eligible for termination.
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    with suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=10)
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def serve_offer(directory, offer, guard, gpus, utilization, stop):
    manifest = read_manifest(offer)
    groups = select_work(manifest, offer["pending"], len(gpus))
    if not groups:
        return
    worker = uuid4().hex
    work = staging(offer, worker)
    work.mkdir(parents=True)
    status_path = directory / "worker.json"
    keys = [episode_key(group, draw) for group in groups for draw in group["rollouts"]]
    status = {
        "state": "loading",
        "ticket": offer["ticket"],
        "worker": worker,
        "parent": os.getpid(),
        "gpus": gpus,
        "keys": keys,
        "depths": sorted({g["loop_num_passes"] for g in groups}),
        "customer": any(g["domain"] == "support" for g in groups),
        "capacity": {
            domain: max(1, count * len(gpus) // 4)
            for domain, count in offer["workers"].items()
            if domain != "software"
        },
    }
    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        HALO_EVAL_GPU_MEMORY_UTILIZATION=str(utilization),
        HALO_REPORT_CACHED_PROMPT_TOKENS=offer["report_cached_tokens"],
        HF_HUB_OFFLINE="1",
    )
    if offer["deep_batch"]:
        env["HALO_OPRD_DEEP_BATCH"] = offer["deep_batch"]
    else:
        env.pop("HALO_OPRD_DEEP_BATCH", None)
    atomic(status_path, canonical(status))
    logger.info("Loading round %s on GPUs %s, logs in %s", manifest["step"], gpus, work)
    with (work / "worker.log").open("ab") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "competition.gemma12b.mixed_rl.rollout_worker",
                "--queue",
                str(directory),
                "--session",
                worker,
            ],
            cwd=ROOT,
            env=env,
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    start = monotonic()
    try:
        while not stop.is_set():
            if proc.poll() is not None:
                if proc.returncode:
                    raise RuntimeError(f"Auxiliary session exited with {proc.returncode}. See {work / 'worker.log'}")
                return
            current = fresh(directory / "active.json")
            if current.get("ticket") != offer["ticket"]:
                return
            if not set(keys).intersection(current["pending"] + current["assigned"]):
                return
            if not guard.check_active(gpus, utilization, (proc.pid,)):
                logger.info("Yielding GPUs: %s", guard.reason)
                # worker.json is replaced as soon as the supervisor becomes idle.
                atomic(work / "gpu-release.json", canonical({"gpus": gpus, "reason": guard.reason}))
                return
            if fresh(work / "progress.json"):
                if status["state"] == "loading":
                    logger.info("Auxiliary models ready in %.1fs", monotonic() - start)
                status["state"] = "ready"
            elif status["state"] == "ready" or monotonic() - start > STARTUP_TIMEOUT:
                raise TimeoutError(f"Auxiliary process stopped reporting progress. See {work / 'worker.log'}")
            atomic(status_path, canonical(status))
            stop.wait(min(HEARTBEAT_SECONDS, guard.poll_interval_seconds))
    finally:
        try:
            atomic(status_path, canonical({"state": "idle", "reason": guard.reason}))
        finally:
            _stop(proc)


def watch(directory, stop):
    guard = GpuGuard(directory / "control.json")
    path = directory / "worker.json"
    last_reason = None
    with queue_lock(directory, "worker"):
        try:
            while not stop.is_set():
                gpus, utilization = guard.available()
                if last_reason != guard.reason:
                    logger.info("GPU guard: %s", guard.reason)
                    last_reason = guard.reason
                atomic(path, canonical({"state": "idle", "reason": guard.reason, "gpus": gpus}))
                try:
                    offer = fresh(directory / "active.json")
                    if gpus and offer.get("pending"):
                        serve_offer(directory, offer, guard, gpus, utilization, stop)
                except (OSError, ValueError, KeyError, RuntimeError):
                    logger.exception("Releasing auxiliary allocation")

                stop.wait(guard.poll_interval_seconds)
        finally:
            path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True, help="Same Lustre path as online --rollout-queue")
    parser.add_argument("--session", help=argparse.SUPPRESS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    directory = args.queue.resolve()
    if args.session:
        run_session(directory, args.session)
        return
    stop = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    watch(directory, stop)


if __name__ == "__main__":
    main()
