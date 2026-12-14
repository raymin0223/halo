"""Single-writer assignment of on-policy episodes to the trainer and one optional auxiliary host."""

import fcntl
import json
import logging
import os
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Thread
from time import monotonic, time
from uuid import uuid4

from competition.gemma12b.mixed_rl import rollout_tail, support_limits
from competition.gemma12b.mixed_rl.grading_diagnostics import GradingDiagnostics
from competition.gemma12b.mixed_rl.oprd_replay import actor_alias
from competition.gemma12b.mixed_rl.pool import atomic, canonical, digest, verify_group
from competition.gemma12b.mixed_rl.rewards import grade_phase

logger = logging.getLogger(__name__)
HEARTBEAT_SECONDS = 5
LEASE_SECONDS = 45
START_GRACE_SECONDS = 90


@contextmanager
def queue_lock(directory, role):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f".{role}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def fresh(path):
    """Read content and heartbeat from the same inode across atomic replacements."""
    try:
        with path.open("rb") as stream:
            if abs(time() - os.fstat(stream.fileno()).st_mtime) <= LEASE_SECONDS:
                return json.load(stream)
    except FileNotFoundError:
        pass
    return {}


def episode_key(group, draw):
    return f"{group['group']}-{draw['index']}"


def is_long(group):
    return group["domain"] in ("app", "support") and group["loop_num_passes"] == 2


def staging(offer, worker):
    return Path(offer["folder"]) / "auxiliary" / offer["ticket"] / worker


@contextmanager
def streaming_grades(folder, manifest, tasks, *, on_scored=None):
    """Score canonical receipts as they arrive. Publish after the complete JSONL is in place."""
    receipts = SimpleQueue()
    diagnostics = GradingDiagnostics(folder / "round.json", folder / "receipts.jsonl")

    def records():
        for path in iter(receipts.get, None):
            yield json.loads(path.read_bytes())

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(
            grade_phase,
            manifest,
            tasks.values(),
            records(),
            round_folder=folder,
            diagnostics=diagnostics,
            on_scored=on_scored,
        )
        try:
            yield receipts.put
        finally:
            receipts.put(None)
        try:
            grade = future.result()
        except Exception as exc:
            diagnostics.record("grader_failed", error=str(exc)[:300], exception=exc)
            raise
        atomic(folder / "graded.json", canonical(grade))


class SharedRound:
    """Only the trainer can assign work, accept a staged result or publish a canonical receipt."""

    def __init__(self, directory, folder, checkpoint, manifest, workers, options, grade):
        self.directory = Path(directory).resolve()
        self.folder = folder
        self.manifest = manifest
        self.workers = workers
        self.options = options
        self.grade = grade
        self.offer = {
            "ticket": uuid4().hex,
            "folder": str(folder.resolve()),
            "checkpoint": str(Path(checkpoint).resolve()),
            "manifest_sha256": digest(canonical(manifest)),
            "options": options,
            "workers": workers,
            "deep_batch": os.environ.get("HALO_OPRD_DEEP_BATCH"),
            "report_cached_tokens": os.environ.get("HALO_REPORT_CACHED_PROMPT_TOKENS", "0"),
        }
        self.pending = {}
        self.assigned = {}
        self.local_only = set()
        self.local = Counter()
        self.retired = set()
        self.worker = None
        self.first_dispatch = None
        self.stop = Event()
        self.active = self.directory / "active.json"
        self.heartbeat = Thread(target=self._heartbeat, daemon=True)
        self.lock = queue_lock(self.directory, "main")

    def __enter__(self):
        # Offer the work before local model startup so both hosts can warm up in parallel.
        keys = []
        skipped = rollout_tail.decision(self.folder, self.manifest)
        for group in self.manifest["groups"]:
            verify_group(self.manifest, group)
            if group["domain"] == "software":
                continue
            for draw in group["rollouts"]:
                if (group["group"], draw["index"]) in skipped:
                    continue
                saved = self.folder / "episodes" / group["group"] / f"{draw['index']}.json"
                if not saved.exists() and not support_limits.saved_limit(
                    self.folder, self.manifest, group, draw, customer_max_tokens=self.options["customer_max_tokens"]
                ):
                    keys.append(episode_key(group, draw))
        self.lock.__enter__()
        try:
            self._publish(keys)
            self.heartbeat.start()
        except BaseException:
            self.lock.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        try:
            self.stop.set()
            self.heartbeat.join()
            self.active.unlink(missing_ok=True)
        finally:
            self.lock.__exit__(*exc)

    def _heartbeat(self):
        while not self.stop.wait(HEARTBEAT_SECONDS):
            try:
                os.utime(self.active)
            except OSError:
                logger.exception("Shared queue heartbeat failed")

    def _publish(self, pending):
        state = {"worker": self.worker, "assigned": list(self.assigned), "pending": pending}
        if any(self.offer.get(key) != value for key, value in state.items()):
            self.offer.update(state)
            atomic(self.active, canonical(self.offer))

    def enqueue(self, group, draw):
        self.pending[episode_key(group, draw)] = group, draw

    def local_finished(self, group):
        self.local[group["domain"]] -= 1

    def cancel_tail(self):
        # The worker supervisor stops its entire local session when no keys remain.
        # Fence this ticket before closing the local servers, so late draws cannot be accepted.
        if self.worker:
            self.retired.add(self.worker)
        self.worker = None
        self.pending.clear()
        self.assigned.clear()
        self._publish([])

    def _accept(self, group, draw, result, work):
        if result not in ("ok", "limit"):
            raise ValueError("Auxiliary episode failed")
        relative = Path(group["group"]) / f"{draw['index']}.json"
        if result == "limit":
            proof = support_limits.saved_limit(
                work, self.manifest, group, draw, customer_max_tokens=self.options["customer_max_tokens"]
            )
            if not proof:
                raise ValueError("Invalid customer limit")
            future = Future()
            future.set_exception(support_limits.CustomerLengthLimit(proof))
            return future

        source = work / "episodes" / relative
        record = json.loads(source.read_bytes())
        expected = {k: self.manifest[k] for k in ("release", "policy", "step")}
        expected.update({k: group[k] for k in ("group", "id", "loop_num_passes")}, **draw)
        if not isinstance(record, dict) or any(record.get(k) != value for k, value in expected.items()):
            raise ValueError("Auxiliary episode identity mismatch")
        model = actor_alias(self.manifest["policy"], group["loop_num_passes"])
        turns = record["evidence"]["student_turns"]
        if not isinstance(turns, list) or not turns or any(turn["served_model"] != model for turn in turns):
            raise ValueError("Auxiliary student model mismatch")
        target = self.folder / "episodes" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        # Leave tool workspaces at their original absolute paths for grading and regrading.
        source.replace(target)
        future = Future()
        future.set_result(target)
        return future

    def _poll(self, events):
        status = fresh(self.directory / "worker.json")
        worker = status.get("worker")
        if status.get("ticket") != self.offer["ticket"] or worker in self.retired:
            worker = None
        if self.worker != worker:
            if self.worker:
                logger.warning("Auxiliary lease ended, reclaiming %d unfinished episodes", len(self.assigned))
                self.retired.add(self.worker)
                self.pending.update(self.assigned)
                self.assigned.clear()
            self.worker = worker
        if not worker:
            return {}
        work = staging(self.offer, worker)
        progress = fresh(work / "progress.json")
        for key, result in progress.get("finished", {}).items():
            if key not in self.assigned:
                continue
            group, draw = self.assigned.pop(key)
            try:
                future = self._accept(group, draw, result, work)
            except (KeyError, ValueError, TypeError, OSError) as exc:
                logger.warning("Replaying %s on the main host: %s", key, exc)
                self.local_only.add(key)
                self.enqueue(group, draw)
            else:
                events.put(("auxiliary", (group, draw, True, future)))
        return status

    def dispatch(self, submit, events):
        """Stripe the first long draws per prompt, then refill open slots at each host's actual pace."""
        if self.first_dispatch is None:
            self.first_dispatch = monotonic()
        status = self._poll(events)
        remote = Counter(g["domain"] for g, _ in self.assigned.values())
        loading = status.get("state") == "loading" and monotonic() - self.first_dispatch < START_GRACE_SECONDS
        ready = status.get("state") == "ready"
        candidates = set(status.get("keys", ()))
        ordered = sorted(self.pending, key=lambda k: not is_long(self.pending[k][0]))
        for key in ordered:
            group, draw = self.pending[key]
            domain = group["domain"]
            eligible = (
                key in candidates
                and key not in self.local_only
                and group["loop_num_passes"] in status.get("depths", ())
                and (domain != "support" or status.get("customer"))
            )
            prefer_aux = draw["index"] % 2 == 1
            if eligible and loading and is_long(group) and prefer_aux:
                continue
            local_free = self.local[domain] < self.workers[domain]
            remote_free = eligible and ready and remote[domain] < status["capacity"][domain]
            if remote_free and (prefer_aux or not local_free):
                self.assigned[key] = self.pending.pop(key)
                remote[domain] += 1
            elif local_free:
                self.pending.pop(key)
                self.local[domain] += 1
                submit(group, draw, True)
        self._publish([key for key in self.pending if key not in self.local_only])
