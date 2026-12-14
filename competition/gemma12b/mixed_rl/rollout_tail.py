"""End an agent training round only when its entire remaining tail can be left ungraded."""

import json
import os
import signal
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import CancelledError
from contextlib import suppress
from pathlib import Path
from threading import Lock

from competition.gemma12b.mixed_rl import support_limits
from competition.gemma12b.mixed_rl.pool import NON_SWE_DOMAINS, ROOT, atomic, canonical, digest

REASON = "timeout_ungraded"
REMAINING = 6
GRACE_SECONDS = 180
MIN_GRADED = 4
DEPTHS = (1, 2)


def eligible(group):
    return group["domain"] in NON_SWE_DOMAINS and group["loop_num_passes"] in DEPTHS


def decision(folder, manifest):
    """A committed timeout survives a restart, even if a late worker produced a file."""
    path = folder / "tail-cutoff.json"
    if not path.exists():
        return {}
    report = json.loads(path.read_bytes())
    if report["manifest_sha256"] != digest(canonical(manifest)):
        raise ValueError("Tail cutoff belongs to a different round or checkpoint")
    return {(entry["group"], entry["index"]): entry for entry in report["skipped"]}


class RolloutTail:
    def __init__(self, folder, manifest, tasks):
        self.folder = folder
        self.manifest = manifest
        self.tasks = tasks
        self.pending = {(g["group"], r["index"]): (g, r) for g in manifest["groups"] for r in g["rollouts"]}
        self.since = None
        self.lock = Lock()
        self.graded = defaultdict(set)
        self.children = set()
        self.closed = False

    def scored(self, key):
        # Count successful verifier results, including zero scores, without inspecting reward.
        group, index = key
        with self.lock:
            self.graded[group].add(index)

    def completed(self, group, draw, now):
        del self.pending[group["group"], draw["index"]]
        if len(self.pending) <= REMAINING and self.since is None:
            self.since = now

    def cut(self, now, *, auxiliary=()):
        if self.closed or not self.pending or self.since is None or now - self.since < GRACE_SECONDS:
            return {}
        if not all(eligible(g) for g, _ in self.pending.values()):
            return {}
        with self.lock:
            if any(len(self.graded[group]) < MIN_GRADED for group, _ in self.pending):
                return {}
            # Give a just-finished local child time to publish its result before deciding.
            if any(child.poll() is not None for child in self.children):
                return {}
            if any((self.folder / "episodes" / group / f"{index}.json").exists() for group, index in self.pending):
                return {}
            skipped = {
                key: {
                    **{name: self.manifest[name] for name in ("release", "policy", "step")},
                    **{name: group[name] for name in ("id", "group", "loop_num_passes")},
                    **draw,
                    "source": self.tasks[group["id"]].get("source", group["domain"]),
                    "host": "auxiliary" if key in auxiliary else "main",
                    "inconclusive_reason": REASON,
                    "graded_peers": len(self.graded[key[0]]),
                }
                for key, (group, draw) in self.pending.items()
            }
            report = {
                "manifest_sha256": digest(canonical(self.manifest)),
                "remaining_rollouts": REMAINING,
                "grace_seconds": GRACE_SECONDS,
                "waited_seconds": now - self.since,
                "min_graded_per_group": MIN_GRADED,
                "skipped": list(skipped.values()),
            }
            atomic(self.folder / "tail-cutoff.json", canonical(report))
            self.closed = True
            for child in self.children:
                if child.poll() is None:
                    # Only the process groups created below, including their AppWorld / cell children.
                    with suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGKILL)
            return skipped

    def run_local(self, group, draw, student, customer, options):
        """Isolate cancellable local episodes. A Python future cannot stop a blocked HTTP call."""
        work = self.folder / "tail-work"
        payload = canonical(
            {
                "folder": str(work.resolve()),
                "manifest": {k: self.manifest[k] for k in ("policy", "release", "step")},
                "group": group,
                "draw": draw,
                "task": self.tasks[group["id"]],
                "student": student,
                "customer": customer if group["domain"] == "support" else None,
                "options": options,
            }
        )
        with self.lock:
            if self.closed:
                raise CancelledError()
            child = subprocess.Popen(
                [sys.executable, "-m", "competition.gemma12b.mixed_rl.rollout_tail"],
                stdin=subprocess.PIPE,
                cwd=ROOT,
                # Several dozen CPU clients can start together on a host.
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
                start_new_session=True,
            )
            self.children.add(child)
        try:
            child.communicate(payload)
            with self.lock:
                if self.closed:
                    raise CancelledError()
                if child.returncode:
                    raise RuntimeError(f"Local rollout process exited with status {child.returncode}")
                relative = Path("episodes") / group["group"] / f"{draw['index']}.json"
                if group["domain"] == "support" and not (work / relative).is_file():
                    proof = support_limits.saved_limit(
                        work, self.manifest, group, draw, customer_max_tokens=options["customer_max_tokens"]
                    )
                    if proof:
                        raise support_limits.CustomerLengthLimit(proof)
                target = self.folder / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                return (work / relative).replace(target)
        finally:
            with self.lock:
                self.children.discard(child)


if __name__ == "__main__":
    from competition.gemma12b.mixed_rl.online import collect_staged

    request = json.load(sys.stdin)
    request["folder"] = Path(request["folder"])
    options = request.pop("options")
    collect_staged(**options, **request)
