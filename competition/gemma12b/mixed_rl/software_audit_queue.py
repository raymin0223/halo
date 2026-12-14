"""Share an ordered SWE preflight queue between hosts with independent VM slots."""

# ruff: noqa: T201

import argparse
import csv
import fcntl
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from collections import Counter
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path

from competition.gemma12b.mixed_rl import oprd100, pool
from competition.gemma12b.mixed_rl.routing import RouteLabels
from competition.gemma12b.mixed_rl.routing_scores import RoutingScores
from competition.gemma12b.mixed_rl.software_evidence import test_runtime_seconds
from competition.gemma12b.mixed_rl.software_limits import NATIVE_TEST_SECONDS, patch_cpus

SWE = pool.BASE / "software"
DRIVER = SWE / "gold-preflight-20261205/run.py"
DIFFICULTY = ("easy", "medium", "hard")
# The original Korean TSV export fixes both the column names and the pending status.
SNAPSHOT_TASK_ID = "\ubb38\ud56d ID"
SNAPSHOT_STATUS = "\uac80\uc99d \uc0c1\ud0dc"
SNAPSHOT_UNINSPECTED = "\uac80\uc0ac \uae30\ub85d \uc5c6\uc74c"


def read(path):
    return json.loads(path.read_bytes())


def plan(queue, snapshot):
    source, rows = pool.catalog()
    tasks = {row["id"]: row for row in rows if row["domain"] == "software"}
    with snapshot.open(encoding="utf-8-sig", newline="") as stream:
        pending = [
            row[SNAPSHOT_TASK_ID]
            for row in csv.DictReader(stream, delimiter="\t")
            if row[SNAPSHOT_STATUS] == SNAPSHOT_UNINSPECTED
        ]
    if not pending or len(set(pending)) != len(pending) or set(pending) - tasks.keys():
        raise ValueError("Expected distinct uninspected IDs from the active SWE pool")
    e4b, e4b_rows = pool.catalog(oprd100.E4B_RELEASE)
    labels = RouteLabels.load(e4b_rows, release=e4b)
    scores = RoutingScores.load(e4b, e4b_rows, labels)
    ordered = sorted(pending, key=lambda iid: (iid in scores.excluded, DIFFICULTY.index(labels.levels[iid]), iid))
    entries = [
        {
            "id": iid,
            "source": tasks[iid]["source"],
            "difficulty": labels.levels[iid],
            "screen_pass": iid not in scores.excluded,
        }
        for iid in ordered
    ]
    queue.mkdir(parents=True)
    pool.atomic(queue / "queue.jsonl", b"".join(pool.canonical(row) + b"\n" for row in entries))
    pool.atomic(queue / "ids.txt", ("\n".join(ordered) + "\n").encode())
    pool.atomic(
        queue / "plan.json", pool.canonical({"release": source, "e4b_release": e4b, "scores_sha256": scores.sha256})
    )
    print(
        json.dumps(
            {"total": len(entries), "screen_pass": sum(row["screen_pass"] for row in entries), "first": ordered[0]}
        ),
        flush=True,
    )


def timeout_proof(driver, task, result):
    for label in ("positive", "negative"):
        observation = result.get(label, {})
        seconds = observation.get("test_seconds")
        deadline = observation.get("deadline")
        limit = observation.get("limit_seconds")
        ran_over = seconds is not None and seconds > NATIVE_TEST_SECONDS
        timed_out = (
            observation.get("status") == "timeout"
            and (deadline == "source_test" or (deadline == "whole_case" and ran_over))
            and type(limit) is int
            and limit >= NATIVE_TEST_SECONDS
        )
        completed_late = observation.get("status") == "completed" and ran_over
        if not (timed_out or completed_late):
            continue
        pin, asset = driver.binding(task)
        path = driver.software_reward.control_directory(asset) / f"logs-{label}/native-receipt.json"
        raw = path.read_bytes()
        digest = pool.digest(raw)
        record = json.loads(raw)
        patch = pin["positive_diff_sha256"] if label == "positive" else pool.digest(b"")
        if (
            str(path.relative_to(pool.ROOT)) != observation["receipt"]
            or digest != observation["receipt_sha256"]
            or record["binding"] != pin
            or pin["dataset_revision"] != task["env"]["dataset_revision"]
            or record["patch_sha256"] != patch
            or record["status"] != observation["status"]
            or (timed_out and (record.get("deadline", "source_test") != deadline or record["source_timeout"] != limit))
            or (
                (completed_late or deadline == "whole_case")
                and test_runtime_seconds(path.with_name("run_instance.log")) != seconds
            )
        ):
            raise ValueError(f"Native timeout evidence changed for {task['id']}")
        folder = SWE / ("gold-timeouts" if label == "positive" else "control-timeouts") / digest
        receipt = folder / "native-receipt.json"
        pool.atomic(receipt, raw)
        proof = {
            "source": task["source"],
            "dataset_revision": pin["dataset_revision"],
            "fixture_sha256": pin["fixture_sha256"],
            "report_sha256": digest,
            "receipt": str(receipt.relative_to(pool.ROOT)),
            "original_receipt": str(path.relative_to(pool.ROOT)),
            "observed_test_seconds": seconds,
            "pool_threshold_seconds": NATIVE_TEST_SECONDS,
            "grading_resources": pin.get("grading_resources", {"cpus": 2, "memory_gib": 4, "guest_cpus": 4}),
        }
        if "guest_memory_gib" in record:
            proof["grading_resources"] = {**proof["grading_resources"], "guest_memory_gib": record["guest_memory_gib"]}
        log = path.with_name("run_instance.log")
        if log.is_file():
            data = log.read_bytes()
            proof["log_sha256"] = pool.digest(data)
            saved_log = folder / f"run-instance-{proof['log_sha256']}.log"
            pool.atomic(saved_log, data)
            proof["log"] = str(saved_log.relative_to(pool.ROOT))
        if timed_out:
            proof.update(deadline=deadline, timeout_seconds=limit)
        else:
            proof.update(status="completed", test_timeout_seconds=record.get("source_timeout"))
        if label == "negative":
            return "excluded_swe_negative_timeouts", {**proof, "empty_patch_sha256": patch}
        field = "excluded_swe_gold_timeouts" if timed_out else "excluded_swe_gold_over_240"
        return field, {**proof, "gold_sha256": patch}
    return None


def exclude(task, field, proof):
    active_path = pool.BASE / "catalog.json"
    iid = task["id"]
    while True:
        active = read(active_path)
        release, rows = pool.catalog(active["release"])
        current = next((row for row in rows if row["id"] == iid), None)
        if current is None:
            return
        if current["source"] != task["source"] or current["env"] != task["env"]:
            raise ValueError(f"Cannot exclude {iid} from a different fixture revision")
        labels = RouteLabels.load(rows, release=release).levels
        retained = [row for row in rows if row["id"] != iid]
        derivation = dict(active.get("derivation", {}))
        derivation[field] = {**derivation.get(field, {}), iid: proof}
        try:
            pool.publish(
                retained,
                active["source_digests"],
                active["panels"],
                active["panel_sha256"],
                active["excluded_global_overlap"],
                levels={row["id"]: labels[row["id"]] for row in retained},
                previous=active,
                derivation=derivation,
                immutable_manifest=True,
            )
        except ValueError:
            if read(active_path) == active:
                raise
        else:
            return


def write_tsv(path, header, rows):
    with StringIO(newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
        pool.atomic(path, stream.getvalue().encode())


def export(queue, *, refresh=False):
    """Refresh the shared verified SWE release and report the remaining queue."""
    with (queue / ".exports.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = list(pool.lines(queue / "queue.jsonl"))
        results = {path.stem: read(path) for path in (queue / "results").glob("*.json")}
        old = queue / "data-preparation.json"
        summary = read(old) if old.is_file() else {}
        release = summary.get("ready_e4b_release")
        ids_file = queue / "verified-swe-ids.txt"
        ids_bytes = ids_file.read_bytes() if ids_file.is_file() else b""
        verified = set(ids_bytes.decode().splitlines())
        passed = {uid for uid, row in results.items() if row.get("controls_verified")}
        active, tasks = pool.catalog()
        active_ids = {row["id"] for row in tasks if row["domain"] == "software"}
        if (
            refresh
            or release is None
            or summary.get("verified_ids_sha256") != pool.digest(ids_bytes)
            or not verified <= active_ids
            or not (passed & active_ids) <= verified
        ):
            while True:
                release = oprd100.verified_e4b_release()
                if read(pool.BASE / "catalog.json")["release"] == active:
                    break
                active, tasks = pool.catalog()
                active_ids = {row["id"] for row in tasks if row["domain"] == "software"}
            _, ready = pool.catalog(release)
            verified = {row["id"] for row in ready if row["domain"] == "software"}
            ids_bytes = "".join(uid + "\n" for uid in sorted(verified)).encode()
            pool.atomic(ids_file, ids_bytes)
        pending = [
            row
            for row in entries
            if row["id"] in active_ids and row["id"] not in results and row["id"] not in verified
        ]
        write_tsv(
            queue / "pending-swe-priority.tsv",
            ("instance_id", "source", "difficulty", "passes_exclude_zero_of_eight"),
            ((row["id"], row["source"], row["difficulty"], int(row["screen_pass"])) for row in pending),
        )
        write_tsv(
            queue / "audit-errors.tsv",
            ("instance_id", "status", "error_types", "log"),
            (
                (row["id"], row["status"], ",".join(row.get("error_types", ())), row.get("log", ""))
                for row in sorted(results.values(), key=lambda row: row["id"])
                if not row.get("controls_verified") and not row.get("pool_excluded") and row["status"] != "excluded"
            ),
        )
        summary = {
            "active_catalog": active,
            "ready_e4b_release": release,
            "verified_swe": len(verified),
            "verified_ids_sha256": pool.digest(ids_bytes),
            "remaining": len(pending),
            "screen_filtered": sum(not row["screen_pass"] for row in pending),
            "screen_passing_by_difficulty": dict(Counter(row["difficulty"] for row in pending if row["screen_pass"])),
            "completed": dict(Counter(row["status"] for row in results.values())),
        }
        pool.atomic(old, pool.canonical(summary))
        print(json.dumps(summary), flush=True)


def pending_attempt(path, attempt):
    if not path.is_file():
        return {} if attempt == 1 else None
    if attempt == 1:
        return None
    previous = read(path)
    if previous.get("attempt", 1) >= attempt or previous.get("pool_excluded"):
        return None
    return None if previous["status"] == "excluded" else previous


def archive_attempt(queue, previous):
    iid = previous["id"]
    folder = queue / "repair-evidence" / iid / f"attempt-{previous.get('attempt', 1)}"
    pool.atomic(folder / "result.json", pool.canonical(previous))
    locks = SWE / "preparation-locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / pool.digest(iid.encode())).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        for label in ("positive", "negative"):
            observation = previous.get(label, {})
            if "receipt" not in observation:
                continue
            path = pool.ROOT / observation["receipt"]
            if not path.is_file():
                continue
            raw = path.read_bytes()
            if pool.digest(raw) != observation["receipt_sha256"]:
                continue
            pool.atomic(folder / label / path.name, raw)
            for name in ("run_instance.log", "test_output.txt", "report.json"):
                source = path.with_name(name)
                if source.is_file():
                    pool.atomic(folder / label / name, source.read_bytes())


def archive_interrupted_log(path):
    if path.is_file() and path.stat().st_size:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        path.rename(path.with_suffix(f".interrupted-{stamp}.log"))


def work(queue, retry_ids=None, *, attempt=1):
    host = socket.gethostname()
    os.environ.setdefault("HALO_SWE_SLOT_DIR", f"/tmp/halo-swe-worker-slots-{os.getuid()}-{host}")
    if patch_cpus() != 2 or os.environ.get("HALO_SWE_GUEST_CPUS", "4") != "4":
        raise ValueError("The shared queue uses the training SWE profile of 4 guest CPUs and 2 patch CPUs")
    guest_memory = int(os.environ.get("HALO_SWE_CONTROL_GUEST_MEMORY_GIB") or 12)
    if guest_memory not in (8, 12):
        raise ValueError("SWE control guests require 8 or 12 GiB")
    spec = importlib.util.spec_from_file_location("halo_swe_preflight", DRIVER)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    driver.RUN = queue
    _, rows = pool.catalog(read(queue / "plan.json")["release"])
    tasks = {row["id"]: row for row in rows}
    ids = (queue / "ids.txt").read_text().splitlines()
    if retry_ids is not None:
        if attempt < 2 or not retry_ids or retry_ids.difference(ids):
            raise ValueError("Rechecks require existing queue IDs and an attempt number of at least two")
        ids = [iid for iid in ids if iid in retry_ids]
    leases = queue / "leases"
    leases.mkdir(exist_ok=True)
    (queue / "logs").mkdir(exist_ok=True)
    active_release = None
    active_ids = set()
    stop = queue / "stop"
    host_stop = queue / f"stop-{host}"
    while not (stop.exists() or host_stop.exists()):
        busy = False
        for iid in ids:
            if stop.exists() or host_stop.exists():
                return
            result_path = driver.result_path(iid)
            if pending_attempt(result_path, attempt) is None:
                continue
            with (leases / pool.digest(iid.encode())).open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    busy = True
                    continue
                previous = pending_attempt(result_path, attempt)
                if previous is None:
                    continue
                task = tasks[iid]
                if previous.get("controls_verified") and driver.software_reward.is_ready(task):
                    continue
                release = read(pool.BASE / "catalog.json")["release"]
                if release != active_release:
                    active_release, rows = pool.catalog(release)
                    active_ids = {row["id"] for row in rows}
                if iid not in active_ids:
                    if previous:
                        continue
                    pool.atomic(
                        result_path,
                        pool.canonical(
                            {
                                "id": iid,
                                "source": task["source"],
                                "status": "excluded",
                                "completed_at": datetime.now(UTC).isoformat(),
                            }
                        ),
                    )
                    continue
                if previous:
                    archive_attempt(queue, previous)
                if stop.exists() or host_stop.exists():
                    return
                lease_path = leases / (pool.digest(iid.encode()) + ".json")
                pool.atomic(lease_path, pool.canonical({"id": iid, "host": host, "pid": os.getpid()}))
                log_path = queue / "logs" / f"{iid}.attempt-{attempt}.log"
                result = {"id": iid, "source": task["source"], "attempt": attempt}
                try:
                    archive_interrupted_log(log_path)
                    print(f"{datetime.now(UTC).isoformat(timespec='seconds')} {host} started {iid}", flush=True)
                    result = driver.check(task, attempt, retry_setup=False)
                    if not result.get("reused"):
                        result["guest_memory_gib"] = guest_memory
                    if proof := timeout_proof(driver, task, result):
                        exclude(task, *proof)
                        result.update(
                            controls_verified=False,
                            pool_excluded=True,
                            status="negative_timeout"
                            if proof[0] == "excluded_swe_negative_timeouts"
                            else "gold_timeout",
                        )
                except Exception as exc:  # An issue-level failure must not stop other queued tasks.
                    result.update(
                        status="audit_error",
                        error=str(exc),
                        completed_at=datetime.now(UTC).isoformat(),
                        log=str(log_path.relative_to(queue)),
                    )
                    trace = traceback.format_exc()
                    print(trace, file=sys.stderr, end="", flush=True)
                    try:
                        with log_path.open("a") as log:
                            log.write(trace)
                    except OSError:
                        traceback.print_exc()
                finally:
                    lease_path.unlink(missing_ok=True)
                result["host"] = host
                pool.atomic(result_path, pool.canonical(result))
                print(
                    f"{datetime.now(UTC).isoformat(timespec='seconds')} {iid} {result['status']} "
                    f"excluded={result.get('pool_excluded', False)}",
                    flush=True,
                )
                try:
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "competition.gemma12b.mixed_rl.software_audit_queue",
                            str(queue),
                            "export",
                        ],
                        check=True,
                    )
                except (OSError, subprocess.CalledProcessError):
                    traceback.print_exc()
        if not busy:
            return
        time.sleep(5)


def status(queue):
    ids = (queue / "ids.txt").read_text().splitlines()
    results = [read(path) for path in (queue / "results").glob("*.json")]
    current = []
    for path in (queue / "leases").glob("*.json"):
        with path.with_suffix("").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                try:
                    current.append(read(path))
                except FileNotFoundError:
                    continue
    print(
        json.dumps(
            {
                "total": len(ids),
                "finished": len(results),
                "remaining": len(ids) - len(results),
                "active": current,
                "statuses": dict(Counter(r["status"] for r in results)),
                "excluded": sum(r.get("pool_excluded", False) for r in results),
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan").add_argument("snapshot", type=Path)
    commands.add_parser("work")
    recheck = commands.add_parser("recheck", help="Recheck selected errors and stale controls from the shared queue")
    recheck.add_argument("ids", type=Path)
    recheck.add_argument("--attempt", type=int, default=2)
    commands.add_parser("status")
    commands.add_parser("export").add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if args.command == "plan":
        plan(args.queue.resolve(), args.snapshot)
    elif args.command == "work":
        work(args.queue.resolve())
    elif args.command == "recheck":
        work(args.queue.resolve(), set(args.ids.read_text().splitlines()), attempt=args.attempt)
    elif args.command == "export":
        export(args.queue.resolve(), refresh=args.refresh)
    else:
        status(args.queue.resolve())


if __name__ == "__main__":
    main()
