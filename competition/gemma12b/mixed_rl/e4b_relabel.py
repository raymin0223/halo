"""Score all eight seeds on a shared App Easy and Support queue."""

# ruff: noqa: PLC0415, T201

import argparse
import fcntl
import json
import os
import re
import signal
import socket
import threading
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from gzip import compress
from pathlib import Path
from queue import Empty, SimpleQueue
from tempfile import TemporaryDirectory
from time import monotonic

from competition.gemma12b.mixed_rl import oprd100, pool
from competition.gemma12b.mixed_rl.length_reward import MAX_OUTPUT_TOKENS, output_length_penalty
from competition.gemma12b.mixed_rl.routing import RouteLabels, measurement_level
from competition.gemma12b.mixed_rl.routing_scores import MIN_GRADED_SEEDS, MODEL, MODEL_REVISION, SEEDS, materialize

DEFAULT_QUEUE = pool.BASE / "e4b-app-easy-support-full-p8"
STUDENT = oprd100.MODELS / "gemma-4-E4B-it"
CUSTOMER_REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"
HOST = socket.gethostname()
SUPPORT_CALL_TIMEOUT_SECONDS = 1800
TERMINAL_ERRORS = {
    "CustomerLengthLimit": "customer_length_limit",
    "ContextWindowExceededError": "context_window_exceeded",
}
EXCEPTION_HEADER = re.compile(r"^([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)(?::|$)", re.MULTILINE)


def read(path):
    return json.loads(path.read_bytes())


def write(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    pool.atomic(path, pool.canonical(item) + b"\n")


@contextmanager
def claim(path, *, blocking=False, shared=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    with path.open("ab") as lock:
        try:
            fcntl.flock(lock, mode | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
        else:
            yield True


def select_tasks(release, rows):
    derivation = read(pool.release_path(release, ".manifest.json"))["derivation"]
    app_exclusions = derivation["e4b_app_easy_exclusion"]
    app_release, old_rows = pool.catalog(app_exclusions["evaluated_release"])
    old_levels = RouteLabels.load(old_rows, release=app_release).levels
    old_easy = {row["id"] for row in old_rows if row["domain"] == "app" and old_levels[row["id"]] == "easy"}
    perfect = (
        set(app_exclusions["excluded_ids"])
        | set(derivation["e4b_support_research_easy_exclusion"]["excluded_ids"])
        | set(derivation["e4b_support_medium_hard_exclusion"]["excluded_ids"])
    )
    levels = RouteLabels.load(rows, release=release).levels
    candidates = [
        {"row": row, "prior_level": levels[row["id"]], "origin": "retained"}
        for row in rows
        if row["id"] not in perfect
        and (row["domain"] == "support" or (row["domain"] == "app" and row["id"] in old_easy))
    ]
    holds = derivation["e4b_support_customer_limit_exclusion"]
    prior_release, prior_rows = pool.catalog(holds["source_release"])
    prior_levels = RouteLabels.load(prior_rows, release=prior_release).levels
    held_ids = set(holds["removed_ids"]) - perfect
    held = [row for row in prior_rows if row["id"] in held_ids and row["domain"] == "support"]
    if {row["id"] for row in held} != held_ids:
        raise ValueError("Cannot locate archived Support customer-limit tasks")
    candidates.extend(
        {"row": row, "prior_level": prior_levels[row["id"]], "origin": "customer_4k_hold"} for row in held
    )
    if not candidates or len({c["row"]["id"] for c in candidates}) != len(candidates):
        raise ValueError("Expected a nonempty queue of distinct App and Support tasks")
    return sorted(candidates, key=lambda c: pool.digest(c["row"]["id"].encode()))


def prepare(queue):
    release, rows = pool.catalog(oprd100.E4B_RELEASE)
    entries = select_tasks(release, rows)
    payload = b"".join(pool.canonical(entry) + b"\n" for entry in entries)
    plan = {
        "release": release,
        "entries_sha256": pool.digest(payload),
        "domains": dict(Counter(entry["row"]["domain"] for entry in entries)),
        "origins": dict(Counter(entry["origin"] for entry in entries)),
        "seeds": sorted(SEEDS),
        "student": {
            "model": MODEL,
            "revision": MODEL_REVISION,
            "thinking": True,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
        },
        "customer": {"model": "google/gemma-4-12B-it", "temperature": 0, "max_output_tokens": MAX_OUTPUT_TOKENS},
    }
    with claim(queue / ".plan.lock", blocking=True):
        plan_path = queue / "plan.json"
        if plan_path.exists():
            if read(plan_path) != plan or (queue / "queue.jsonl").read_bytes() != payload:
                raise ValueError("This queue already has a different plan. Use a new directory.")
        else:
            pool.atomic(queue / "queue.jsonl", payload)
            write(plan_path, plan)
    return plan


def load(queue):
    binding = (queue / "plan.json").read_bytes()
    plan = json.loads(binding)
    raw = (queue / "queue.jsonl").read_bytes()
    if plan["entries_sha256"] != pool.digest(raw) or plan["seeds"] != sorted(SEEDS):
        raise ValueError("Queue entries or seeds differ from the frozen plan")
    return plan, [json.loads(line) for line in raw.splitlines()], pool.digest(binding)


def task_dir(queue, row):
    return queue / "results" / pool.digest(row["id"].encode())


def failure_kind(error_type, message):
    if error_type == "ValueError" and message == "Initial prompt exceeds the serving context":
        return "context_window_exceeded"
    return TERMINAL_ERRORS.get(error_type, "retryable")


def receipt_failure_kind(record):
    error_type = record.get("error_type")
    if error_type is None:
        final_trace = record.get("exception", "").rsplit("\nTraceback (most recent call last):\n", 1)[-1]
        match = EXCEPTION_HEADER.search(final_trace)
        error_type = match[1].rsplit(".", 1)[-1] if match else None
    return failure_kind(error_type, record.get("error"))


def saved_failure(folder, seed):
    """Recognize terminal failures in both old traceback receipts and new typed receipts."""
    result = None
    for path in folder.glob(f"{seed}-error-*.json"):
        result = receipt_failure_kind(read(path))
        if result != "retryable":
            return result
    return result


def retry_failed(folder, seed):
    receipt = folder / f"{seed}-error-2.json"
    return receipt.is_file() and receipt_failure_kind(read(receipt)) == "retryable"


def can_run(folder, seed, attempt):
    return (
        not (folder / f"{seed}.json").exists()
        and not (folder / f"{seed}-error-{attempt}.json").exists()
        and saved_failure(folder, seed) in (None, "retryable")
    )


def seeds_to_run(folder, attempt):
    if attempt == 1:
        return [seed for seed in sorted(SEEDS) if can_run(folder, seed, attempt)]
    pending = []
    skipped = 0
    for seed in sorted(SEEDS):
        if (folder / f"{seed}.json").exists():
            continue
        failure = saved_failure(folder, seed)
        if failure == "retryable" and retry_failed(folder, seed):
            return []
        if failure not in (None, "retryable"):
            skipped += 1
        elif not (folder / f"{seed}-error-{attempt}.json").exists():
            pending.append(seed)
    return pending if len(SEEDS) - skipped >= MIN_GRADED_SEEDS else []


def trial(binding, row, folder, seed, attempt, evaluate):
    start = monotonic()
    identity = {"id": row["id"], "domain": row["domain"], "seed": seed, "plan_sha256": binding, "host": HOST}
    try:
        result = evaluate(row, seed, folder / str(seed))
        if type(result["reward"]) not in (int, float) or result["reward"] not in (0, 1):
            raise ValueError("Expected a native binary grade")
    except Exception as exc:
        write(
            folder / f"{seed}-error-{attempt}.json",
            {
                **identity,
                "attempt": attempt,
                "error": str(exc),
                "error_type": type(exc).__name__,
                "exception": traceback.format_exc(),
            },
        )
        print(f"{row['domain']} {row['id']} seed {seed} ungraded ({type(exc).__name__})", flush=True)
    else:
        write(folder / f"{seed}.json", {**identity, "seconds": round(monotonic() - start, 3), **result})


def work(queue, evaluate, *, workers, attempt=1, limit=None, stop=None):
    _, entries, binding = load(queue)
    if limit is not None:
        entries = entries[:limit]
    stop = stop or threading.Event()
    # Initial tasks submit eight seeds at once. A retry task may submit only one.
    task_workers = workers // len(SEEDS) if attempt == 1 else workers
    with ThreadPoolExecutor(workers) as seed_pool, ThreadPoolExecutor(task_workers) as task_pool:

        def consume(rows):
            busy = False
            while not stop.is_set():
                try:
                    row = rows.get_nowait()
                except Empty:
                    break
                folder = task_dir(queue, row)
                with claim(folder / ".claim") as acquired:
                    if not acquired:
                        busy = True
                        continue
                    jobs = [
                        seed_pool.submit(trial, binding, row, folder, seed, attempt, evaluate)
                        for seed in seeds_to_run(folder, attempt)
                    ]
                    for job in as_completed(jobs):
                        job.result()
                    if jobs:
                        grades = sum((folder / f"{seed}.json").exists() for seed in SEEDS)
                        print(f"{row['domain']} {row['id']} graded {grades}/8", flush=True)
            return busy

        while not stop.is_set():
            remaining = [entry["row"] for entry in entries if seeds_to_run(task_dir(queue, entry["row"]), attempt)]
            if not remaining:
                return
            rows = SimpleQueue()
            for row in remaining:
                rows.put(row)
            busy = list(task_pool.map(consume, [rows] * task_workers))
            if not any(busy):
                return
            stop.wait(3)


def app_trial(row, seed, folder, student):
    from competition.gemma12b.mixed_rl.app_reward import grade_app
    from competition.gemma12b.mixed_rl.tool_rollout import run_tool_domain

    with TemporaryDirectory(prefix="halo-app-relabel-") as temporary:
        episode = Path(temporary) / "episode"
        if row["source"] == "appworld":
            from competition.gemma12b.mixed_rl.appworld_native import run

            evidence = run(row, student, seed, episode, capture=False)
            if evidence["stop_reason"] == "context_limit":
                raise ValueError("Initial prompt exceeds the serving context")
            write(folder / "official-grade.json", evidence)
            return {
                "reward": grade_app(row, evidence),
                "assistant_output_tokens": evidence["assistant_output_tokens"],
            }
        evidence = run_tool_domain(row, student, seed, episode)
        lengths = evidence["assistant_output_tokens"]
        output_length_penalty(lengths)
        grade = grade_app(row, evidence)
        folder.mkdir(parents=True, exist_ok=True)
        pool.atomic(folder / "state.db.gz", compress((episode / "state.db").read_bytes(), compresslevel=1, mtime=0))
        write(folder / "answer.json", {"final_answer": evidence["final_answer"]})
    return {"reward": grade, "assistant_output_tokens": lengths}


def support_trial(row, seed, folder, student, customer):
    from openai import OpenAI

    from competition.gemma12b.mixed_rl import support

    episode = support.orchestrator(row, student, customer, seed, customer_max_tokens=MAX_OUTPUT_TOKENS)
    with ExitStack() as stack:
        for actor, endpoint in zip((episode.agent, episode.user), (student, customer), strict=True):
            # A batched 32K completion can outlast the previous five-minute HTTP deadline.
            client = stack.enter_context(
                OpenAI(api_key="local", base_url=endpoint[1], max_retries=0, timeout=SUPPORT_CALL_TIMEOUT_SECONDS)
            )
            actor.llm_args.update(client=client, caching=False, timeout=SUPPORT_CALL_TIMEOUT_SECONDS)
        simulation = episode.run()
    evidence = support.simulation_evidence(simulation)
    folder.mkdir(parents=True, exist_ok=True)
    pool.atomic(folder / "simulation.json.gz", compress(pool.canonical(evidence), compresslevel=1, mtime=0))
    return {"reward": support.grade(row, evidence), "stop_reason": simulation.termination_reason.value}


def score_task(queue, binding, entry):
    row = entry["row"]
    folder = task_dir(queue, row)
    rewards = {}
    ungraded = []
    failed_retries = []
    skipped = {}
    for seed in sorted(SEEDS):
        receipt = folder / f"{seed}.json"
        if receipt.is_file():
            record = read(receipt)
            if any(
                record[k] != value
                for k, value in (
                    ("id", row["id"]),
                    ("domain", row["domain"]),
                    ("seed", seed),
                    ("plan_sha256", binding),
                )
            ) or record["reward"] not in (0, 1):
                raise ValueError(f"Unexpected grade receipt: {receipt}")
            rewards[str(seed)] = record["reward"]
        else:
            failure = saved_failure(folder, seed)
            if failure == "retryable":
                ungraded.append(seed)
                if retry_failed(folder, seed):
                    failed_retries.append(seed)
            elif failure is not None:
                skipped[str(seed)] = failure
    successes = sum(value == 1 for value in rewards.values())
    graded = len(rewards)
    remaining = len(SEEDS) - len(skipped)
    label = None
    if remaining < MIN_GRADED_SEEDS:
        status = "exclude_too_few_grades"
    elif failed_retries:
        status = "exclude_retry_failed"
    elif graded < remaining:
        status = "ungraded" if graded + len(ungraded) == remaining else "pending"
    else:
        if successes < graded:
            label = measurement_level({"attempts": graded, "successes": successes})
        status = f"exclude_{successes}_of_{graded}" if successes in (0, graded) else "eligible"
    return {
        "id": row["id"],
        "domain": row["domain"],
        "source": row["source"],
        "origin": entry["origin"],
        "prior_level": entry["prior_level"],
        "difficulty": label,
        "graded": graded,
        "successes": successes,
        "reward_by_seed": rewards,
        "ungraded_seeds": ungraded,
        "failed_retry_seeds": failed_retries,
        "skipped_seeds": skipped,
        "status": status,
    }


def report(queue):
    plan, entries, binding = load(queue)
    with claim(queue / ".report.lock", blocking=True):
        results = [score_task(queue, binding, entry) for entry in entries]
        domain_summary = {}
        for domain in sorted(plan["domains"]):
            items = [result for result in results if result["domain"] == domain]
            ungraded = sum(len(item["ungraded_seeds"]) for item in items)
            excluded_ungraded = sum(
                len(item["ungraded_seeds"]) for item in items if item["status"].startswith("exclude_")
            )
            domain_summary[domain] = {
                "tasks": len(items),
                "planned_rollouts": len(items) * len(SEEDS),
                "graded_rollouts": sum(item["graded"] for item in items),
                "ungraded_rollouts": ungraded - excluded_ungraded,
                "excluded_ungraded_rollouts": excluded_ungraded,
                "skipped_rollouts": sum(len(item["skipped_seeds"]) for item in items),
                "skipped_reasons": dict(
                    Counter(reason for item in items for reason in item["skipped_seeds"].values())
                ),
                "status": dict(Counter(item["status"] for item in items)),
                "difficulty": dict(Counter(item["difficulty"] for item in items if item["difficulty"])),
                "eligible_difficulty": dict(
                    Counter(item["difficulty"] for item in items if item["status"] == "eligible")
                ),
            }
        summary = {"plan_sha256": binding, "release": plan["release"], "domains": domain_summary}
        pool.atomic(queue / "by-task.jsonl", b"".join(pool.canonical(row) + b"\n" for row in results))
        write(queue / "summary.json", summary)
    return summary


def publish_release(queue):
    plan, entries, binding = load(queue)
    source_release, original = pool.catalog(plan["release"])
    if entries != select_tasks(source_release, original):
        raise ValueError("The rescreen queue does not match the frozen App Easy and Support cohort")
    summary = report(queue)
    report_path = queue / "by-task.jsonl"
    payload = report_path.read_bytes()
    decisions = [json.loads(line) for line in payload.splitlines()]
    if summary["plan_sha256"] != binding or any(d["status"] in ("pending", "ungraded") for d in decisions):
        raise ValueError("Complete the rescreen before publishing its training data")

    original_levels = RouteLabels.load(original, release=source_release).levels
    cohort = {entry["row"]["id"] for entry in entries}
    retained = [row for row in original if row["domain"] in pool.NON_SWE_DOMAINS and row["id"] not in cohort]
    levels = {row["id"]: original_levels[row["id"]] for row in retained}
    exclusions = {}
    for entry, decision in zip(entries, decisions, strict=True):
        row = entry["row"]
        uid = row["id"]
        if (decision["id"], decision["domain"]) != (uid, row["domain"]):
            raise ValueError("The rescreen report differs from its planned cohort")
        status = decision["status"]
        if status != "eligible" and not status.startswith("exclude_0_of_"):
            exclusions[uid] = status
            continue
        levels[uid] = decision["difficulty"]
        measurement = {
            "model": plan["student"]["model"],
            "revision": plan["student"]["revision"],
            "attempts": decision["graded"],
            "successes": decision["successes"],
            "correct_by_seed": {seed: reward == 1 for seed, reward in decision["reward_by_seed"].items()},
            "screen_report": os.path.relpath(report_path, pool.BASE),
        }
        if row["domain"] == "support":
            measurement.update(
                customer_output_tokens=plan["customer"]["max_output_tokens"], skipped_by_seed=decision["skipped_seeds"]
            )
        retained.append({**row, "metadata": {**row.get("metadata", {}), "difficulty_measurement": measurement}})

    source = read(pool.release_path(source_release, ".manifest.json"))
    manifest = pool.publish(
        retained,
        source["source_digests"],
        source["panels"],
        source["panel_sha256"],
        source["excluded_global_overlap"],
        levels=levels,
        activate=False,
        derivation={
            **source["derivation"],
            "e4b_app_easy_support_rescreen": {
                "source_release": source_release,
                "plan_sha256": binding,
                "report_sha256": pool.digest(payload),
                "excluded_ids": exclusions,
            },
        },
    )
    return {
        "release": manifest["release"],
        "domains": manifest["domains"],
        "routing": materialize(manifest["release"]),
    }


def launch(args, *, native_smoke=False):
    import litellm
    from loguru import logger

    from competition.gemma12b.agents.serving import server

    if (
        args.workers < len(SEEDS)
        or args.workers % len(SEEDS)
        or args.attempt < 1
        or (args.limit is not None and args.limit < 1)
    ):
        raise ValueError("Workers must be a positive multiple of eight and attempt and limit must be positive")
    student_gpus = args.student_gpus.split(",")
    devices = [*student_gpus, args.customer_gpu]
    if any(not gpu.isdecimal() for gpu in devices) or len(set(devices)) != len(devices):
        raise ValueError("Student and customer must use distinct GPU indices")
    if min(args.student_sequences, args.customer_sequences) < 1:
        raise ValueError("Serving sequence limits must be positive")
    if not 1 <= args.port < 65535:
        raise ValueError("Two adjacent TCP ports are required")
    _, entries, _ = load(args.queue)
    if not any(
        seeds_to_run(task_dir(args.queue, entry["row"]), args.attempt)
        for entry in (entries if args.limit is None else entries[: args.limit])
    ):
        return True
    for checkpoint, revision in ((STUDENT, MODEL_REVISION), (oprd100.REFERENCE, CUSTOMER_REVISION)):
        metadata = checkpoint / ".cache/huggingface/download/config.json.metadata"
        if metadata.read_text().splitlines()[0] != revision or not (checkpoint / "model.safetensors").is_file():
            raise ValueError(f"Expected the pinned stock checkpoint at {checkpoint}")
    logger.disable("tau2")
    litellm.suppress_debug_info = True
    stop = threading.Event()

    def shutdown(*_):
        stop.set()

    handlers = {sig: signal.signal(sig, shutdown) for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        with ExitStack() as stack:

            def serve(checkpoint, role, port, gpus, sequences):
                alias = f"e4b-relabel-{role}"
                serve_script = pool.ROOT / "competition/gemma12b/agents/serve.sh"
                command = [
                    "env",
                    "HALO_NATIVE_SCREEN=1",
                    "bash",
                    str(serve_script),
                    str(checkpoint),
                    alias,
                    str(port),
                    gpus,
                ]
                log = args.queue / f"{HOST}-{os.getpid()}-{role}.log"
                url = stack.enter_context(
                    server(
                        checkpoint,
                        alias,
                        port,
                        gpus,
                        log,
                        images=False,
                        sequences_per_replica=sequences,
                        launch_command=command,
                        cancel=stop,
                    )
                )
                return alias, url

            student = serve(STUDENT, "student", args.port, args.student_gpus, args.student_sequences)
            customer = serve(oprd100.REFERENCE, "customer", args.port + 1, args.customer_gpu, args.customer_sequences)

            def evaluate(row, seed, folder):
                if row["domain"] == "app":
                    return app_trial(row, seed, folder, student)
                return support_trial(row, seed, folder, student, customer)

            if native_smoke:
                work(args.queue, evaluate, workers=args.workers, limit=2, stop=stop)
                work(args.queue, evaluate, workers=args.workers, attempt=2, limit=2, stop=stop)
                _, _, binding = load(args.queue)
                probes = [score_task(args.queue, binding, entry) for entry in entries[:2]]
                if {r["domain"] for r in probes} != {"app", "support"} or any(
                    r["graded"] < (len(SEEDS) if r["domain"] == "app" else MIN_GRADED_SEEDS)
                    or r["status"] in {"pending", "ungraded", "exclude_retry_failed"}
                    for r in probes
                ):
                    raise RuntimeError(f"Native AppWorld or Sierra grading smoke failed: {probes}")
                print("Native AppWorld and Sierra smoke grades complete", flush=True)
            work(args.queue, evaluate, workers=args.workers, attempt=args.attempt, limit=args.limit, stop=stop)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    return not stop.is_set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    commands.add_parser("report")
    commands.add_parser("publish", help="Publish the finished rescreen as an immutable no-SWE training release")
    runner = commands.add_parser("work")
    runner.add_argument("--student-gpus", default="0,1,2")
    runner.add_argument("--customer-gpu", default="3")
    runner.add_argument("--port", type=int, default=18476)
    runner.add_argument("--workers", type=int, default=48)
    runner.add_argument("--student-sequences", type=int, default=32, help="Active sequences per E4B replica")
    runner.add_argument("--customer-sequences", type=int, default=32, help="Active sequences on the customer replica")
    runner.add_argument("--attempt", type=int, default=1)
    runner.add_argument("--limit", type=int, help="Only process the first N entries, for a smoke run")
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps(prepare(args.queue), indent=2))
    elif args.command == "report":
        print(json.dumps(report(args.queue), indent=2))
    elif args.command == "publish":
        print(json.dumps(publish_release(args.queue), indent=2))
    else:
        launch(args)
        print(json.dumps(report(args.queue), indent=2))


if __name__ == "__main__":
    main()
