"""Screen the audited AppWorld and Sierra train tasks and extend the pinned v2.0 pool."""

# ruff: noqa: T201

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from competition.gemma12b.agents import support as frozen_support
from competition.gemma12b.mixed_rl import appworld_native, e4b_relabel, pool, support
from competition.gemma12b.mixed_rl.routing import RouteLabels
from competition.gemma12b.mixed_rl.routing_scores import RoutingScores, materialize
from competition.gemma12b.mixed_rl.v2_release import report_counts

PARENT = "97ef1fe52d952a35fb2b2df8dc40f5b9e5548c4ec4dbc78e18f31fdaff206f83"
BASE = pool.BASE / "native-appworld-tau2-prescreen-97ef1fe5"
CANDIDATES = BASE / "candidates-telecom240.jsonl"
QUEUE = BASE / "e4b-screen"
VERSION = pool.BASE / "rl-pool-v2.0.json"
SEEDS = e4b_relabel.SEEDS


def resolve_v2_release(run_dir):
    if run_dir is not None:
        frozen = run_dir / "rounds/round-0/round.json"
        if frozen.is_file():
            return e4b_relabel.read(frozen)["release"]
    return e4b_relabel.read(VERSION)["release"]


def task_from_candidate(candidate):
    info = {k: candidate[k] for k in ("id", "source", "source_id", "source_split", "revision")}
    domain = candidate["domain"]
    if info["source"] == appworld_native.SOURCE:
        if domain != "app" or info["source_split"] != "train":
            raise ValueError("Expected official AppWorld train data")
        data = appworld_native.task_spec(info["source_id"])
        row = {
            **info,
            "domain": "app",
            "prompt": json.loads(data)["instruction"],
            "private": {"task_sha256": pool.digest(data)},
        }
        appworld_native.verify_task(row)
        return row
    if info["source"] != support.SIERRA_SOURCE or info["revision"] != frozen_support.REV:
        raise ValueError("Expected the pinned Sierra train fixture")
    raw = support.sierra_tasks(domain, info["source_split"])[info["source_id"]]
    criteria = support.native_task(raw).evaluation_criteria
    if not criteria or not criteria.reward_basis or any(b.value == "NL_ASSERTION" for b in criteria.reward_basis):
        raise ValueError(f"Unsupported official reward for {info['id']}")
    return {
        **info,
        "domain": "support",
        "subdomain": domain,
        "prompt": raw.get("ticket") or f"Assist the customer according to the {domain} policy.",
        "private": {"task_sha256": frozen_support.sha(raw)},
    }


def prepare(queue):
    candidate_data = CANDIDATES.read_bytes()
    candidates = [json.loads(line) for line in candidate_data.splitlines()]
    allowed = {row["id"]: row for row in pool.lines(BASE / "candidates.jsonl")}
    if len({row["id"] for row in candidates}) != 476 or len(candidates) != 476:
        raise ValueError("Expected the 476 audited and selected candidates")
    if any(allowed.get(row["id"]) != row for row in candidates):
        raise ValueError("Shortlist contains an item outside the overlap-audited pool")
    expected = {
        "appworld_train": 90,
        "sierra_airline_train": 26,
        "sierra_retail_train": 59,
        "sierra_telecom_train": 61,
        "sierra_telecom_extension": 240,
    }
    if Counter(row["candidate_pool"] for row in candidates) != expected:
        raise ValueError("Unexpected native prescreen candidate counts")
    items = [
        {"row": task_from_candidate(row), "prior_level": None, "origin": row["candidate_pool"]} for row in candidates
    ]
    probes = [next(item for item in items if item["row"]["domain"] == domain) for domain in ("app", "support")]
    entries = probes + sorted(
        (item for item in items if item not in probes),
        key=lambda item: pool.digest(item["row"]["id"].encode()),
    )
    data = b"".join(pool.canonical(entry) + b"\n" for entry in entries)
    plan = {
        "release": PARENT,
        "source_sha256": pool.digest(candidate_data),
        "entries_sha256": pool.digest(data),
        "domains": dict(Counter(entry["row"]["domain"] for entry in entries)),
        "origins": expected,
        "seeds": sorted(SEEDS),
        "student": {
            "model": e4b_relabel.MODEL,
            "revision": e4b_relabel.MODEL_REVISION,
            "thinking": True,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "max_output_tokens": e4b_relabel.MAX_OUTPUT_TOKENS,
        },
        "customer": {
            "model": "google/gemma-4-12B-it",
            "revision": e4b_relabel.CUSTOMER_REVISION,
            "temperature": 0,
            "max_output_tokens": e4b_relabel.MAX_OUTPUT_TOKENS,
        },
    }
    with e4b_relabel.claim(queue / ".plan.lock", blocking=True):
        path = queue / "plan.json"
        if path.exists():
            if e4b_relabel.read(path) != plan or (queue / "queue.jsonl").read_bytes() != data:
                raise ValueError("Native prescreen queue differs from the prepared candidates")
        else:
            pool.atomic(queue / "queue.jsonl", data)
            e4b_relabel.write(path, plan)
    return plan


def measured_row(entry, decision, plan, report_path):
    row = entry["row"]
    status = decision["status"]
    if status in ("pending", "ungraded"):
        raise ValueError(f"Native prescreen has not finished for {row['id']}")
    if row["domain"] == "app" and decision["graded"] != len(SEEDS):
        return None, "appworld_requires_eight_grades"
    if status != "eligible" and not status.startswith("exclude_0_of_"):
        return None, status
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
            customer_output_tokens=plan["customer"]["max_output_tokens"],
            skipped_by_seed=decision["skipped_seeds"],
        )
    return {**row, "metadata": {"difficulty_measurement": measurement}}, decision["difficulty"]


def publish(queue):
    plan, entries, binding = e4b_relabel.load(queue)
    if plan != prepare(queue):
        raise ValueError("Native prescreen has a different plan")
    summary = e4b_relabel.report(queue)
    report_path = queue / "by-task.jsonl"
    report = report_path.read_bytes()
    if summary["plan_sha256"] != binding:
        raise ValueError("Report has a different native prescreen plan")
    _, rows = pool.catalog(PARENT)
    labels = dict(RouteLabels.load(rows, release=PARENT).levels)
    excluded = {}
    added = Counter()
    for entry, line in zip(entries, report.splitlines(), strict=True):
        decision = json.loads(line)
        uid = entry["row"]["id"]
        if (decision["id"], decision["domain"]) != (uid, entry["row"]["domain"]) or uid in labels:
            raise ValueError(f"Invalid or duplicate native report ID: {uid}")
        row, label = measured_row(entry, decision, plan, report_path)
        if row is None:
            excluded[uid] = label
            continue
        rows.append(row)
        labels[uid] = label
        added[entry["origin"]] += 1
    if not added:
        raise ValueError("The native prescreen did not produce any publishable tasks")
    parent = e4b_relabel.read(pool.release_path(PARENT, ".manifest.json"))
    original_version = e4b_relabel.read(VERSION)
    if original_version["release"] != PARENT and original_version.get("native_parent_release") != PARENT:
        raise ValueError("v2.0 changed during the native prescreen")
    released = pool.publish(
        rows,
        {**parent["source_digests"], "native_prescreen": pool.digest(report)},
        parent["panels"],
        parent["panel_sha256"],
        parent["excluded_global_overlap"],
        levels=labels,
        activate=False,
        immutable_manifest=True,
        derivation={
            **parent["derivation"],
            "native_prescreen": {"parent_release": PARENT, "plan_sha256": binding, "excluded": excluded},
        },
    )
    key = released["release"]
    materialize(key)
    route_labels = RouteLabels.from_levels(rows, labels)
    scores = RoutingScores.load(key, rows, route_labels)
    counts = report_counts(rows, route_labels, scores)
    record = {
        "version": "v2.0",
        "release": key,
        "source_release": original_version["source_release"],
        "native_parent_release": PARENT,
        "native_added_by_source": dict(added),
        "native_excluded": dict(Counter(excluded.values())),
        "native_prescreen_report": str(report_path.relative_to(pool.ROOT)),
        "domains": counts,
        "totals": {
            mode: sum(item[mode]["total"] for item in counts.values()) for mode in ("exclude_off", "exclude_on")
        },
    }
    with e4b_relabel.claim(pool.BASE / ".catalog.lock", blocking=True):
        current = e4b_relabel.read(VERSION)
        if current != original_version and current != record:
            raise ValueError("v2.0 changed while publishing the native prescreen")
        if current["release"] not in (PARENT, key):
            raise ValueError("Refusing to replace a different v2.0 revision")
        if current["release"] == PARENT:
            backup = VERSION.with_name("rl-pool-v2.0-original.json")
            if backup.exists() and e4b_relabel.read(backup) != current:
                raise ValueError("Original v2.0 version backup differs")
            pool.atomic(backup, pool.canonical(current))
        pool.atomic(VERSION, pool.canonical(record))
    e4b_relabel.write(queue / "published-v2.0.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=QUEUE)
    parser.add_argument("command", choices=("prepare", "run", "report", "publish"))
    args = parser.parse_args()
    queue = args.queue.resolve()
    if args.command == "run":
        prepare(queue)
        with e4b_relabel.claim(queue / ".run.lock") as acquired:
            if not acquired:
                raise RuntimeError("Native prescreen already running")
            runtime = SimpleNamespace(
                queue=queue,
                student_gpus="0,1,2",
                customer_gpu="3",
                port=18476,
                student_sequences=32,
                customer_sequences=32,
                workers=48,
                limit=None,
                attempt=1,
            )
            e4b_relabel.launch(runtime, native_smoke=True)
            runtime.attempt = 2
            e4b_relabel.launch(runtime)
            result = publish(queue)
    else:
        result = {"prepare": prepare, "report": e4b_relabel.report, "publish": publish}[args.command](queue)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
