"""Screen the remaining native Telecom tasks in order of likely RL usefulness."""

# ruff: noqa: T201

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from competition.gemma12b.agents import support as frozen
from competition.gemma12b.mixed_rl import e4b_relabel as screen
from competition.gemma12b.mixed_rl import native_prescreen, pool, support
from competition.gemma12b.mixed_rl.routing import RouteLabels
from competition.gemma12b.mixed_rl.routing_scores import RoutingScores, materialize
from competition.gemma12b.mixed_rl.v2_release import report_counts

ORIGIN = "sierra_telecom_extension"
QUEUE = native_prescreen.BASE / "telecom-remainder-e4b-screen"


def fault_signature(row):
    fields, _ = frozen.keys("telecom", row)
    return next(iter(fields))[1]


def train_signatures(rows, native):
    areal = support.source()
    signatures = set()
    for row in rows:
        if row["domain"] != "support" or row["subdomain"] != "telecom":
            continue
        uid = row["source_id"]
        if row["source"] == "areal-tau2":
            signatures.add(fault_signature(areal[uid]))
        elif row["source"] == support.SIERRA_SOURCE:
            signatures.add(fault_signature(native[uid]))
        else:
            raise ValueError(f"Unrecognized Telecom training source: {row['source']}")
    return signatures


def telecom_references():
    folder = frozen.UPSTREAM / "data/tau2/domains/telecom"
    native = {r["id"]: r for r in frozen.read(folder / "tasks_full.json")}
    native.update((r["id"], r) for r in frozen.read(folder / "tasks.json"))
    test_ids = set(frozen.read(folder / "split_tasks.json")["test"])
    for panel in ("compare.json", "blind_final.json"):
        test_ids.update(
            r["task_id"]
            for r in frozen.read(frozen.PHASE / "agent-panels" / panel)["support"]
            if r["domain"] == "telecom"
        )
    return native, test_ids


def order_candidates(rows, metadata, signatures):
    def priority(row):
        uid = row["source_id"]
        item = metadata[uid]
        # On the first 240 tasks, mixed rewards were more common with shorter
        # reference solutions and with mobile-data issues than with MMS.
        return (
            int(item["expected_tool_calls"]),
            item["issue"] != "mobile_data_issue",
            int(item["num_composed_components"]),
            pool.digest(uid.encode()),
        )

    seen = set()
    by_priority = []
    for row in sorted(rows, key=priority):
        uid = row["source_id"]
        signature = signatures[uid]
        # Bring unique fault combinations forward within each call-count tier.
        calls, *rest = priority(row)
        by_priority.append(((calls, signature in seen, *rest), row))
        seen.add(signature)
    return [row for _, row in sorted(by_priority, key=lambda item: item[0])]


def prepare(queue):
    with screen.claim(queue / ".plan.lock", blocking=True):
        if (queue / "plan.json").exists():
            plan, _, _ = screen.load(queue)
            return plan
        base = native_prescreen.BASE
        audit = screen.read(base / "overlap-audit.json")
        payload = (base / "candidates.jsonl").read_bytes()
        if pool.digest(payload) != audit["candidate_manifest_sha256"]:
            raise ValueError("Native candidate manifest changed after the overlap audit")
        candidates = [r for line in payload.splitlines() if (r := json.loads(line))["candidate_pool"] == ORIGIN]
        prior_plan, _, _ = screen.load(native_prescreen.QUEUE)
        prior = [r for r in pool.lines(native_prescreen.QUEUE / "by-task.jsonl") if r["origin"] == ORIGIN]
        with (base / "telecom-extension-metadata.csv").open(newline="") as file:
            metadata = {r["task_id"]: r for r in csv.DictReader(file)}
        if {r["source_id"] for r in candidates} != metadata.keys() or len(candidates) != 1844:
            raise ValueError("Unexpected original Telecom expansion pool")
        already_screened = {r["id"] for r in prior}
        if already_screened != {r["id"] for r in candidates if metadata[r["source_id"]]["selected_240"] == "True"}:
            raise ValueError("The original prescreen and Telecom shortlist disagree")
        if len(prior) != 240 or any(r["status"] in ("pending", "ungraded") for r in prior):
            raise ValueError("The original Telecom prescreen is incomplete")

        release, train = pool.catalog(native_prescreen.resolve_v2_release(None))
        native, test_ids = telecom_references()
        test_signatures = {fault_signature(native[uid]) for uid in test_ids}
        test_families = {uid.split("[PERSONA:")[0] for uid in test_ids}
        training = train_signatures(train, native)
        signatures = {r["source_id"]: fault_signature(native[r["source_id"]]) for r in candidates}
        remaining, excluded = [], {}
        for row in candidates:
            uid = row["source_id"]
            if row["id"] in already_screened:
                continue
            reasons = []
            if signatures[uid] in training:
                reasons.append("training_fault_signature")
            if signatures[uid] in test_signatures or uid.split("[PERSONA:")[0] in test_families:
                reasons.append("evaluation_fault_signature_or_family")
            if reasons:
                excluded[row["id"]] = reasons
            else:
                remaining.append(row)
        if len(remaining) + len(excluded) + len(already_screened) != len(candidates) or not remaining:
            raise ValueError("Native Telecom overlap accounting is inconsistent")

        rows = order_candidates(remaining, metadata, signatures)
        entries = [
            {"row": native_prescreen.task_from_candidate(r), "prior_level": None, "origin": ORIGIN} for r in rows
        ]
        queue_data = b"".join(pool.canonical(r) + b"\n" for r in entries)
        plan = {
            "release": release,
            "entries_sha256": pool.digest(queue_data),
            "domains": {"support": len(entries)},
            "origins": {ORIGIN: len(entries)},
            "student": prior_plan["student"],
            "customer": prior_plan["customer"],
            "seeds": prior_plan["seeds"],
            "previously_screened": len(already_screened),
            "excluded_overlap": len(excluded),
            "evaluation_reference_tasks": len(test_ids),
            "reference_tool_call_counts": dict(
                sorted(Counter(int(metadata[r["source_id"]]["expected_tool_calls"]) for r in rows).items())
            ),
        }
        pool.atomic(queue / "queue.jsonl", queue_data)
        screen.write(queue / "overlap-audit.json", {"reference_release": release, "excluded": excluded})
        screen.write(queue / "plan.json", plan)
        return plan


def run(queue):
    prepare(queue)
    with (
        screen.claim(queue / ".run.lock", shared=True) as acquired,
        screen.claim(queue / f".worker-{screen.HOST}.lock") as host_available,
    ):
        if not acquired:
            raise RuntimeError("This Telecom queue is being published")
        if not host_available:
            raise RuntimeError(f"The Telecom prescreen is already running on {screen.HOST}")
        args = SimpleNamespace(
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
        try:
            if screen.launch(args):
                args.attempt = 2
                screen.launch(args)
        finally:
            report = screen.report(queue)
        return report


def publish(queue, *, allow_partial=False):
    with screen.claim(queue / ".run.lock") as acquired:
        if not acquired:
            raise RuntimeError("Stop the Telecom prescreen before publishing its results")
        plan, entries, binding = screen.load(queue)
        status = screen.report(queue)["domains"]["support"]["status"]
        if not allow_partial and any(status.get(state) for state in ("pending", "ungraded")):
            raise ValueError("Telecom screening is incomplete. Pass --allow-partial to publish finished candidates.")
        report = (queue / "by-task.jsonl").read_bytes()

    report_sha = pool.digest(report)
    version_path = native_prescreen.VERSION
    version = screen.read(version_path)
    if version.get("telecom_remainder_prescreen", {}).get("report_sha256") == report_sha:
        return version
    parent_key, rows = pool.catalog(version["release"])
    parent = screen.read(pool.release_path(parent_key, ".manifest.json"))
    levels = dict(RouteLabels.load(rows, release=parent_key).levels)
    native, test_ids = telecom_references()
    training = train_signatures(rows, native)
    test_signatures = {fault_signature(native[uid]) for uid in test_ids}
    test_families = {uid.split("[PERSONA:")[0] for uid in test_ids}
    report_path = queue / "reports" / f"{report_sha}.jsonl"
    added, overlap = {}, []
    for entry, line in zip(entries, report.splitlines(), strict=True):
        decision = json.loads(line)
        row = entry["row"]
        uid = row["id"]
        if (decision["id"], decision["domain"], entry["origin"]) != (uid, "support", ORIGIN):
            raise ValueError(f"Telecom report row differs from the frozen queue: {uid}")
        if decision["status"] != "eligible":
            continue
        source_id = row["source_id"]
        signature = fault_signature(native[source_id])
        if signature in test_signatures or source_id.split("[PERSONA:")[0] in test_families:
            raise ValueError(f"Telecom candidate overlaps evaluation: {uid}")
        if uid in levels or signature in training:
            overlap.append(uid)
            continue
        support.sierra_task(row)
        measured, level = native_prescreen.measured_row(entry, decision, plan, report_path)
        rows.append(measured)
        levels[uid] = level
        added[uid] = decision["successes"] / decision["graded"]
    if not added:
        raise ValueError("No new eligible Telecom tasks in the saved results")

    pool.atomic(report_path, report)
    provenance = {
        "parent_release": parent_key,
        "plan_sha256": binding,
        "report_sha256": report_sha,
        "report_path": str(report_path.relative_to(pool.ROOT)),
        "status": status,
        "added_by_difficulty": dict(Counter(levels[uid] for uid in added)),
        "overlapping_ids": overlap,
    }
    released = pool.publish(
        rows,
        {**parent["source_digests"], "telecom_remainder_prescreen": report_sha},
        parent["panels"],
        parent["panel_sha256"],
        parent["excluded_global_overlap"],
        levels=levels,
        activate=False,
        immutable_manifest=True,
        derivation={**parent["derivation"], "telecom_remainder_prescreen": provenance},
    )
    key = released["release"]
    materialize(key)
    labels = RouteLabels.from_levels(rows, levels)
    scores = RoutingScores.load(key, rows, labels)
    if any(uid in scores.excluded or scores.scores[uid] != rate for uid, rate in added.items()):
        raise ValueError("The released Telecom routing scores differ from their valid seed outcomes")
    counts = report_counts(rows, labels, scores)
    updated = {
        **version,
        "release": key,
        "telecom_remainder_prescreen": provenance,
        "domains": counts,
        "totals": {mode: sum(d[mode]["total"] for d in counts.values()) for mode in ("exclude_off", "exclude_on")},
    }
    with screen.claim(pool.BASE / ".catalog.lock", blocking=True):
        if screen.read(version_path) not in (version, updated):
            raise ValueError("v2.0 changed while publishing Telecom; retry against the current release")
        pool.atomic(version_path, pool.canonical(updated))
    screen.write(queue / "published-v2.0.json", updated)
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=QUEUE)
    parser.add_argument(
        "--allow-partial", action="store_true", help="Publish finished candidates from a stopped queue"
    )
    parser.add_argument("command", choices=("prepare", "run", "report", "publish"))
    args = parser.parse_args()
    queue = args.queue.resolve()
    if args.command == "publish":
        result = publish(queue, allow_partial=args.allow_partial)
    else:
        result = {"prepare": prepare, "run": run, "report": screen.report}[args.command](queue)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
