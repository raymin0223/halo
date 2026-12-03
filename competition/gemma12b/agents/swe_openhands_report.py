"""Compare the completed 48-issue OpenHands run with the normalized BM25 baseline."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

RUNS = Path(__file__).resolve().parents[3] / "private_record/phase1/runs"
DIAGNOSIS = RUNS / "swe-verified-baseline-diagnosis"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, text):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        handle.write(text)
    Path(handle.name).replace(path)


def paths(record, key):
    value = record[key]
    if not isinstance(value, list) or any(not isinstance(p, str) or not p for p in value):
        raise ValueError(f"Invalid file list for {key}")
    return set(value)


def baseline(diagnosis):
    retrieval = read(diagnosis / "retrieval-checks.json")
    diagnostic = read(diagnosis / "normalized-official/sensitivity-summary.json")
    originally_solved = {k for k, v in retrieval.items() if v["native_status"] == "resolved_ids"}
    previously_rejected = {k for k, v in retrieval.items() if v["native_status"] == "error_ids"}
    normalized = diagnostic["diagnostic_subset_ids"]
    groups = [set(ids) for ids in normalized.values()]
    if (
        len(retrieval) != 48
        or len(originally_solved) != 4
        or len(previously_rejected) != 33
        or set.union(*groups) != previously_rejected
        or sum(map(len, groups)) != 33
        or normalized["infrastructure_unconfirmed"]
    ):
        raise ValueError("Incomplete historical SWE-bench diagnostic")
    old = originally_solved | set(normalized["resolved"])
    expected = diagnostic["combined_48_sensitivity"]
    if len(old) != expected["resolved"] or len(old) != 11 or expected["total"] != 48:
        raise ValueError("The normalized comparator differs from the published 11/48")
    return retrieval, old


def make_report(run, diagnosis):
    retrieval, old = baseline(diagnosis)
    protocol = read(run / "protocol.json")
    grader = read(run / "grading-protocol.json")
    pred_file = run / "predictions.jsonl"
    pred_sha = sha(pred_file)
    if (
        protocol["method"] != "openhands-50"
        or grader["method"] != protocol["method"]
        or protocol["max_iterations"] != 50
        or protocol["attempts_per_issue"] != 1
        or protocol["weights_sha256"] != grader["weights_sha256"]
        or protocol["panel_sha256"] != grader["panel_sha256"]
        or pred_sha != grader["predictions_sha256"]
        or pred_sha != protocol["predictions_sha256"]
    ):
        raise ValueError("Mismatched OpenHands generation, grading or prediction records")
    native_path = run / f"gemma.{grader['run_id']}.json"
    native = read(native_path)
    scores = read(run / "scores.json")["scores"]
    predictions = [json.loads(line) for line in pred_file.read_bytes().splitlines()]
    resolved = {k for k, v in scores.items() if v == 1}
    if (
        set(scores) != set(retrieval)
        or any(type(v) is not int or v not in (0, 1) for v in scores.values())
        or set(native["submitted_ids"]) != set(retrieval)
        or resolved != set(native["resolved_ids"])
        or len(predictions) != 48
        or {p["instance_id"] for p in predictions} != set(retrieval)
    ):
        raise ValueError("Expected native outcomes and predictions for all 48 development issues")

    episodes = {}
    for p in predictions:
        key = p["instance_id"]
        record = read(run / "patches" / f"{key}.json")
        turns = record["turns"]
        if (
            any(record[f] != p[f] for f in ("instance_id", "model_name_or_path", "model_patch"))
            or record["status"] != "completed"
            or type(turns) is not int
            or not 0 <= turns <= 50
            or not record["stop_reason"]
        ):
            raise ValueError(f"Incomplete or inconsistent trajectory for {key}")
        labels = retrieval[key]
        reference = paths(labels, "reference_paths")
        supplied = bool(reference & paths(labels, "supplied_paths"))
        if not reference or supplied != labels["any_reference_file"]:
            raise ValueError(f"Inconsistent historical file-retrieval labels for {key}")
        read_reference = reference & paths(record, "read_files")
        changed_reference = reference & paths(record, "changed_files")
        episodes[key] = {
            "baseline_supplied_reference": supplied,
            "normalized_baseline_resolved": key in old,
            "resolved": key in resolved,
            "reference_files_read": len(read_reference),
            "reference_files_changed": len(changed_reference),
            "turns": turns,
            "stop_reason": record["stop_reason"],
        }
    missing = [e for e in episodes.values() if not e["baseline_supplied_reference"]]
    if len(missing) != 28:
        raise ValueError("Historical zero-overlap cohort differs from the published 28 issues")
    return {
        "issues": len(episodes),
        "resolved": len(resolved),
        "normalized_baseline_resolved": len(old),
        "original_zero_overlap": {
            "issues": len(missing),
            "read_reference": sum(bool(e["reference_files_read"]) for e in missing),
            "changed_reference": sum(bool(e["reference_files_changed"]) for e in missing),
            "resolved": sum(e["resolved"] for e in missing),
            "read_reference_and_resolved": sum(bool(e["reference_files_read"]) and e["resolved"] for e in missing),
        },
        "retained": sorted(old & resolved),
        "lost": sorted(old - resolved),
        "gained": sorted(resolved - old),
        "turns": {
            "median": median(e["turns"] for e in episodes.values()),
            "used_all_50": sum(e["turns"] == 50 for e in episodes.values()),
            "iteration_limit_stops": sum(e["stop_reason"] == "iteration_limit" for e in episodes.values()),
            "stop_reasons": dict(sorted(Counter(e["stop_reason"] for e in episodes.values()).items())),
        },
        "provenance": {
            "checkpoint_sha256": protocol["weights_sha256"],
            "panel_sha256": protocol["panel_sha256"],
            "predictions_sha256": pred_sha,
            "scores_sha256": sha(run / "scores.json"),
            "native_report_sha256": sha(native_path),
            "retrieval_checks_sha256": sha(diagnosis / "retrieval-checks.json"),
            "sensitivity_summary_sha256": sha(diagnosis / "normalized-official/sensitivity-summary.json"),
        },
        "episodes": dict(sorted(episodes.items())),
    }


def markdown(report):
    cohort = report["original_zero_overlap"]
    turns = report["turns"]
    stopped = turns["iteration_limit_stops"]
    total = report["resolved"]
    body = [
        "# OpenHands evaluation on SWE-bench Verified",
        "",
        f"OpenHands resolved **{total}/48 ({total / 48:.2%})** in one trajectory per issue. "
        "The historical comparison uses 11/48 confirmed resolutions after normalizing diff headers and hunk lengths. "
        "Four had passed the original verbatim evaluation and seven passed the normalization diagnostic.",
        "",
        "## Issues without a reference file in the original BM25 prompt",
        "",
        "| Outcome | Issues out of 28 |",
        "| --- | ---: |",
        f"| Explicitly read a file modified by the reference patch | {cohort['read_reference']} |",
        f"| Changed a file modified by the reference patch | {cohort['changed_reference']} |",
        f"| Passed the official tests | {cohort['resolved']} |",
        f"| Both explicitly read a reference file and passed | {cohort['read_reference_and_resolved']} |",
        "",
        "The read count uses successful explicit file-read actions. Shell commands can expose file contents "
        "without registering an explicit read. A valid fix can modify a different file from the reference. "
        "The retrospective overlap counts do not establish which action caused a task to pass.",
        "",
        "## Paired outcomes against the normalized baseline",
        "",
        "| Outcome | Count | Issue IDs |",
        "| --- | ---: | --- |",
    ]
    for category, label in (
        ("retained", "Passed both"),
        ("lost", "Passed only the baseline"),
        ("gained", "Passed only OpenHands"),
    ):
        ids = report[category]
        body.append(f"| {label} | {len(ids)} | {', '.join(f'`{i}`' for i in ids) or 'None'} |")
    body.extend(
        [
            "",
            "## Trajectory length",
            "",
            f"The median was {turns['median']:g} turns. {turns['used_all_50']} trajectories used all 50 turns "
            f"and {stopped} ended because the controller reached its iteration limit.",
            "",
            "| Stop reason | Issues |",
            "| --- | ---: |",
            *(f"| `{reason}` | {count} |" for reason, count in turns["stop_reasons"].items()),
            "",
        ]
    )
    return "\n".join(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Completed OpenHands run directory")
    parser.add_argument(
        "--diagnosis", default=DIAGNOSIS, type=Path, help="Historical SWE baseline diagnosis directory"
    )
    args = parser.parse_args()
    result = make_report(args.run, args.diagnosis)
    write(args.run / "comparison.json", json.dumps(result, indent=2) + "\n")
    write(args.run / "comparison.md", markdown(result))
