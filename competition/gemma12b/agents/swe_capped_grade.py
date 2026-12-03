"""Grade the fresh 100-iteration trials on the 11 SWE issues that reached the original iteration limit."""

import argparse
import fcntl
import json
from importlib.metadata import version
from pathlib import Path

from swe import HARNESS_VERSION, OUT, SOURCES, digest, grade_native, lines, read_lines, write_json
from swe_capped_snapshots import grade_snapshots
from swe_grading import preserve_grader
from swe_openhands_report import read, sha, write
from swe_workspace import _image, docker_client

BASELINE = OUT / "runs/base-openhands50-extended.agents/swe"
AGENTS = Path(__file__).resolve().parent
DATA = "swe_verified"
METHOD = "openhands-100-capped"


def sealed_trials(output, baseline):
    protocol = read(output / "protocol.json")
    pred_file = output / "predictions.jsonl"
    if not pred_file.is_file() or protocol.get("predictions_sha256") != sha(pred_file):
        raise ValueError("Complete and seal all 11 generation records before grading")
    old = read(baseline / "protocol.json")
    panel = read(OUT / "agent-panels/compare.json")["swe"]
    full_ids = {r["id"] for r in panel}
    shared = (
        "weights_sha256",
        "model",
        "sdk_version",
        "harness",
        "generation",
        "context_tokens",
        "seed_policy",
        "episode_timeout_seconds",
    )
    if (
        len(panel) != 48
        or len(full_ids) != 48
        or old["method"] != "openhands-50"
        or old["max_iterations"] != 50
        or old["attempts_per_issue"] != 1
        or old["panel_sha256"] != digest(lines(panel))
        or protocol["parent_panel_sha256"] != old["panel_sha256"]
        or protocol["baseline_protocol_sha256"] != sha(baseline / "protocol.json")
        or protocol["baseline_predictions_sha256"] != sha(baseline / "predictions.jsonl")
        or old["predictions_sha256"] != protocol["baseline_predictions_sha256"]
        or protocol["method"] != METHOD
        or protocol["max_iterations"] != 100
        or protocol["attempts_per_issue"] != 1
        or protocol["mode"] != "fresh_replay_from_base_commit"
        or any(protocol[k] != old[k] for k in shared)
        or protocol["harness"] != HARNESS_VERSION
    ):
        raise ValueError("Incompatible parent run or 100-iteration generation protocol")
    records = {key: read(baseline / "trajectories" / key / "sdk-result.json") for key in full_ids}
    cohort = sorted(k for k, r in records.items() if r["stop_reason"] == "iteration_limit")
    predictions = read_lines(pred_file)
    if (
        any(row["instance_id"] != key or row["status"] != "completed" for key, row in records.items())
        or len(cohort) != 11
        or any(records[key]["turns"] != 50 for key in cohort)
        or protocol["instance_ids"] != cohort
        or protocol["panel_sha256"] != digest(lines(cohort))
        or [p["instance_id"] for p in predictions] != cohort
        or {p.stem for p in (output / "patches").glob("*.json")} != set(cohort)
        or {p.name for p in (output / "trajectories").iterdir()} != set(cohort)
    ):
        raise ValueError("Generation IDs differ from the exact original iteration-limit cohort")
    episodes = {}
    for pred in predictions:
        key = pred["instance_id"]
        trace = output / "trajectories" / key
        entry = read(output / "patches" / f"{key}.json")
        result = read(trace / "sdk-result.json")
        with (trace / "sdk-events.jsonl").open() as events:
            header = json.loads(events.readline())
        seed = int(digest("42:" + key)[:8], 16)
        expected = {
            "instance": key,
            "model": protocol["model"],
            "seed": seed,
            "max_iterations": 100,
            "context": protocol["context_tokens"],
            "max_new": protocol["generation"]["max_tokens"],
            **{k: protocol["generation"][k] for k in ("temperature", "top_p", "top_k", "thinking")},
        }
        if (
            set(pred) != {"instance_id", "model_name_or_path", "model_patch"}
            or pred["model_name_or_path"] != "gemma"
            or not isinstance(pred["model_patch"], str)
            or any(entry[k] != val for k, val in pred.items())
            or any(entry[k] != val for k, val in result.items())
            or any(header[k] != val for k, val in expected.items())
            or entry["seed"] != seed
            or result["status"] != "completed"
            or not 0 <= result["turns"] <= 100
            or entry["image_id"] != read(baseline / "patches" / f"{key}.json")["image_id"]
        ):
            raise ValueError(f"Prediction differs from completed trajectory or original fixture for {key}")
        episodes[key] = {
            "turns": result["turns"],
            "stop_reason": result["stop_reason"],
            "image_id": entry["image_id"],
            "patch_sha256": digest(pred["model_patch"]),
            "sdk_result_sha256": sha(trace / "sdk-result.json"),
            "events_sha256": sha(trace / "sdk-events.jsonl"),
        }
    if set(protocol["implementations"]) != set(old["implementations"]) | {"swe_openhands_capped.py"} or any(
        Path(k).name != k or sha(AGENTS / k) != v for k, v in protocol["implementations"].items()
    ):
        raise ValueError("The recorded generator source differs from the current checkout")
    return protocol, {r["id"]: r for r in panel if r["id"] in episodes}, episodes


def grade(output, baseline, protocol, rows, episodes):
    prior = read(baseline / "grading-protocol.json")
    # The original native run sealed the exact official SWE-bench rows used to grade the parent panel.
    dataset = baseline / "grading-data.jsonl"
    if (
        prior["dataset_sha256"] != sha(dataset)
        or prior["predictions_sha256"] != protocol["baseline_predictions_sha256"]
        or prior["verified_revision"] != SOURCES[DATA]["revision"]
        or version("swebench") != HARNESS_VERSION
    ):
        raise ValueError("The official dataset or harness differs from the original evaluation")
    subset = [r for r in read_lines(dataset) if r["instance_id"] in rows]
    if (
        len(subset) != 11
        or {r["instance_id"] for r in subset} != set(rows)
        or any(r["base_commit"] != rows[r["instance_id"]]["base_commit"] for r in subset)
    ):
        raise ValueError("Incomplete or mismatched official grading rows")
    data = lines(subset)
    run_id = "openhands-100-capped-v1-" + protocol["predictions_sha256"][:16]
    manifest = {
        "run_id": run_id,
        "method": METHOD,
        "harness": HARNESS_VERSION,
        "weights_sha256": protocol["weights_sha256"],
        "generation_protocol_sha256": sha(output / "protocol.json"),
        "panel_sha256": protocol["panel_sha256"],
        "predictions_sha256": protocol["predictions_sha256"],
        "parent_grading_protocol_sha256": sha(baseline / "grading-protocol.json"),
        "verified_revision": prior["verified_revision"],
        "dataset_sha256": digest(data),
        "native_grader_sha256": sha(AGENTS / "swe.py"),
        "cohort_grader_sha256": sha(Path(__file__)),
    }
    run_native(output, rows, episodes, manifest, (output / "predictions.jsonl").read_text(), data)
    return read(output / "grading-protocol.json")


def run_native(output, rows, episodes, manifest, predictions, data):
    dest = output / "grading-protocol.json"
    if dest.is_file():
        recorded = read(dest)
        for key in ("native_grader_sha256", "cohort_grader_sha256"):
            preserve_grader(manifest, recorded, key)
        if recorded != manifest:
            raise ValueError("Grading inputs changed in an existing run directory")
    elif any(
        (output / name).exists() for name in ("logs/run_evaluation", "scores.json", f"gemma.{manifest['run_id']}.json")
    ):
        raise ValueError("Existing grading results lack a matching input manifest")
    else:
        write_json(dest, manifest)
    for name, text in (
        ("grading-data.jsonl", data),
        ("grading-predictions.jsonl", predictions),
    ):
        path = output / name
        if path.exists():
            if sha(path) != digest(text):
                raise ValueError(f"Existing grading snapshot differs: {path}")
        else:
            write(path, text)
    if not (output / "scores.json").is_file():
        with docker_client() as client:
            for key, row in rows.items():
                tag = "swebench/sweb.eval.x86_64." + key.replace("__", "_1776_").lower() + ":latest"
                if (
                    _image(row, client) != episodes[key]["image_id"]
                    or client.images.get(tag).id != episodes[key]["image_id"]
                ):
                    raise ValueError(f"Official fixture tag differs from pinned generation image for {key}")
            grade_native(
                output,
                set(rows),
                output / "grading-predictions.jsonl",
                output / "grading-data.jsonl",
                manifest["run_id"],
            )


def paired(output, baseline, episodes, grading):
    native_path = output / f"gemma.{grading['run_id']}.json"
    native = read(native_path)
    new = read(output / "scores.json")["scores"]
    raw_path = baseline / "scores.json"
    raw = read(raw_path)["scores"]
    adjudicated = read(baseline / "adjudicated-scores.json")
    adjusted = adjudicated["scores"]
    reference = read(baseline / "grading-protocol.json")
    old_native = read(baseline / f"gemma.{reference['run_id']}.json")
    if (
        set(new) != set(episodes)
        or set(native["submitted_ids"]) != set(new)
        or {k for k, v in new.items() if v} != set(native["resolved_ids"])
        or any(type(v) is not int or v not in (0, 1) for v in new.values())
        or {k for k, v in raw.items() if v} != set(old_native["resolved_ids"])
        or set(raw) != set(old_native["submitted_ids"])
        or len(raw) != 48
        or set(raw) != set(adjusted)
        or adjudicated["initial_native_score"]["sha256"] != sha(raw_path)
    ):
        raise ValueError("Native and task-level outcomes differ")
    changes = {k for k in raw if raw[k] != adjusted[k]}
    if changes != set(adjudicated["supplemental_reports"]):
        raise ValueError("Unexpected change in the adjudicated parent scores")
    for key, supplement in adjudicated["supplemental_reports"].items():
        artifact = baseline / supplement["file"]
        if sha(artifact) != supplement["sha256"] or read(artifact)[key]["resolved"] != bool(adjusted[key]):
            raise ValueError(f"Invalid adjudication evidence for {key}")
    details = {
        k: {**episodes[k], "old_raw": raw[k], "old_adjudicated": adjusted[k], "new_raw": new[k]} for k in sorted(new)
    }
    variants = {}
    for label, base in (("original_native", raw), ("original_adjudicated", adjusted)):
        old = {k for k in new if base[k]}
        now = {k for k in new if new[k]}
        variants[label] = {
            "prior_11": len(old),
            "prior_48": sum(base.values()),
            "new_11": len(now),
            "combined_48": sum(base.values()) - len(old) + len(now),
            "gained": sorted(now - old),
            "lost": sorted(old - now),
            "retained": sorted(old & now),
        }
    result = {
        "scores_sha256": sha(output / "scores.json"),
        "native_report_sha256": sha(native_path),
        "grading_protocol_sha256": sha(output / "grading-protocol.json"),
        "parent_scores_sha256": sha(raw_path),
        "parent_adjudicated_sha256": sha(baseline / "adjudicated-scores.json"),
        "comparison": variants,
        "episodes": details,
    }
    write_json(output / "comparison.json", result)
    body = [
        "# SWE-bench iteration-limit cohort",
        "",
        f"The fresh 100-iteration trials resolved **{sum(new.values())}/11** tasks. Each selected issue received one "
        "new trajectory from its original base commit. The 11 were selected because their original trials reached "
        "the 50-iteration cap. Sampling variation can contribute to differences between the two runs.",
        "",
        "| 50-iteration baseline | Original 11 | New 11 | Gained | Lost | Original 48 | Combined 48 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, desc in (("original_native", "Raw native"), ("original_adjudicated", "With verified adjudication")):
        c = variants[label]
        body.append(
            f"| {desc} | {c['prior_11']} | {c['new_11']} | {len(c['gained'])} | {len(c['lost'])} | {c['prior_48']} | {c['combined_48']} |"
        )
    body.extend(
        [
            "",
            "The combined count replaces the 11 selected outcomes and carries forward the other 37. "
            "It describes a mixed evaluation with two iteration budgets.",
            "",
            "| Issue | Original native | Original adjudicated | New native | Iterations | Stop reason |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    body.extend(
        f"| `{k}` | {r['old_raw']} | {r['old_adjudicated']} | {r['new_raw']} | {r['turns']} | `{r['stop_reason']}` |"
        for k, r in details.items()
    )
    write(output / "comparison.md", "\n".join(body) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    args = parser.parse_args()
    output = args.output.resolve(strict=True)
    baseline = args.baseline.resolve(strict=True)
    if output == baseline:
        raise ValueError("Use a separate output directory for the capped-cohort experiment")
    with (
        (output / ".openhands.lock").open("a") as episode_lock,
        (output / ".openhands-grade.lock").open("a") as grade_lock,
    ):
        fcntl.flock(episode_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(grade_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol, rows, episodes = sealed_trials(output, baseline)
        grading = grade(output, baseline, protocol, rows, episodes)
        paired(output, baseline, episodes, grading)
        if protocol.get("snapshots_50_sha256"):
            grade_snapshots(output, protocol, rows, episodes, grading, run_native)


if __name__ == "__main__":
    main()
