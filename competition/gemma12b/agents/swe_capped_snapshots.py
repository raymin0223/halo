"""Grade earlier worktrees from the same SWE trajectories without making another model request."""

import hashlib
from pathlib import Path

from swe import digest, lines, read_lines, write_json
from swe_openhands_report import read, sha, write


def snapshot_records(output, protocol, episodes):
    manifest = output / "snapshots-50.json"
    if sha(manifest) != protocol["snapshots_50_sha256"]:
        raise ValueError("The snapshot manifest differs from the sealed generation record")
    index = read(manifest)
    hashes, missing = index["snapshots"], set(index["missing"])
    if (
        set(hashes) | missing != set(episodes)
        or set(hashes) & missing
        or len(missing) != len(index["missing"])
        or {p.stem for p in (output / "snapshots-50").glob("*.json")} != set(hashes)
    ):
        raise ValueError("Saved and missing snapshots do not partition the original 11 tasks")
    new = read(output / "scores.json")["scores"]
    final = {p["instance_id"]: p["model_patch"] for p in read_lines(output / "grading-predictions.jsonl")}
    records = {}
    changed = []
    for key in sorted(hashes):
        file = output / "snapshots-50" / f"{key}.json"
        row = read(file)
        events = output / "trajectories" / key / "sdk-events.jsonl"
        size = row["sdk_events_bytes"]
        if type(size) is not int or not 0 < size <= events.stat().st_size:
            raise ValueError(f"Invalid SDK prefix length for {key}")
        with events.open("rb") as stream:
            prefix = stream.read(size)
        turns = episodes[key]["turns"]
        patch = row["model_patch"]
        if (
            sha(file) != hashes[key]
            or not isinstance(patch, str)
            or digest(patch) != row["patch_sha256"]
            or row["instance_id"] != key
            or row["model_name_or_path"] != "gemma"
            or row["seed"] != int(digest("42:" + key)[:8], 16)
            or row["image_id"] != episodes[key]["image_id"]
            or row["after_iterations"] != min(50, turns)
            or row["capture"] != ("early_final" if turns <= 50 else "before_iteration_51")
            or row["sdk_events_prefix_sha256"] != hashlib.sha256(prefix).hexdigest()
            or (turns <= 50 and (patch != final[key] or size != events.stat().st_size))
        ):
            raise ValueError(f"Turn-50 worktree, SDK evidence or final prediction differs for {key}")
        if patch == final[key]:
            reason, score = "identical_to_own_final", new[key]
        elif not patch:
            reason, score = "empty_patch", 0
        else:
            reason, score = "native_regrade", None
            changed.append({k: row[k] for k in ("instance_id", "model_name_or_path", "model_patch")})
        records[key] = {
            "snapshot_sha256": hashes[key],
            "patch_sha256": row["patch_sha256"],
            "capture": row["capture"],
            "iterations": row["after_iterations"],
            "score_source": reason,
            "turn_50": score,
            "final": new[key],
        }
    return records, changed, sorted(missing)


def grade_snapshots(output, protocol, rows, episodes, parent, run_native):
    dest = output / "turn50-grade"
    dest.mkdir(exist_ok=True)
    records, changed, missing = snapshot_records(output, protocol, episodes)
    new = read(output / "scores.json")["scores"]
    if changed:
        ids = {p["instance_id"] for p in changed}
        data = lines(r for r in read_lines(output / "grading-data.jsonl") if r["instance_id"] in ids)
        preds = lines(changed)
        run_id = "openhands-100-at-50-v1-" + digest(preds)[:16]
        grading = {
            **parent,
            "run_id": run_id,
            "method": "openhands-100-turn50-worktrees",
            "snapshot_manifest_sha256": protocol["snapshots_50_sha256"],
            "parent_grading_protocol_sha256": sha(output / "grading-protocol.json"),
            "snapshot_grader_sha256": sha(Path(__file__)),
            "predictions_sha256": digest(preds),
            "dataset_sha256": digest(data),
            "panel_sha256": digest(lines(sorted(ids))),
        }
        run_native(dest, {i: rows[i] for i in ids}, episodes, grading, preds, data)
        native = read(dest / f"gemma.{run_id}.json")
        scored = read(dest / "scores.json")["scores"]
        if (
            set(scored) != ids
            or set(native["submitted_ids"]) != ids
            or {k for k, v in scored.items() if v} != set(native["resolved_ids"])
        ):
            raise ValueError("Native outcomes differ from changed nonempty snapshot IDs")
        for key, val in scored.items():
            records[key]["turn_50"] = val
    early = {k for k, v in records.items() if v["turn_50"]}
    final = {k for k in records if new[k]}
    result = {
        "paired_tasks": len(records),
        "missing": missing,
        "turn_50_solved": len(early),
        "final_solved": len(final),
        "gained": sorted(final - early),
        "lost": sorted(early - final),
        "retained": sorted(early & final),
        "snapshot_manifest_sha256": protocol["snapshots_50_sha256"],
        "final_scores_sha256": sha(output / "scores.json"),
        "changed_nonempty_native_report_sha256": sha(dest / f"gemma.{run_id}.json") if changed else None,
        "tasks": records,
    }
    write_json(dest / "paired-scores.json", result)
    text = [
        "# SWE-bench scores at 50 iterations and at the end of the same trajectory",
        "",
        f"The saved 50-iteration worktrees resolved **{len(early)}/{len(records)}** graded tasks. At the end "
        f"of the same trials the agent resolved **{len(final)}/{len(records)}**. "
        f"{len(final - early)} became resolved and {len(early - final)} lost resolution. "
        f"Separate native tests ran on {len(changed)} changed nonempty snapshots. "
        "Identical patches reuse the same issue's final result. Empty patches count as unresolved.",
        "",
        "| Issue | Capture iteration | At capture | At end | Source of capture score |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    text.extend(
        f"| `{k}` | {r['iterations']} | {r['turn_50']} | {r['final']} | `{r['score_source']}` |"
        for k, r in records.items()
    )
    if missing:
        text.extend(["", "Missing captures excluded from both columns: " + ", ".join(f"`{k}`" for k in missing) + "."])
    write(dest / "comparison.md", "\n".join(text) + "\n")
