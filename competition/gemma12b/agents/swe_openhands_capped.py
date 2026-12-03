"""Replay the 11 SWE development issues that exhausted their original 50-turn allowance."""

import argparse
import fcntl
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import ContextVar
from importlib.metadata import version
from pathlib import Path

import swe_openhands_sdk as sdk
from swe import HARNESS_VERSION, OUT, digest, lines, write_json
from swe_openhands import AGENTS, DEVELOPMENT_PANEL, development_issues
from swe_workspace import docker_client, workspace

BASELINE = OUT / "runs/base-openhands50-extended.agents/swe"
BASELINE_PROTOCOL = "fb43be18730aba99c0a994cca60b2eeaed0d52e66236d33f9147935bf0701820"
MAX_ITERATIONS = 100
_SNAPSHOT = ContextVar("swe_turn_50_snapshot")
_ORIGINAL_ASTEP = sdk.TracedAgent.astep


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def cohort():
    """Use baseline SDK termination records for all 48 issues, independent of grading."""
    identity = BASELINE / "protocol.json"
    if file_hash(identity) != BASELINE_PROTOCOL:
        raise ValueError("The original 50-turn run identity changed.")
    original = read(identity)
    if (
        original["method"] != "openhands-50"
        or original["panel_sha256"] != DEVELOPMENT_PANEL
        or original["max_iterations"] != 50
        or file_hash(BASELINE / "predictions.jsonl") != original["predictions_sha256"]
    ):
        raise ValueError("Unexpected source run or unbound source predictions.")
    issues = development_issues()
    traces = BASELINE / "trajectories"
    if {f.parent.name for f in traces.glob("*/sdk-result.json")} != set(issues):
        raise ValueError("Source SDK results do not cover the 48 reserved issues.")
    selected = {}
    for key, row in sorted(issues.items()):
        result = read(traces / key / "sdk-result.json")
        if result["instance_id"] != key or result["status"] != "completed":
            raise ValueError(f"Unfinished or mismatched source trajectory: {key}")
        if result["stop_reason"] != "iteration_limit":
            continue
        seed = int(digest("42:" + key)[:8], 16)
        with (traces / key / "sdk-events.jsonl").open() as file:
            first = json.loads(file.readline())
        if (
            result["turns"] != 50
            or first["kind"] != "protocol"
            or first["instance"] != key
            or first["max_iterations"] != 50
            or first["seed"] != seed
        ):
            raise ValueError(f"Source turn/seed evidence does not match for {key}")
        selected[key] = row
    if len(selected) != 11:
        raise ValueError("The fixed baseline should contain exactly 11 iteration-limited issues.")
    return original, selected


def protocol(original, selected, model):
    weights = os.environ["HALO_EVAL_CHECKPOINT_SHA256"]
    sources = {name: file_hash(AGENTS / name) for name in (*original["implementations"], Path(__file__).name)}
    if (
        weights != original["weights_sha256"]
        or model != original["model"]
        or version("openhands-sdk") != original["sdk_version"]
        or original["harness"] != HARNESS_VERSION
        or any(
            sources[n] != original["implementations"][n]
            for n in ("swe_openhands.py", "swe_openhands_sdk.py", "serve.sh")
        )
    ):
        raise ValueError("The generation checkpoint, original policy, or runtime differs from the fixed source run.")
    ids = sorted(selected)
    return {
        **{
            k: original[k]
            for k in (
                "weights_sha256",
                "model",
                "sdk_version",
                "harness",
                "attempts_per_issue",
                "episode_timeout_seconds",
                "generation",
                "context_tokens",
                "seed_policy",
            )
        },
        "method": "openhands-100-capped",
        "mode": "fresh_replay_from_base_commit",
        "max_iterations": MAX_ITERATIONS,
        "snapshot_policy": "Export from the protected index before iteration 51, or use the final patch if finished by 50.",
        "instance_ids": ids,
        "panel_sha256": digest(lines(ids)),
        "parent_panel_sha256": DEVELOPMENT_PANEL,
        "baseline_protocol_sha256": BASELINE_PROTOCOL,
        "baseline_predictions_sha256": original["predictions_sha256"],
        "baseline_workspace_sha256": original["implementations"]["swe_workspace.py"],
        "implementations": sources,
    }


async def step_with_snapshot(agent, *args, **kwargs):
    if agent._turns == 50:
        _SNAPSHOT.get()()
    return await _ORIGINAL_ASTEP(agent, *args, **kwargs)


def new_prediction(row, client, model, base_url, patches, traces, snapshots):
    key = row["id"]
    seed = int(digest("42:" + key)[:8], 16)
    with workspace(row, client) as box:
        trace = traces / key
        trace.mkdir()

        def save_snapshot(patch, turns, capture):
            log_prefix = (trace / "sdk-events.jsonl").read_bytes()
            write_json(
                snapshots / f"{key}.json",
                {
                    "instance_id": key,
                    "model_name_or_path": "gemma",
                    "model_patch": patch,
                    "patch_sha256": digest(patch),
                    "after_iterations": turns,
                    "capture": capture,
                    "seed": seed,
                    "image_id": box.image_id,
                    "sdk_events_prefix_sha256": hashlib.sha256(log_prefix).hexdigest(),
                    "sdk_events_bytes": len(log_prefix),
                },
            )

        def capture():
            # A diagnostic export failure must not interrupt or alter the model's rollout.
            try:
                save_snapshot(box.patch(), 50, "before_iteration_51")
            except Exception as exc:
                write_json(trace / "snapshot-error.json", {"type": type(exc).__name__, "detail": str(exc)})

        token = _SNAPSHOT.set(capture)
        try:
            outcome = sdk.run_issue(row, box, base_url, model, seed, trace)
        finally:
            _SNAPSHOT.reset(token)
        if outcome["status"] != "completed":
            raise RuntimeError(f"Unscored infrastructure failure for {key}: {outcome['stop_reason']}")
        prediction = {
            **outcome,
            "instance_id": key,
            "model_name_or_path": "gemma",
            "model_patch": box.patch(),
            "seed": seed,
            "image_id": box.image_id,
            "changed_files": box.changed_files(),
        }
        write_json(patches / f"{key}.json", prediction)
        if outcome["turns"] <= 50:
            save_snapshot(prediction["model_patch"], outcome["turns"], "early_final")
    return prediction


def validate_prediction(key, prediction, trace):
    episode = read(trace / "sdk-result.json")
    with (trace / "sdk-events.jsonl").open() as file:
        first = json.loads(file.readline())
    if (
        episode["instance_id"] != key
        or episode["status"] != "completed"
        or any(prediction.get(k) != v for k, v in episode.items())
        or not 0 <= episode["turns"] <= MAX_ITERATIONS
        or (episode["stop_reason"] == "iteration_limit" and episode["turns"] != MAX_ITERATIONS)
        or first.get("kind") != "protocol"
        or first.get("instance") != key
        or first.get("max_iterations") != MAX_ITERATIONS
        or first.get("seed") != int(digest("42:" + key)[:8], 16)
        or prediction["seed"] != first["seed"]
        or not isinstance(prediction["model_patch"], str)
    ):
        raise ValueError(f"Prediction or 100-turn trajectory identity mismatch for {key}")


def snapshot_manifest(saved, directory):
    hashes = {}
    for key in sorted(saved):
        prediction = saved[key]
        path = directory / f"{key}.json"
        if not path.exists():
            continue
        snapshot = read(path)
        turns = prediction["turns"]
        if (
            snapshot["instance_id"] != key
            or snapshot["seed"] != prediction["seed"]
            or snapshot["image_id"] != prediction["image_id"]
            or snapshot["patch_sha256"] != digest(snapshot["model_patch"])
            or snapshot["after_iterations"] != min(50, turns)
            or snapshot["capture"] != ("early_final" if turns <= 50 else "before_iteration_51")
            or (turns <= 50 and snapshot["model_patch"] != prediction["model_patch"])
        ):
            raise ValueError(f"Snapshot disagrees with its independent final trajectory: {key}")
        hashes[key] = file_hash(path)
    return {"snapshots": hashes, "missing": sorted(saved.keys() - hashes.keys())}


def generate(args, selected, identity):
    out = args.output
    path = out / "protocol.json"
    if path.exists():
        prior = read(path)
        prior.pop("predictions_sha256", None)
        prior.pop("snapshots_50_sha256", None)
        if prior != identity:
            raise ValueError(f"Protocol changed in {out}.")
    else:
        if any((out / name).exists() for name in ("patches", "trajectories", "predictions.jsonl")):
            raise ValueError("Existing predictions have no protocol identity.")
        write_json(path, identity)
    patches, traces, snapshots = out / "patches", out / "trajectories", out / "snapshots-50"
    for directory in (patches, traces, snapshots):
        directory.mkdir(exist_ok=True)
    saved = {f.stem: read(f) for f in patches.glob("*.json")}
    if saved.keys() - selected.keys():
        raise ValueError("The output contains predictions outside the fixed 11-issue cohort.")
    for key, prediction in saved.items():
        validate_prediction(key, prediction, traces / key)
    errors = {
        k: "Previously started trajectory has no exported patch."
        for k in selected
        if k not in saved and (traces / k).exists()
    }
    pending = [row for k, row in selected.items() if k not in saved and k not in errors]

    def progress():
        write_json(
            out / "generation-progress.json",
            {"total": len(selected), "completed_ids": sorted(saved), "errors": errors},
        )

    progress()
    if pending:
        with docker_client() as client, ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = {
                pool.submit(new_prediction, row, client, args.model, args.base_url, patches, traces, snapshots): row[
                    "id"
                ]
                for row in pending
            }
            for job in as_completed(jobs):
                key = jobs[job]
                try:
                    result = job.result()
                    validate_prediction(key, result, traces / key)
                    saved[key] = result
                except Exception as exc:
                    errors[key] = f"{type(exc).__name__}: {exc}"
                progress()
    if errors or saved.keys() != selected.keys():
        raise RuntimeError(f"Incomplete 100-turn generation. See {out / 'generation-progress.json'}.")
    predictions = lines(
        {k: saved[key][k] for k in ("instance_id", "model_name_or_path", "model_patch")} for key in sorted(saved)
    )
    destination = out / "predictions.jsonl"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(predictions)
    temporary.replace(destination)
    manifest = out / "snapshots-50.json"
    write_json(manifest, snapshot_manifest(saved, snapshots))
    write_json(
        path, {**identity, "predictions_sha256": digest(predictions), "snapshots_50_sha256": file_hash(manifest)}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--workers", type=int, default=11, choices=range(1, 12))
    parser.add_argument(
        "--check", action="store_true", help="Validate provenance and list the cohort without starting a guest."
    )
    args = parser.parse_args()
    original, selected = cohort()
    identity = protocol(original, selected, args.model)
    if args.check:
        print(json.dumps(identity, indent=2))  # noqa: T201
        return
    args.output = args.output.resolve()
    if args.output == BASELINE.resolve() or BASELINE.resolve() in args.output.parents:
        raise ValueError("Choose a separate output directory for the 100-turn replay.")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".openhands.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # This dedicated CLI process hosts only 100-turn episodes. The historical
        # SDK module and its default entry point retain their original 50-turn hash.
        sdk.MAX_ITERATIONS = MAX_ITERATIONS
        sdk.TracedAgent.astep = step_with_snapshot
        generate(args, selected, identity)


if __name__ == "__main__":
    main()
