"""Run a single OpenHands trajectory on each issue in the frozen SWE development panel."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path
from statistics import median

from swe import HARNESS_VERSION, OUT, digest, lines, normalized, records, write_json
from swe_openhands_sdk import CONTEXT, run_issue
from swe_workspace import docker_client, workspace

DEVELOPMENT_PANEL = "1e118e168ca4afb1a701541e46480a35590c074d9ba56a48bde686b0a277d410"
AGENTS = Path(__file__).resolve().parent


def development_issues():
    panel = json.loads((OUT / "agent-panels/compare.json").read_text())["swe"]
    if digest(lines(panel)) != DEVELOPMENT_PANEL:
        raise ValueError("The SWE development panel differs from the 48 reserved baseline issues")
    selected = {r["id"]: r for r in panel}
    issues = {}
    columns = ["instance_id", "repo", "base_commit", "problem_statement"]
    for item in records("swe_verified", columns):
        key = item["instance_id"]
        if key not in selected:
            continue
        expected = selected[key]
        if (
            key in issues
            or item["repo"] != expected["repo"]
            or item["base_commit"] != expected["base_commit"]
            or digest(normalized(item["problem_statement"])) != expected["issue_sha256"]
        ):
            raise ValueError(f"Unexpected SWE input for {key}")
        issues[key] = {**item, "id": key}
    if issues.keys() != selected.keys():
        raise ValueError("Missing development issue text")
    return issues


def generate(args):
    output = args.output
    weights = os.environ["HALO_EVAL_CHECKPOINT_SHA256"]
    issues = development_issues()
    protocol = {
        "method": "openhands-50",
        "weights_sha256": weights,
        "model": args.model,
        "panel_sha256": DEVELOPMENT_PANEL,
        "sdk_version": version("openhands-sdk"),
        "harness": HARNESS_VERSION,
        "max_iterations": 50,
        "attempts_per_issue": 1,
        "episode_timeout_seconds": 14400,
        "generation": {"thinking": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64, "max_tokens": 32768},
        "context_tokens": args.context_tokens,
        "seed_policy": "First eight hex digits of SHA-256 over 42:<instance_id>",
        "implementations": {
            name: hashlib.sha256((AGENTS / name).read_bytes()).hexdigest()
            for name in ("swe_openhands.py", "swe_openhands_sdk.py", "swe_workspace.py", "serve.sh")
        },
    }
    identity = output / "protocol.json"
    if identity.exists():
        prior = json.loads(identity.read_text())
        prior.pop("predictions_sha256", None)
        if prior != protocol:
            raise ValueError(f"Different checkpoint or protocol already recorded in {output}")
    else:
        write_json(identity, protocol)
    patches = output / "patches"
    patches.mkdir(exist_ok=True)
    traces = output / "trajectories"
    traces.mkdir(exist_ok=True)
    completed = {}
    for key in issues:
        saved = patches / f"{key}.json"
        if saved.exists():
            entry = json.loads(saved.read_text())
            if entry["instance_id"] != key or not isinstance(entry["model_patch"], str):
                raise ValueError(f"Invalid stored prediction for {key}")
            completed[key] = entry

    def progress():
        write_json(output / "generation-progress.json", {"total": len(issues), "completed_ids": sorted(completed)})

    def run(row, client):
        key = row["id"]
        trace = traces / key
        seed = int(digest("42:" + key)[:8], 16)
        with workspace(row, client) as box:
            # Atomically claim the only model trajectory after the fixture is ready.
            trace.mkdir()
            outcome = run_issue(row, box, args.base_url, args.model, seed, trace, context_tokens=args.context_tokens)
            if outcome["status"] != "completed":
                raise RuntimeError(f"{key}: {outcome['stop_reason']}; inspect {trace}")
            patch = box.patch()
            entry = {
                **outcome,
                "instance_id": key,
                "model_name_or_path": "gemma",
                "model_patch": patch,
                "seed": seed,
                "image_id": box.image_id,
                "changed_files": box.changed_files(),
            }
            write_json(patches / f"{key}.json", entry)
        return entry

    progress()
    pending = [row for key, row in issues.items() if key not in completed]
    interrupted = [r["id"] for r in pending if (traces / r["id"]).exists()]
    pending = [r for r in pending if r["id"] not in interrupted]
    if pending:
        with docker_client() as client, ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(run, row, client) for row in pending]
            try:
                for future in as_completed(jobs):
                    entry = future.result()
                    completed[entry["instance_id"]] = entry
                    progress()
            finally:
                for job in jobs:
                    job.cancel()
    if interrupted:
        raise RuntimeError(f"Unfinished started trajectories require recovery before grading: {interrupted}")
    predictions = lines(
        {field: completed[key][field] for field in ("instance_id", "model_name_or_path", "model_patch")}
        for key in sorted(issues)
    )
    pred_file = output / "predictions.jsonl"
    temporary = pred_file.with_suffix(".tmp")
    temporary.write_text(predictions)
    temporary.replace(pred_file)
    write_json(identity, {**protocol, "predictions_sha256": digest(predictions)})
    write_json(
        output / "trajectory-summary.json",
        {
            "issues": len(completed),
            "median_turns": median(r["turns"] for r in completed.values()),
            "stop_reasons": dict(Counter(r["stop_reason"] for r in completed.values())),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("--model", required=True)
    run.add_argument("--base-url", required=True)
    run.add_argument("--workers", type=int, default=2, choices=range(1, 17))
    run.add_argument("--context-tokens", type=int, choices=(131072, CONTEXT), default=CONTEXT)
    for cmd in (run, sub.add_parser("grade")):
        cmd.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".openhands.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "run":
            generate(args)
        else:
            py = OUT.parent / ".venv-swe/bin/python"
            with docker_client():
                subprocess.run([py, AGENTS / "swe.py", "grade-openhands", "--output", args.output], check=True)


if __name__ == "__main__":
    main()
