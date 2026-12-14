"""Prepare SWE-bench Verified panels and score one generated patch per development issue."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlparse

import requests

RECIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RECIPE))
from fetch import SOURCES, directory  # noqa: E402
from panel import OUT, digest, lines, normalized, rank, read_lines  # noqa: E402
from swe_grading import (  # noqa: E402
    NATIVE_AFTER,
    NATIVE_BEFORE,
    WORKERS_ENV,
    add_grade_workers,
    grade_workers,
    preserve_grader,
)
from swe_verified_order import ordered_dataset  # noqa: E402

HARNESS_VERSION = "4.1.0"
# This generator used the same prompt, samples and seeds. Its extractor handled only Git-prefixed paths.
ORIGINAL_GENERATOR = "69799af2fd3826a9eaf2000bba644e383518f98e2976de3621a6f8dba8239871"
# BM25 generator and verbatim extractor before the OpenHands grading entry point was added.
VERBATIM_GENERATOR = "37ecb2f4087de5383396ae6a6c0ed6d34d399541533d65319db17174ad442871"
GRADING_RUN_ID = "paired-verbatim-v2"


def records(source, columns=None):
    import pyarrow.parquet as pq  # noqa: PLC0415

    for path in sorted((directory(source) / "data").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=columns):
            yield from batch.to_pylist()


def patch_key(patch):
    edits = [s for s in patch.splitlines() if s.startswith(("+", "-")) and not s.startswith(("+++", "---"))]
    return digest("\n".join(s.rstrip() for s in edits)) if edits else ""


def select():
    rl_ids, prompts, edits = set(), set(), set()
    for r in records("swe_rl", ["instance_id", "problem_statement", "patch"]):
        rl_ids.add(r["instance_id"])
        prompts.add(digest(normalized(r["problem_statement"])))
        edits.add(patch_key(r["patch"]))
    if not rl_ids or len(list((directory("swe_rl") / "data").glob("*.parquet"))) != len(SOURCES["swe_rl"]["files"]):
        raise ValueError("Fetch and verify all pinned SWE-smith training shards first.")
    pilot = {r["group"] for r in read_lines(OUT / "sft-provenance.jsonl") if r["stratum"] in {"swe_smith", "swe_gym"}}
    retrieved = {r["instance_id"]: r["base_commit"] for r in records("swe_retrieval", ["instance_id", "base_commit"])}
    candidates = list(records("swe_verified", ["instance_id", "repo", "problem_statement", "patch", "base_commit"]))
    groups = defaultdict(list)
    excluded = defaultdict(int)
    for r in sorted(candidates, key=lambda x: rank(x["instance_id"])):
        i, issue, patch = r["instance_id"], digest(normalized(r["problem_statement"])), patch_key(r["patch"])
        if i in rl_ids or issue in prompts or patch in edits or issue in pilot:
            excluded["training_or_duplicate"] += 1
            continue
        if retrieved.get(i) != r["base_commit"]:
            excluded["missing_matching_retrieval"] += 1
            continue
        if re.search(
            r"\b(CVE-\d+|vulnerabilit\w*|exploits?|credential theft|code injection|security bypass)\b",
            r["problem_statement"],
            re.I,
        ):
            excluded["outside_maintenance_scope"] += 1
            continue
        prompts.add(issue)
        edits.add(patch)
        groups[r["repo"]].append(
            {
                "id": i,
                "group": i,
                "repo": r["repo"],
                "base_commit": r["base_commit"],
                "official_split": "test",
                "issue_sha256": issue,
                "edit_sha256": patch,
                "revision": SOURCES["swe_verified"]["revision"],
            }
        )

    def sample(pools):
        # Interleave repositories in proportion to their remaining eligible issues.
        ranked = [
            (Fraction(2 * k + 1, 2 * len(rows)), rank(r["id"]), r)
            for rows in pools.values()
            for k, r in enumerate(rows)
        ]
        return [r for _, _, r in sorted(ranked)[:48]]

    blind = sample(groups)
    reserved = {r["group"] for r in blind}
    compare = sample({repo: [r for r in rows if r["group"] not in reserved] for repo, rows in groups.items()})
    if len(compare) != 48 or len(blind) != 48:
        raise ValueError("Insufficient distinct SWE-bench issues")
    return (
        compare,
        blind,
        {
            "verified_candidates": len(candidates),
            "rl_candidate_ids": len(rl_ids),
            "pilot_groups": len(pilot),
            "exclusions": dict(excluded),
        },
    )


def prepare():
    compare, blind, _ = select()
    return compare, blind


def prompt(row):
    # The upstream text also contains a formatting example. Only the retrieved pre-fix files go to the model.
    _, separator, suffix = row["text"].partition("\n</issue>\n<code>\n")
    code, end, _ = suffix.rpartition("\n</code>\n")
    if not separator or not end or not code.strip():
        raise ValueError(f"Missing retrieved repository context for {row['instance_id']}")
    return (
        f"Resolve this issue in {row['repo']} at {row['base_commit']}.\n\n{row['problem_statement']}\n\n"
        f"Retrieved repository files (line-numbered):\n{code}\n\n"
        "Return a single unified diff in a diff code block. Use paths relative to the repository root."
    )


def extract_patch(text):
    """Extract the model's unified diff verbatim, including relative or Git-prefixed headers."""
    blocks = re.findall(r"(?ms)^```[^`\n]*\n(.*?)^```[ \t]*\r?$", text)
    for candidate in [*blocks, text]:
        start = re.search(r"(?m)^(?:diff --git [^\n]+|--- [^\n]+\n\+\+\+ [^\n]+)", candidate)
        if start:
            patch = candidate[start.start() :]
            return patch if patch.endswith("\n") else patch + "\n"
    return ""


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False))
    temporary.replace(path)


def run(args):
    import docker  # noqa: PLC0415

    if version("swebench") != HARNESS_VERSION:
        raise ValueError(f"Use swebench=={HARNESS_VERSION}")
    if urlparse(args.base_url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("SWE evaluation expects a loopback model server")
    if not args.generate_only:
        docker.from_env().ping()
    rows, _ = prepare()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    opts = {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "max_tokens": 32768,
        "chat_template_kwargs": {"enable_thinking": True},
        "n": 1,
    }
    protocol = {
        "panel_sha256": digest(lines(rows)),
        "generation": opts,
        "model": args.model,
        "weights_sha256": os.environ["HALO_EVAL_CHECKPOINT_SHA256"],
        "base_url": args.base_url,
        "harness": HARNESS_VERSION,
        "retrieval": SOURCES["swe_retrieval"]["revision"],
        "runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    lock = output / "protocol.json"
    if lock.exists():
        original = json.loads(lock.read_text())
        if original.get("runner") in (ORIGINAL_GENERATOR, VERBATIM_GENERATOR, NATIVE_BEFORE, NATIVE_AFTER):
            protocol["runner"] = original["runner"]
        if original != protocol:
            raise ValueError("Existing SWE output uses a different protocol")
    else:
        write_json(lock, protocol)
    answers = output / "patches"
    answers.mkdir(exist_ok=True)
    selected = {r["id"]: r for r in rows}

    def generate(item):
        key = item["instance_id"]
        if digest(normalized(item["problem_statement"])) != selected[key]["issue_sha256"]:
            raise ValueError(f"Retrieval issue mismatch for {key}")
        seed = int(digest("42:" + key)[:8], 16)
        with requests.Session() as session:
            session.trust_env = False
            response = session.post(
                args.base_url.rstrip("/") + "/chat/completions",
                json={
                    **opts,
                    "model": args.model,
                    "messages": [{"role": "user", "content": prompt(item)}],
                    "seed": seed,
                },
                timeout=(15, 7200),
                allow_redirects=False,
            )
            response.raise_for_status()
            result = response.json()
        choice = result["choices"][0]
        raw = choice["message"].get("content") or ""
        write_json(
            answers / f"{key}.json",
            {
                "instance_id": key,
                "model_name_or_path": "gemma",
                "model_patch": extract_patch(raw),
                "final": raw,
                "seed": seed,
                "finish_reason": choice["finish_reason"],
                "usage": result.get("usage"),
            },
        )
        return key

    completed = set()
    for key in selected:
        path = answers / f"{key}.json"
        if path.exists():
            record = json.loads(path.read_text())
            if record["instance_id"] != key or not isinstance(record["model_patch"], str):
                raise ValueError(f"Invalid saved prediction for {key}")
            completed.add(key)

    def checkpoint():
        write_json(output / "generation-progress.json", {"total": len(selected), "completed_ids": sorted(completed)})
        print(f"SWE-bench generated {len(completed)}/{len(selected)}", flush=True)  # noqa: T201

    checkpoint()
    unseen = set(selected) - completed
    columns = ["instance_id", "repo", "base_commit", "problem_statement", "text"]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = set()
        for item in records("swe_retrieval", columns):
            key = item["instance_id"]
            if key not in unseen:
                continue
            unseen.remove(key)
            pending.add(pool.submit(generate, item))
            if len(pending) == args.workers:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                completed.update(future.result() for future in done)
                checkpoint()
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            completed.update(future.result() for future in done)
            checkpoint()
    if completed != set(selected):
        raise ValueError("Incomplete SWE-bench patch generation")
    if not args.generate_only:
        grade(output, rows)


def tested(path, key):
    if not path.is_file():
        return None
    try:
        report = json.loads(path.read_text())[key]
    except (KeyError, TypeError, ValueError):
        return None
    if not isinstance(report, dict) or report.get("patch_successfully_applied") is not True:
        return None
    statuses = report.get("tests_status")
    if not isinstance(statuses, dict) or not isinstance(report.get("resolved"), bool):
        return None
    for group in ("FAIL_TO_PASS", "PASS_TO_PASS"):
        results = statuses.get(group)
        if not isinstance(results, dict) or not all(isinstance(results.get(k), list) for k in ("success", "failure")):
            return None
    return report["resolved"]


def grade(output, rows):
    if version("swebench") != HARNESS_VERSION:
        raise ValueError(f"Use swebench=={HARNESS_VERSION}")
    protocol = json.loads((output / "protocol.json").read_text())
    grader = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if protocol["panel_sha256"] != digest(lines(rows)) or protocol["runner"] not in (
        ORIGINAL_GENERATOR,
        VERBATIM_GENERATOR,
        NATIVE_BEFORE,
        NATIVE_AFTER,
        grader,
    ):
        raise ValueError("Cannot grade patches produced by a different SWE protocol")
    selected = {r["id"] for r in rows}
    predictions = [json.loads((output / "patches" / f"{key}.json").read_text()) for key in sorted(selected)]
    if {entry["instance_id"] for entry in predictions} != selected:
        raise ValueError("Prediction IDs do not match the reserved panel")
    # Every checkpoint is graded from the exact model response, including older local generation artifacts.
    for entry in predictions:
        entry["model_patch"] = extract_patch(entry["final"])
    pred_file = output / "predictions.jsonl"
    prediction_bytes = lines(predictions).encode()
    identity = {
        "harness": HARNESS_VERSION,
        "run_id": GRADING_RUN_ID,
        "extractor": "verbatim-unified-v2",
        "generator_sha256": protocol["runner"],
        "grader_sha256": grader,
        "predictions_sha256": hashlib.sha256(prediction_bytes).hexdigest(),
    }
    manifest = output / "grading-protocol.json"
    if manifest.is_file():
        recorded = json.loads(manifest.read_bytes())
        preserve_grader(identity, recorded, "grader_sha256")
        if recorded != identity:
            raise ValueError("BM25 grading inputs changed. Choose a new output directory.")
    elif (output / "logs/run_evaluation").exists() or (output / "scores.json").exists():
        raise ValueError("Existing SWE-bench results lack a matching grading manifest")
    else:
        write_json(manifest, identity)
    pred_file.write_bytes(prediction_bytes)
    dataset = output / "grading-data.jsonl"
    dataset.write_text(lines(r for r in records("swe_verified") if r["instance_id"] in selected))
    grade_native(output, selected, pred_file, dataset, GRADING_RUN_ID)


def native_outcomes(report, logs):
    failures = set(report["empty_patch_ids"]) | {
        key for key in report["unresolved_ids"] if tested(logs / key / "report.json", key) is False
    }
    for key in report["error_ids"]:
        log = logs / key / "run_instance.log"
        if log.exists() and re.search(
            r"(?m)^\d{4}-[^\n]*? - INFO - >>>>> Patch Apply Failed:$", log.read_text(errors="replace")
        ):
            failures.add(key)
    resolved = {key for key in report["resolved_ids"] if tested(logs / key / "report.json", key) is True}
    return failures, resolved


def native_timeout(path):
    # SWE-bench 4.1.0 writes these exact final bytes when its outer /eval.sh deadline expires.
    marker = b"\n\nTimeout error: 1800 seconds exceeded."
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - len(marker)))
        return stream.read() == marker


def grade_native(output, selected, pred_file, dataset, run_id, *, verified_early_stop=False):
    workers = grade_workers()
    logs = output / "logs" / "run_evaluation" / run_id / "gemma"
    report_path = output / f"gemma.{run_id}.json"
    history = output / "grading-attempts.jsonl"
    attempts = [row for row in read_lines(history) if row["run_id"] == run_id] if history.exists() else []
    reporter = RECIPE / "swe_grading.py"

    def collect_report():
        # Use the upstream reporting function over the full panel after a subset execution.
        subprocess.run([sys.executable, str(reporter), str(pred_file), str(dataset), run_id], cwd=output, check=True)

    def invoke(keys, concurrency, phase):
        attempt = time.time_ns()
        archive = output / "incomplete-grading" / run_id / str(attempt)
        for key in keys:
            previous = logs / key
            if previous.exists() and tested(previous / "report.json", key) is None:
                # A previous patch-apply failure must never explain a fresh daemon error.
                archive.mkdir(parents=True, exist_ok=True)
                previous.rename(archive / key)
        with history.open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "started_unix_ns": attempt,
                        "run_id": run_id,
                        "phase": phase,
                        "instance_ids": sorted(keys),
                        "max_workers": concurrency,
                        "timeout_seconds": 1800,
                        "grader_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        "execution_settings_sha256": hashlib.sha256(reporter.read_bytes()).hexdigest(),
                    }
                )
                + "\n"
            )
        cli = [
            sys.executable,
            *(
                [str(Path(__file__).with_name("swe_verified_gate.py"))]
                if verified_early_stop
                else ["-m", "swebench.harness.run_evaluation"]
            ),
            "--dataset_name",
            str(dataset),
            "--predictions_path",
            str(pred_file),
            "--run_id",
            run_id,
            "--max_workers",
            str(concurrency),
            "--timeout",
            "1800",
        ]
        cwd = output
        if keys != selected or phase == "timeout_retry":
            # Upstream writes a subset-sized aggregate in its current directory. Keep that evidence
            # separately while sharing the official per-instance logs and cached test reports.
            cwd = archive / "native"
            cwd.mkdir(parents=True)
            (output / "logs").mkdir(exist_ok=True)
            (cwd / "logs").symlink_to((output / "logs").resolve(), target_is_directory=True)
            cli += ["--instance_ids", *sorted(keys)]
        subprocess.run(cli, cwd=cwd, check=True)
        if cwd != output:
            collect_report()

    def outcomes():
        report = json.loads(report_path.read_bytes())
        failures, resolved = native_outcomes(report, logs)
        if failures & resolved or (failures | resolved) - selected:
            raise ValueError("Native SWE-bench outcomes conflict with the requested panel")
        pending = selected - failures - resolved
        timeouts = {
            key for key in pending.intersection(report["error_ids"]) if native_timeout(logs / key / "test_output.txt")
        }
        return resolved, pending, timeouts

    # A prior subset can have completed its native test just before process interruption.
    if attempts:
        collect_report()
    resolved, pending, timeouts = outcomes() if report_path.is_file() else (set(), set(selected), set())
    last = {key: row for row in attempts for key in row["instance_ids"]}
    expanded = {key for key, row in last.items() if row["max_workers"] > 2}
    previous_low = {key for key, row in last.items() if row["phase"] == "timeout_retry"}
    ordinary = pending - previous_low - (timeouts & expanded)
    if ordinary:
        invoke(ordinary, workers, "initial")
        resolved, pending, timeouts = outcomes()
        expanded.difference_update(ordinary)
        if workers > 2:
            expanded.update(ordinary)
    # An interrupted low-worker attempt has no new native timeout marker and can resume.
    # A confirmed second timeout stays unresolved without repeatedly consuming more test runs.
    retry = (timeouts & expanded) | ((pending & previous_low) - timeouts)
    if retry:
        invoke(retry, min(2, len(retry)), "timeout_retry")
        resolved, pending, _ = outcomes()
    if pending:
        raise RuntimeError(
            f"Incomplete SWE-bench grading for {sorted(pending)}; inspect the native report and infrastructure logs."
        )
    scores = {i: int(i in resolved) for i in selected}
    write_json(
        output / "scores.json", {"scores": scores, "metrics": {"resolved_rate": sum(scores.values()) / len(scores)}}
    )


def grade_openhands(output, rows):
    """Grade the agent's final worktree diffs with the official SWE-bench harness."""
    output = Path(output).resolve(strict=True)
    if version("swebench") != HARNESS_VERSION:
        raise ValueError(f"Use swebench=={HARNESS_VERSION}")
    with (output / ".openhands-grade.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = json.loads((output / "protocol.json").read_text())
        patches = (output / "predictions.jsonl").read_bytes()
        predictions_hash = hashlib.sha256(patches).hexdigest()
        selected = {r["id"]: r for r in rows}
        expected_weights = os.environ.get("HALO_EVAL_CHECKPOINT_SHA256")
        if (
            len(rows) != 48
            or len(selected) != 48
            or protocol.get("method") != "openhands-50"
            or protocol.get("panel_sha256") != digest(lines(rows))
            or protocol.get("predictions_sha256") != predictions_hash
            or not re.fullmatch(r"[0-9a-f]{64}", protocol.get("weights_sha256", ""))
            or (expected_weights and protocol["weights_sha256"] != expected_weights)
        ):
            raise ValueError("OpenHands method, weights digest, completed predictions or 48-task panel mismatch")
        predictions = [json.loads(line) for line in patches.splitlines()]
        if (
            len(predictions) != len(selected)
            or {p["instance_id"] for p in predictions} != set(selected)
            or any(p["model_name_or_path"] != "gemma" or not isinstance(p["model_patch"], str) for p in predictions)
        ):
            raise ValueError("Expected one verbatim OpenHands diff for each development issue")

        import pyarrow.parquet as pq  # noqa: PLC0415

        # Reference tests are loaded after generation, in the same pinned dataset as the BM25 baseline.
        instances = []
        for filename, spec in SOURCES["swe_verified"]["files"].items():
            shard = directory("swe_verified") / filename
            with shard.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
                    raise ValueError(f"Official SWE-bench file digest mismatch: {filename}")
            instances.extend(pq.read_table(shard, filters=[("instance_id", "in", list(selected))]).to_pylist())
        if len(instances) != len(selected) or {r["instance_id"] for r in instances} != set(selected):
            raise ValueError("Incomplete official SWE-bench grading dataset")
        for item in instances:
            row = selected[item["instance_id"]]
            if row["base_commit"] != item["base_commit"] or row["revision"] != SOURCES["swe_verified"]["revision"]:
                raise ValueError(f"Official revision mismatch for {item['instance_id']}")
        dataset_bytes = lines(instances).encode()
        run_id = f"openhands-50-v1-{digest(protocol['weights_sha256'] + predictions_hash)[:16]}"
        identity = {
            "method": protocol["method"],
            "harness": HARNESS_VERSION,
            "run_id": run_id,
            "weights_sha256": protocol["weights_sha256"],
            "panel_sha256": protocol["panel_sha256"],
            "predictions_sha256": predictions_hash,
            "verified_revision": SOURCES["swe_verified"]["revision"],
            "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
            "grader_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        manifest = output / "grading-protocol.json"
        recorded = json.loads(manifest.read_bytes()) if manifest.is_file() else None
        use_gate = (
            "verified_early_stop" in recorded
            if recorded is not None
            else os.environ.get("HALO_SWE_VERIFIED_EARLY_STOP") == "1"
        )
        if use_gate:
            from swe_verified_gate import signature  # noqa: PLC0415 - native grader dependencies

            identity["verified_early_stop"] = {"version": 1, "source_sha256": signature()}
        if recorded is not None:
            preserve_grader(identity, recorded, "grader_sha256")
            if recorded != identity:
                raise ValueError(
                    "OpenHands grading inputs differ from the recorded run. Choose a new output directory."
                )
        elif any((output / name).exists() for name in ("logs/run_evaluation", "scores.json", f"gemma.{run_id}.json")):
            raise ValueError("Existing SWE-bench results lack an OpenHands grading manifest")
        else:
            write_json(manifest, identity)
        # The native process reads these exact snapshots even if an upstream producer replaces a file.
        pred_file, dataset = output / "grading-predictions.jsonl", output / "grading-data.jsonl"
        pred_file.write_bytes(patches)
        dataset.write_bytes(dataset_bytes)
        if use_gate:
            from swe_verified_gate import validate_saved  # noqa: PLC0415 - native grader dependencies

            validate_saved(output, run_id, instances, predictions)
        grade_native(output, set(selected), pred_file, ordered_dataset(dataset), run_id, verified_early_stop=use_gate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    grading = sub.add_parser("grade")
    add_grade_workers(grading)
    grading.add_argument("--output", required=True, type=Path)
    grading = sub.add_parser("grade-openhands")
    add_grade_workers(grading)
    grading.add_argument("--output", required=True, type=Path)
    agent = sub.add_parser("run")
    add_grade_workers(agent)
    agent.add_argument("--workers", type=int, default=2, choices=range(1, 33), help="concurrent local requests")
    agent.add_argument("--model", required=True)
    agent.add_argument("--base-url", required=True)
    agent.add_argument("--output", required=True, type=Path)
    agent.add_argument(
        "--generate-only", action="store_true", help="save patches for grading on a Docker-enabled host"
    )
    args = parser.parse_args()
    if args.action == "prepare":
        print(json.dumps(select()[2], indent=2))  # noqa: T201
    else:
        os.environ[WORKERS_ENV] = str(grade_workers(args.swe_grade_workers))
        args.output = args.output.resolve()
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ".swe.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.action == "grade":
                grade(args.output, prepare()[0])
            elif args.action == "grade-openhands":
                grade_openhands(args.output, prepare()[0])
            else:
                run(args)
