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

import pyarrow.parquet as pq
import requests

RECIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RECIPE))
from fetch import SOURCES, directory  # noqa: E402
from panel import OUT, digest, lines, normalized, rank, read_lines  # noqa: E402

HARNESS_VERSION = "4.1.0"
# This generator used the same prompt, samples and seeds. Its extractor handled only Git-prefixed paths.
ORIGINAL_GENERATOR = "69799af2fd3826a9eaf2000bba644e383518f98e2976de3621a6f8dba8239871"
GRADING_RUN_ID = "paired-verbatim-v2"


def records(source, columns=None):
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
        if original.get("runner") == ORIGINAL_GENERATOR:
            protocol["runner"] = ORIGINAL_GENERATOR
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
    except (KeyError, ValueError):
        return None
    if report.get("patch_successfully_applied") and report.get("tests_status"):
        return report["resolved"]
    return None


def grade(output, rows):
    if version("swebench") != HARNESS_VERSION:
        raise ValueError(f"Use swebench=={HARNESS_VERSION}")
    protocol = json.loads((output / "protocol.json").read_text())
    grader = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if protocol["panel_sha256"] != digest(lines(rows)) or protocol["runner"] not in (ORIGINAL_GENERATOR, grader):
        raise ValueError("Cannot grade patches produced by a different SWE protocol")
    selected = {r["id"] for r in rows}
    predictions = [json.loads((output / "patches" / f"{key}.json").read_text()) for key in sorted(selected)]
    if {entry["instance_id"] for entry in predictions} != selected:
        raise ValueError("Prediction IDs do not match the reserved panel")
    # Every checkpoint is graded from the exact model response, including older local generation artifacts.
    for entry in predictions:
        entry["model_patch"] = extract_patch(entry["final"])
    pred_file, dataset = output / "predictions.jsonl", output / "grading-data.jsonl"
    pred_file.write_text(lines(predictions))
    write_json(
        output / "grading-protocol.json",
        {
            "harness": HARNESS_VERSION,
            "run_id": GRADING_RUN_ID,
            "extractor": "verbatim-unified-v2",
            "generator_sha256": protocol["runner"],
            "grader_sha256": grader,
            "predictions_sha256": hashlib.sha256(pred_file.read_bytes()).hexdigest(),
        },
    )
    # Official tests and references are loaded only by the grader.
    dataset.write_text(lines(r for r in records("swe_verified") if r["instance_id"] in selected))
    logs = output / "logs" / "run_evaluation" / GRADING_RUN_ID / "gemma"
    for key in selected:
        old = logs / key / "report.json"
        if old.exists() and tested(old, key) is None:
            # The official runner skips any existing report, even an interrupted test environment.
            old.rename(old.with_name(f"report.incomplete-{time.time_ns()}.json"))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "swebench.harness.run_evaluation",
            "--dataset_name",
            str(dataset),
            "--predictions_path",
            str(pred_file),
            "--run_id",
            GRADING_RUN_ID,
            "--max_workers",
            "2",
            "--timeout",
            "1800",
        ],
        cwd=output,
        check=True,
    )
    report = json.loads((output / f"gemma.{GRADING_RUN_ID}.json").read_text())
    failures = set(report["empty_patch_ids"]) | {
        key for key in report["unresolved_ids"] if tested(logs / key / "report.json", key) is False
    }
    for key in report["error_ids"]:
        log = logs / key / "run_instance.log"
        if log.exists() and ">>>>> Patch Apply Failed:" in log.read_text(errors="replace"):
            failures.add(key)
    resolved = {key for key in report["resolved_ids"] if tested(logs / key / "report.json", key) is True}
    if set(selected) != failures | resolved or failures & resolved:
        raise RuntimeError(
            "Incomplete SWE-bench grading; inspect the native report and retry infrastructure failures."
        )
    scores = {i: int(i in resolved) for i in selected}
    write_json(
        output / "scores.json", {"scores": scores, "metrics": {"resolved_rate": sum(scores.values()) / len(scores)}}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    grading = sub.add_parser("grade")
    grading.add_argument("--output", required=True, type=Path)
    agent = sub.add_parser("run")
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
        args.output = args.output.resolve()
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ".swe.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.action == "grade":
                grade(args.output, prepare()[0])
            else:
                run(args)
