"""Schedule long Verified grading jobs early using previously measured test-script times."""

import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

BASELINE_LOGS = (
    Path(__file__).resolve().parents[2]
    / "private_record/phase1/runs/base-openhands50-extended.agents/swe/logs/run_evaluation"
    / "openhands-50-v1-e41bc7f93070cffe/gemma"
)


def ordered_dataset(dataset, timing_logs=BASELINE_LOGS):
    """Return the same JSONL records in dispatch order. The original remains the grading identity."""
    rows = dataset.read_bytes().splitlines(keepends=True)
    headers = [json.loads(row) for row in rows]
    measured = {}
    per_repo = defaultdict(list)
    for item in headers:
        issue = item["instance_id"]
        log = timing_logs / issue / "run_instance.log"
        if not log.is_file():
            continue
        timings = re.findall(
            rb"(?m)^\d{4}-[^\n]+ - INFO - Test runtime: ([\d_]+\.\d+) seconds\s*$",
            log.read_bytes(),
        )
        if timings:
            measured[issue] = float(timings[-1])
            per_repo[item["repo"]].append(measured[issue])
    if not measured:
        return dataset
    typical = median(measured.values())
    estimates = {repo: median(values) for repo, values in per_repo.items()}
    order = sorted(
        range(len(rows)),
        key=lambda i: -measured.get(headers[i]["instance_id"], estimates.get(headers[i]["repo"], typical)),
    )
    queued = dataset.with_name(dataset.stem + "-scheduled.jsonl")
    # The grader holds the run lock. A JSONL input may omit its final newline.
    queued.write_bytes(b"".join(rows[i].rstrip(b"\r\n") + b"\n" for i in order))
    return queued
