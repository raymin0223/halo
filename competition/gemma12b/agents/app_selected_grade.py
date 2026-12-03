"""Verify the 48 selected AppWorld scores against the saved final databases with the native evaluator."""

import argparse
import json
from pathlib import Path

from app import save, world_runtime


def verify(run, output):
    scores = json.loads((run / "scores.json").read_bytes())["scores"]
    protocol = json.loads((run / "protocol.json").read_bytes())
    if len(scores) != 48 or set(scores) != set(protocol["ids"]) or protocol["method"] != "python-react-50":
        raise ValueError("Expected the complete 48-episode Python ReAct development run.")
    outcomes = {}
    for key, score in scores.items():
        record = json.loads((run / "tasks" / f"{key}.json").read_bytes())
        # A resumed episode replays durable responses into a fresh attempt. Only finalized worlds can be graded.
        roots = sorted((run / "worlds" / key).glob("attempt-*"), key=lambda p: p.stat().st_ctime_ns, reverse=True)
        if not roots:
            raise ValueError(f"No persisted AppWorld environment for {key}")
        root = roots[0]
        world_runtime(root)
        from appworld.evaluator import evaluate_task  # noqa: PLC0415 - load after configuring the pinned data root

        t = evaluate_task(task_id=key, experiment_name="halo", suppress_errors=True, save_report=False)
        checks = {"passed": [r["requirement"] for r in t.passes], "failed": [r["requirement"] for r in t.failures]}
        if (int(t.success), t.pass_count, t.total_count, checks) != (
            score,
            record["passed_tests"],
            record["num_tests"],
            record["official_requirements"],
        ):
            raise ValueError(f"Persisted world does not reproduce the native checks for {key}")
        outcomes[key] = {
            "score": score,
            "passed_checks": t.pass_count,
            "total_checks": t.total_count,
            "world": root.name,
        }
    save(output, outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    verify(args.run.resolve(), args.output or args.run / "full-independent-grades.json")
