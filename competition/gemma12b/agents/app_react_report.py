"""Compare single-trial AppWorld ReAct and JSON-action results on the paired development tasks."""

import argparse
import hashlib
import json
from collections import Counter
from math import isclose, isfinite
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

BASELINE = (
    Path(__file__).resolve().parents[3]
    / "private_record/phase1/runs/base-5shot-b200-32k-confirmation-extended.agents/app"
)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, text):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        handle.write(text)
    Path(handle.name).replace(path)


def task_summary(task, react):
    trace = task["trace"]
    valid = errors = empty = truncated = 0
    for step in trace:
        empty += not step["answer"].strip()
        truncated += step["finish_reason"] == "length"
        observation = step["observation"]
        executed = step["executed"] if react else not observation.startswith("Action format error:")
        valid += executed
        errors += executed and observation.lstrip().startswith("Execution failed.")
    if react and (len(trace), valid, empty, truncated) != (
        task["steps"],
        task["executed_blocks"],
        task["empty_responses"],
        task["length_stops"],
    ):
        raise ValueError(f"Recorded ReAct counters differ from steps for {task['id']}")
    seconds = task["elapsed_seconds"] if react else None
    if seconds is not None and (not isfinite(seconds) or seconds < 0):
        raise ValueError(f"Invalid elapsed time for {task['id']}")
    return {
        "tgc": task["score"],
        "tests": task["num_tests"],
        "tests_passed": task["passed_tests"],
        "responses": len(trace),
        "empty_visible": empty,
        "length_stops": truncated,
        "executed_actions": valid,
        "responses_without_action": len(trace) - valid,
        "execution_errors": errors,
        "stop_reason": task["stop_reason"],
        "elapsed_seconds": seconds,
    }


def load(run, react):
    protocol = read(run / "protocol.json")
    grades = read(run / "scores.json")
    selected = set(protocol["ids"])
    scores = grades["scores"]
    if len(protocol["ids"]) != 48 or len(selected) != 48 or set(scores) != selected:
        raise ValueError(f"Expected exactly 48 distinct, fully graded tasks in {run}")
    if {p.stem for p in (run / "tasks").glob("*.json")} != selected:
        raise ValueError(f"Task files differ from the protocol in {run}")
    tasks = {}
    for key in sorted(selected):
        task = read(run / "tasks" / f"{key}.json")
        if (
            task["id"] != key
            or type(scores[key]) is not int
            or scores[key] not in (0, 1)
            or scores[key] != task["score"]
            or not 0 <= task["passed_tests"] <= task["num_tests"]
            or not task["num_tests"]
            or scores[key] != int(task["passed_tests"] == task["num_tests"])
        ):
            raise ValueError(f"Official score and test counts disagree for {key} in {run}")
        tasks[key] = task_summary(task, react)
    if not isclose(grades["metrics"]["tgc"], sum(scores.values()) / len(scores)):
        raise ValueError(f"Aggregate TGC differs from the official task scores in {run}")
    return protocol, tasks


def aggregate(tasks):
    rows = list(tasks.values())
    counts = {
        k: sum(r[k] for r in rows)
        for k in (
            "responses",
            "empty_visible",
            "length_stops",
            "executed_actions",
            "responses_without_action",
            "execution_errors",
            "tests",
            "tests_passed",
        )
    }
    elapsed = [r["elapsed_seconds"] for r in rows if r["elapsed_seconds"] is not None]
    return {
        "tasks": len(rows),
        "solved": sum(r["tgc"] for r in rows),
        "tgc": sum(r["tgc"] for r in rows) / len(rows),
        **counts,
        "median_responses": median(r["responses"] for r in rows),
        "stop_reasons": dict(sorted(Counter(r["stop_reason"] for r in rows).items())),
        "median_task_seconds": median(elapsed) if elapsed else None,
        "total_task_seconds": sum(elapsed) if elapsed else None,
    }


def make_report(run, baseline=BASELINE):
    if run.resolve() == baseline.resolve():
        raise ValueError("Choose a separate ReAct run directory")
    old_protocol, old = load(baseline, False)
    new_protocol, new = load(run, True)
    shared = (
        "appworld",
        "data_sha256",
        "context",
        "max_new_tokens",
        "temperature",
        "top_p",
        "top_k",
        "thinking",
        "seed",
        "split",
    )
    if old.keys() != new.keys() or any(old_protocol[k] != new_protocol[k] for k in shared):
        raise ValueError("The two runs differ in panel, simulator or sampling settings")
    if (
        old_protocol["max_turns"] != 100
        or new_protocol["max_turns"] != 50
        or new_protocol["method"] != "python-react-50"
        or new_protocol["attempts_per_task"] != 1
        or old_protocol["split"] != "compare"
    ):
        raise ValueError("Expected the 100-step JSON and 50-step ReAct protocols")
    if any(new[key]["tests"] != old[key]["tests"] for key in old):
        raise ValueError("Official test counts changed between paired tasks")
    for tasks, cap in ((old, 100), (new, 50)):
        if any(r["responses"] > cap for r in tasks.values()):
            raise ValueError("A task exceeds its recorded step limit")
    solved_old, solved_new = ({k for k, r in tasks.items() if r["tgc"]} for tasks in (old, new))
    timing_file = run / "timing.json"
    timing = read(timing_file) if timing_file.exists() else {}
    dev_seconds = timing.get("dev_elapsed_seconds")
    if dev_seconds is not None and (not isfinite(dev_seconds) or dev_seconds < 0):
        raise ValueError("Invalid development run duration")
    return {
        "react_dev_elapsed_seconds": dev_seconds,
        "baseline": aggregate(old),
        "react": aggregate(new),
        "gained": sorted(solved_new - solved_old),
        "lost": sorted(solved_old - solved_new),
        "retained": sorted(solved_new & solved_old),
        "neither": sorted(old.keys() - solved_new - solved_old),
        "provenance": {
            **{k: new_protocol[k] for k in shared},
            "baseline_checkpoint_sha256": old_protocol["checkpoint_sha256"],
            "react_checkpoint_sha256": new_protocol["checkpoint_sha256"],
            "same_checkpoint": old_protocol["checkpoint_sha256"] == new_protocol["checkpoint_sha256"],
            "baseline_protocol_sha256": digest(baseline / "protocol.json"),
            "react_protocol_sha256": digest(run / "protocol.json"),
            "baseline_scores_sha256": digest(baseline / "scores.json"),
            "react_scores_sha256": digest(run / "scores.json"),
        },
        "tasks": {k: {"baseline": old[k], "react": new[k]} for k in old},
    }


def markdown(report):
    base, react = report["baseline"], report["react"]
    rows = [
        "# AppWorld paired development results",
        "",
        f"ReAct passed **{react['solved']}/48 ({react['solved'] / 48:.2%})**. The JSON-action baseline passed "
        f"**{base['solved']}/48 ({base['solved'] / 48:.2%})**. Each task received one trajectory. TGC requires "
        "all official task tests to pass.",
        "",
        (
            "Both protocols used the same model weights. The prompt, action interface and maximum step count changed."
            if report["provenance"]["same_checkpoint"]
            else "The ReAct run used a different checkpoint. The paired difference combines changes to the model and the method."
        ),
        "",
        "| Paired outcome | Tasks | Task IDs |",
        "| --- | ---: | --- |",
    ]
    for key, label in (
        ("gained", "Passed only ReAct"),
        ("lost", "Passed only the baseline"),
        ("retained", "Passed both"),
    ):
        rows.append(f"| {label} | {len(report[key])} | {', '.join(f'`{k}`' for k in report[key]) or 'None'} |")
    rows.extend(
        [
            "",
            f"Both protocols failed {len(report['neither'])} tasks.",
            "",
            "| Measure | JSON actions | ReAct Python |",
            "| --- | ---: | ---: |",
        ]
    )
    for key, label in (
        ("responses", "Model responses"),
        ("median_responses", "Median responses per task"),
        ("empty_visible", "Empty visible responses"),
        ("length_stops", "Output length stops"),
        ("executed_actions", "Actions sent to the simulator"),
        ("responses_without_action", "Responses without an executable action"),
        ("execution_errors", "Simulator execution errors"),
        ("tests_passed", "Individual tests passed"),
        ("tests", "Individual tests"),
        ("median_task_seconds", "Median elapsed seconds per task"),
        ("total_task_seconds", "Sum of elapsed task seconds"),
    ):
        values = [
            "Unrecorded"
            if val[key] is None
            else f"{val[key]:,.1f}"
            if isinstance(val[key], float)
            else f"{val[key]:,}"
            for val in (base, react)
        ]
        rows.append(f"| {label} | {' | '.join(values)} |")
    if report["react_dev_elapsed_seconds"] is not None:
        rows.extend(
            [
                "",
                f"The complete ReAct development panel took {report['react_dev_elapsed_seconds'] / 60:,.1f} "
                "minutes of wall time, including worker startup and any gaps after interruption.",
            ]
        )
    rows.extend(
        [
            "",
            "Actions count when the baseline submits a valid JSON API action or ReAct supplies nonempty Python code. "
            "The simulator can reject the action during execution. One Python step "
            "can call several APIs. Elapsed time is measured per task, and concurrent tasks can overlap.",
            "",
            "| Termination | JSON actions | ReAct Python |",
            "| --- | ---: | ---: |",
        ]
    )
    for stop in sorted(base["stop_reasons"].keys() | react["stop_reasons"].keys()):
        rows.append(f"| `{stop}` | {base['stop_reasons'].get(stop, 0)} | {react['stop_reasons'].get(stop, 0)} |")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed ReAct app directory")
    parser.add_argument("--baseline", type=Path, default=BASELINE, help="Completed JSON-action app directory")
    args = parser.parse_args()
    report = make_report(args.run, args.baseline)
    write(args.run / "comparison.json", json.dumps(report, indent=2) + "\n")
    write(args.run / "comparison.md", markdown(report))
