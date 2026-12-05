"""Prepare replayable research fixtures and measure stock policy rewards."""

# ruff: noqa: T201

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from competition.gemma12b.mixed_rl.pool import atomic, canonical, lines
from competition.gemma12b.mixed_rl.research import CITATION_MODE, CitationSearch, answer_key, score
from competition.gemma12b.mixed_rl.tool_rollout import run_tool_domain

E4B = "google/gemma-4-E4B-it"
GEMMA12B = "google/gemma-4-12B-it"
NUMBER_WORDS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
)
NUMERAL = {word: number for number, word in enumerate(NUMBER_WORDS)}
UNIT_ALIASES = {
    "s": ("second", "seconds", "sec"),
    "ms": ("millisecond", "milliseconds"),
    "percent": ("%",),
    "%": ("percent",),
}


def aliases(row):
    value = row["gold_answer"]
    given = set(row.get("answer_aliases", []))
    if isinstance(value, str):
        key = value.strip().casefold().removesuffix(".")
        if key in NUMERAL:
            given.add(str(NUMERAL[key]))
        if re.fullmatch(r"\d+", key):
            given.update(word for word, num in NUMERAL.items() if num == int(key))
        match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([a-z]+|%)", key)
        if match:
            number, unit = match.groups()
            given.update(f"{number} {alias}" for alias in UNIT_ALIASES.get(unit, ()))
            if unit in {"percent", "%"}:
                given.add(f"{number}%")
            if unit in {"s", "seconds"} and re.search(r"\bhow many seconds\b", row["query"], re.IGNORECASE):
                given.add(number)
    return sorted(given - {value})


def prepare_candidate(row):
    question = row["query"].strip()
    start = row.get("start_paper_id")
    papers = row["papers"]
    evidence = row["evidence_sections"]
    if not question or not evidence or answer_key(row["gold_answer"]) is None:
        raise ValueError(f"Missing question, evidence or answer: {row['id']}")
    if set(evidence) != set(row["gold_paper_ids"]):
        raise ValueError(f"Gold papers and evidence disagree: {row['id']}")
    for paper_id, sections in evidence.items():
        if not sections or not set(sections) <= set(papers[paper_id]["sections"]):
            raise ValueError(f"Unavailable evidence: {row['id']} paper {paper_id}")
    if start and (start not in papers or not set(evidence) <= set(papers[start]["references"])):
        raise ValueError(f"Unavailable citation path: {row['id']}")
    prompt = question
    if start:
        prompt += f"\nStarting paper ID: {start}."
    fixture = {key: row[key] for key in ("papers", "evidence_sections")}
    source = "simscholar_citations" if start else "simscholar_search"
    metadata = {"reward_mode": CITATION_MODE, "hop_count": 2 if start else 1, "source_record": row["source"]}
    for key in ("source_topic", "source_revision", "source_task_id", "vetted_scoped_global_bm25_rank", "audit"):
        if key in row:
            metadata[key] = row[key]
    task = {
        "id": f"{source}:{row['id']}",
        "domain": "research",
        "source": source,
        "prompt": prompt,
        "overlap_text": question,
        "metadata": metadata,
        "private": {"gold_answer": row["gold_answer"], "answer_aliases": aliases(row), "citation_fixture": fixture},
    }
    gold = row["gold_answer"]
    reads = [(paper, sections[0]) for paper, sections in evidence.items()]
    if (score(task, gold, reads), score(task, gold), score(task, "", reads)) != (1.0, 0.0, 0.0):
        raise ValueError(f"Reward controls rejected {row['id']}")
    return task


def measure(task, student, model, seed, directory):
    evidence = run_tool_domain(task, student, seed, directory)
    answer = evidence["final_answer"]
    reads = evidence["section_reads"]
    required = task["private"]["citation_fixture"]["evidence_sections"]
    truth_reads = [(paper, sections[0]) for paper, sections in required.items()]
    return {
        "id": task["id"],
        "model": model,
        "seed": seed,
        "reward": score(task, answer, reads),
        "answer_correct": bool(score(task, answer, truth_reads)),
        "answer": answer,
        "section_reads": reads,
        "output_tokens": sum(evidence["assistant_output_tokens"]),
        "turns": len(evidence["student_turns"]),
        "stop_reason": evidence["stop_reason"],
    }


def profile(args):
    tasks = list(lines(args.tasks))
    if len(set(args.seeds)) != len(args.seeds) or len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("Profile inputs require distinct task IDs and seeds")
    if any(not re.fullmatch(r"[A-Za-z0-9_.:-]+", task["id"]) for task in tasks):
        raise ValueError("Unexpected characters in research task ID")
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {}
        for task in tasks:
            for seed in args.seeds:
                path = args.output / f"{task['id']}.{seed}.json"
                if path.is_file():
                    existing = json.loads(path.read_bytes())
                    if (existing["id"], existing["model"], existing["seed"]) != (task["id"], args.model, seed):
                        raise ValueError(f"Calibration resume identity mismatch: {path}")
                    continue
                job = pool.submit(measure, task, (args.alias, args.url), args.model, seed, args.output)
                jobs[job] = (task["id"], seed, path)
        errors = []
        for job in as_completed(jobs):
            uid, seed, path = jobs[job]
            try:
                row = job.result()
            except Exception as exc:
                errors.append((uid, seed, repr(exc)))
                print(f"{uid} {seed} ERROR {exc!r}", flush=True)
                continue
            atomic(path, canonical(row))
            print(f"{uid} {seed} {row['reward']:.0f} {row['stop_reason']} {row['output_tokens']}", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} calibration rollouts failed")


def measurements(directories, model):
    results = {}
    for directory in directories:
        for path in sorted(directory.glob("*.json")):
            row = json.loads(path.read_bytes())
            key = row["id"], row["seed"]
            if row["model"] != model or key in results or row["reward"] not in (0, 1):
                raise ValueError(f"Invalid, duplicate, or mismatched calibration row: {path}")
            results[key] = row
    return results


def select(args):
    e4b = measurements(args.e4b, E4B)
    gemma12b = measurements(args.gemma12b, GEMMA12B)
    selected, decisions = [], {}
    for task in lines(args.tasks):
        uid = task["id"]
        trials = [e4b.get((uid, seed)) for seed in (42, 43, 44, 45, 142, 143, 144, 145)]
        comparison = [gemma12b.get((uid, seed)) for seed in (42, 43, 44, 45)]
        if any(row is None for row in trials + comparison):
            decisions[uid] = {"decision": "missing_trials"}
            continue
        rewards = [score(task, row["answer"], row["section_reads"]) for row in trials]
        wins = int(sum(rewards))
        wins12 = int(sum(score(task, row["answer"], row["section_reads"]) for row in comparison))
        audit = decisions[uid] = {"e4b_correct": wins, "12b_correct": wins12}
        if uid in args.reject:
            audit["decision"] = "manual_exclusion"
        elif not 2 <= wins <= 6 or wins12 == 0:
            audit["decision"] = "outside_difficulty_band"
        elif not any(
            row["stop_reason"] == "submitted" and not reward for row, reward in zip(trials, rewards, strict=True)
        ):
            audit["decision"] = "only_budget_failures"
        else:
            fixture = task["private"]["citation_fixture"]
            hits = CitationSearch(fixture).search(task["overlap_text"])
            audit["direct_search_first_hit_is_gold"] = bool(
                hits and hits[0]["paper_id"] in fixture["evidence_sections"]
            )
            task["metadata"]["difficulty_measurement"] = {"successes": wins, "attempts": 8, "model": E4B}
            task["metadata"]["reference_measurement"] = {"successes": wins12, "attempts": 4, "model": GEMMA12B}
            selected.append(task)
            audit["decision"] = "eligible"
    selected.sort(
        key=lambda row: (
            row["metadata"]["hop_count"] != 2,
            decisions[row["id"]]["12b_correct"] == 4,
            decisions[row["id"]]["direct_search_first_hit_is_gold"],
            abs(decisions[row["id"]]["e4b_correct"] - 4),
            row["id"],
        )
    )
    chosen = []
    for row in selected:
        if (
            row["metadata"]["hop_count"] == 1
            and sum(r["metadata"]["hop_count"] == 1 for r in chosen) >= args.max_bridges
        ):
            decisions[row["id"]]["decision"] = "bridge_quota"
        else:
            chosen.append(row)
            decisions[row["id"]]["decision"] = "selected"
    if len(chosen) < 4:
        raise ValueError("Fewer than four reachable, mixed-reward research problems cleared both calibrations")
    atomic(args.output, b"\n".join(canonical(row) for row in chosen) + b"\n")
    atomic(args.output.with_suffix(".audit.json"), canonical(decisions))
    print(f"Selected {len(chosen)} research tasks")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("fixtures", type=Path)
    prepare.add_argument("tasks", type=Path)
    prepare.set_defaults(action="prepare")
    rollouts = commands.add_parser("profile")
    rollouts.add_argument("tasks", type=Path)
    rollouts.add_argument("output", type=Path)
    rollouts.add_argument("--model", choices=(E4B, GEMMA12B), required=True)
    rollouts.add_argument("--alias", required=True)
    rollouts.add_argument("--url", required=True)
    rollouts.add_argument("--workers", type=int, default=24)
    rollouts.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    rollouts.set_defaults(action="profile")
    selection = commands.add_parser("select")
    selection.add_argument("tasks", type=Path)
    selection.add_argument("output", type=Path)
    selection.add_argument("--e4b", type=Path, nargs="+", required=True)
    selection.add_argument("--gemma12b", type=Path, nargs="+", required=True)
    selection.add_argument("--reject", nargs="*", default=[])
    selection.add_argument("--max-bridges", type=int, default=2)
    selection.set_defaults(action="select")
    args = cli.parse_args()
    if args.action == "prepare":
        tasks = [prepare_candidate(row) for row in lines(args.fixtures)]
        if not tasks or len({t["id"] for t in tasks}) != len(tasks):
            raise ValueError("Expected distinct, nonempty candidates")
        atomic(args.tasks, b"\n".join(canonical(task) for task in tasks) + b"\n")
        print(f"Prepared {len(tasks)} candidates")
    elif args.action == "profile":
        profile(args)
    else:
        select(args)


if __name__ == "__main__":
    main()
