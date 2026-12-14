"""Build the immutable v2.0 No-SWE catalog from the completed E4B prescreens."""

import argparse
import fcntl
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from competition.gemma12b.mixed_rl import pool, research
from competition.gemma12b.mixed_rl.length_reward import MAX_OUTPUT_TOKENS
from competition.gemma12b.mixed_rl.routing import LEVELS, RouteLabels, measurement_level
from competition.gemma12b.mixed_rl.routing_scores import MODEL, MODEL_REVISION, RoutingScores, materialize

V1_RELEASE = "2c54e317e57c5d0c293fc1b300e11853085b1367e8bcfd72f51b35ec66aecbe4"
SEEDS = set(range(42, 50))
RESEARCH_CANDIDATES = pool.ROOT / "private_record/phase1/research-candidates/qasper-hotpotqa-extractive"
RESEARCH_SCREEN = pool.ROOT / "private_record/phase1/research-prescreens/qasper-hotpotqa-e4b-32k"
MATH_SCREEN = pool.ROOT / "private_record/phase1/math-science-prescreens/e4b-32k-x8"
MATH_CANDIDATES = pool.BASE / "math-science-additional-candidates"


def checked_bytes(path, expected):
    data = path.read_bytes()
    if pool.digest(data) != expected:
        raise ValueError(f"Prescreen fingerprint mismatch for {path}")
    return data


def screen_report(folder, count):
    summary = json.loads((folder / "summary.json").read_bytes())
    report = checked_bytes(folder / "by-task.jsonl", summary["by_task_sha256"])
    payload = [json.loads(line) for line in report.splitlines()]
    by_id = {row["id"]: row for row in payload}
    if len(payload) != count or len(by_id) != count:
        raise ValueError("Prescreen must report every question exactly once")
    protocol = summary["protocol"]
    if (protocol["model"], protocol["revision"], set(protocol["seeds"])) != (MODEL, MODEL_REVISION, SEEDS):
        raise ValueError("Prescreen uses a different model or seed set")
    return by_id, summary


def qasper_fixture(row):
    paper = row["paper"]
    uid = paper["arxiv_id"]
    sections = {}
    menu = []
    for index, section in enumerate(paper["sections"]):
        key = f"s{index}"
        title = section.get("section_name") or "Untitled section"
        sections[key] = f"{title}\n\n" + "\n\n".join(section["paragraphs"])
        menu.append(f"{key} {title}")
    papers = {uid: {"title": paper["title"], "abstract": paper["abstract"], "sections": sections}}
    headings = "\n".join(menu)
    prompt = (
        f"Starting paper ID: {uid}\nTitle: {paper['title']}\n"
        f"Abstract: {paper['abstract']}\nAvailable sections:\n{headings}\n\n"
        f"Question: {row['prompt']}"
    )
    refs = []
    for answer in row["reference_answers"]:
        required = set()
        for ref in answer["evidence"]:
            index = ref["section_index"]
            paragraph = paper["sections"][index]["paragraphs"][ref["paragraph_index"]]
            if paragraph != ref["text"]:
                raise ValueError("QASPER evidence differs from the screened paragraph")
            required.add((uid, f"s{index}"))
        refs.append({"spans": answer["extractive_spans"], "evidence_sections": sorted(required)})
    return prompt, papers, refs


def hotpot_fixture(row):
    documents = {doc["title"]: (f"d{index}", doc["sentences"]) for index, doc in enumerate(row["context"])}
    if len(documents) != len(row["context"]):
        raise ValueError("HotpotQA document titles must be unique")
    papers = {
        uid: {"title": title, "abstract": " ".join(sentences), "sections": {"text": "\n".join(sentences)}}
        for title, (uid, sentences) in documents.items()
    }
    refs = []
    for answer in row["reference_answers"]:
        required = set()
        for ref in answer["evidence"]:
            uid, sentences = documents[ref["title"]]
            if sentences[ref["sentence_index"]] != ref["text"]:
                raise ValueError("HotpotQA evidence differs from the screened sentence")
            required.add((uid, "text"))
        if len(required) < 2:
            raise ValueError("HotpotQA reward requires evidence from two documents")
        refs.append({"spans": answer["extractive_spans"], "evidence_sections": sorted(required)})
    return row["prompt"], papers, refs


def research_task(candidate):
    if candidate["source_split"] != "train" or candidate["metadata"]["answer_type"] != "extractive":
        raise ValueError("Expected a screened extractive training candidate")
    if candidate["source"] == "allenai/qasper":
        prompt, papers, refs = qasper_fixture(candidate)
    elif candidate["source"] == "hotpotqa/hotpot_qa":
        prompt, papers, refs = hotpot_fixture(candidate)
    else:
        raise ValueError("Unexpected grounded research source")
    task = {
        **{key: candidate[key] for key in ("id", "domain", "overlap_text", "source", "source_id", "source_revision")},
        "prompt": prompt,
        "metadata": {**candidate["metadata"], "reward_mode": research.GROUNDED_SPAN_MODE, "source_split": "train"},
        "private": {"citation_fixture": {"papers": papers}, "span_references": refs},
    }
    if not refs or any(
        not reference["evidence_sections"]
        or not research.score(task, reference["spans"], reference["evidence_sections"])
        for reference in refs
    ):
        raise ValueError(f"Invalid grounded references for {task['id']}")
    return task


def read_math(folder, previous):
    report, summary = screen_report(folder, 2051)
    protocol = summary["protocol"]
    if summary["generations"] != 2051 * len(SEEDS) or protocol["sampling"]["max_tokens"] != MAX_OUTPUT_TOKENS:
        raise ValueError("Math and Science require the complete 32K prescreen")
    frozen_previous = b"".join(pool.canonical(row) + b"\n" for row in previous)
    if pool.digest(frozen_previous) != protocol["inputs"]["release"]:
        raise ValueError("Prescreened baseline differs from the immutable v1.0 Math and Science rows")
    cohort = list(previous)
    for key in ("math", "science"):
        data = checked_bytes(MATH_CANDIDATES / f"{key}.jsonl", protocol["inputs"][key])
        extra = [json.loads(line) for line in data.splitlines()]
        if len(extra) != 600 or any(row["domain"] != key for row in extra):
            raise ValueError("Unexpected added Math or Science selection")
        for row in extra:
            cohort.append({
                **row,
                "domain": pool.MATH_SCIENCE_DOMAIN,
                "metadata": {**row["metadata"], "subdomain": key},
            })
    outcomes = defaultdict(dict)
    with closing(sqlite3.connect(f"file:{folder / 'attempts.sqlite3'}?mode=ro", uri=True)) as db:
        for uid, seed, correct, tokens, capped in db.execute("SELECT task_id, seed, correct, tokens, capped FROM attempts"):
            if correct not in (0, 1) or not 0 <= tokens <= MAX_OUTPUT_TOKENS or capped not in (0, 1):
                raise ValueError("Invalid Math or Science attempt")
            outcomes[uid][seed] = bool(correct)
    return cohort, report, outcomes, summary


def read_research(folder):
    report, summary = screen_report(folder, 1000)
    protocol = summary["protocol"]
    if summary["episodes"] != 1000 * len(SEEDS) or protocol["limits"]["training"] != {
        "turns": 20,
        "output_per_call": MAX_OUTPUT_TOKENS,
        "cumulative_uncached_tokens": research.CITATION_ROLLOUT_TOTAL_TOKENS,
    }:
        raise ValueError("Research requires the complete training-profile prescreen")
    cohort = []
    for name in ("qasper", "hotpotqa"):
        file = f"{name}.jsonl"
        data = checked_bytes(RESEARCH_CANDIDATES / file, protocol["inputs"][file])
        cohort.extend(research_task(json.loads(line)) for line in data.splitlines())
    tasks = {row["id"]: row for row in cohort}
    outcomes = defaultdict(dict)
    with closing(sqlite3.connect(f"file:{folder / 'attempts.sqlite3'}?mode=ro", uri=True)) as db:
        for uid, seed, record in db.execute("SELECT id, seed, record FROM attempts WHERE profile='training'"):
            attempt = json.loads(record)
            if (uid, seed, "training") != (attempt["id"], attempt["seed"], attempt["profile"]):
                raise ValueError("Research attempt row has a mismatched identity")
            reward = research.score(tasks[uid], attempt["answer_spans"], attempt["section_reads"])
            if reward != attempt["reward"]:
                raise ValueError(f"Research training and prescreen reward disagree for {uid} seed {seed}")
            outcomes[uid][seed] = bool(reward)
    return cohort, report, outcomes, summary


def retain(cohort, report, outcomes, provenance, folder, panel):
    ids = {row["id"] for row in cohort}
    if len(cohort) != len(ids) or ids != report.keys() or ids != outcomes.keys():
        raise ValueError("Candidate rows and prescreen evidence have different task IDs")
    retained = []
    excluded = []
    labels = {}
    for row in cohort:
        uid = row["id"]
        result = report[uid]
        correct_by_seed = outcomes[uid]
        successes = sum(correct_by_seed.values())
        if (
            correct_by_seed.keys() != SEEDS
            or result["source_id"] != row["source_id"]
            or result["correct"] != successes
            or result["valid_responses"] != len(SEEDS)
        ):
            raise ValueError(f"Incomplete or inconsistent prescreen for {uid}")
        measurement = {
            "model": MODEL,
            "revision": MODEL_REVISION,
            "attempts": len(SEEDS),
            "successes": successes,
            "correct_by_seed": {str(seed): correct for seed, correct in correct_by_seed.items()},
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "screen_report": str((folder / "by-task.jsonl").relative_to(pool.ROOT)),
            "screen_report_sha256": provenance["by_task_sha256"],
        }
        level = "excluded" if successes == len(SEEDS) else measurement_level(measurement)
        if level != result["label"]:
            raise ValueError(f"Prescreen label differs from the frozen outcomes for {uid}")
        if level == "excluded":
            excluded.append(uid)
            continue
        if pool.overlaps_panel(panel, row):
            raise ValueError(f"Candidate overlaps the frozen evaluation panel: {uid}")
        labels[uid] = level
        retained.append({
            **row,
            "metadata": {**row["metadata"], "difficulty": level, "difficulty_measurement": measurement},
        })
    return retained, labels, sorted(excluded)


def report_counts(rows, labels, scores):
    counts = {}
    for row in rows:
        name = row["domain"]
        if name == pool.MATH_SCIENCE_DOMAIN:
            name = "math" if row["source"] == "agentica-org/DeepScaleR-Preview-Dataset" else "science"
        all_rows, filtered = counts.setdefault(name, (Counter(), Counter()))
        level = labels.levels[row["id"]]
        all_rows[level] += 1
        if row["id"] not in scores.excluded:
            filtered[level] += 1
    return {
        domain: {
            name: {"total": sum(levels.values()), **{level: levels[level] for level in LEVELS}}
            for name, levels in (("exclude_off", all_rows), ("exclude_on", filtered))
        }
        for domain, (all_rows, filtered) in counts.items()
    }


def build(math_folder, research_folder):
    _, original = pool.catalog(V1_RELEASE)
    baseline = json.loads(pool.release_path(V1_RELEASE, ".manifest.json").read_bytes())
    old_labels = RouteLabels.load(original, release=V1_RELEASE).levels
    panel, sizes, panel_hash = pool.frozen_panel()
    if (baseline["panel_sha256"], baseline["panels"]) != (panel_hash, sizes):
        raise ValueError("Frozen evaluation panel differs from v1.0")
    previous_math = [row for row in original if row["domain"] == pool.MATH_SCIENCE_DOMAIN]
    rows = [row for row in original if row["domain"] != pool.MATH_SCIENCE_DOMAIN]
    levels = {row["id"]: old_labels[row["id"]] for row in rows}

    math = read_math(math_folder, previous_math)
    papers = read_research(research_folder)
    math_rows, math_levels, math_excluded = retain(*math, math_folder, panel)
    research_rows, research_levels, research_excluded = retain(*papers, research_folder, panel)
    if levels.keys() & research_levels.keys() or math_levels.keys() & research_levels.keys():
        raise ValueError("Added Research overlaps an existing task ID")
    rows.extend(math_rows)
    rows.extend(research_rows)
    levels.update(math_levels)
    levels.update(research_levels)
    labels = RouteLabels.from_levels(rows, levels)
    scores = RoutingScores.from_rows("v2.0", rows, labels)
    counts = report_counts(rows, labels, scores)
    manifest = pool.publish(
        rows,
        {
            **baseline["source_digests"],
            "e4b_math_science_v2_screen": math[3]["by_task_sha256"],
            "e4b_research_v2_screen": papers[3]["by_task_sha256"],
        },
        sizes,
        panel_hash,
        baseline["excluded_global_overlap"],
        levels=levels,
        activate=False,
        derivation={
            **baseline["derivation"],
            "dataset_version": "v2.0",
            "v1_source_release": V1_RELEASE,
            "math_science_v2": {"screened": len(math[0]), "excluded_8_of_8": math_excluded},
            "research_v2": {"screened": len(papers[0]), "excluded_8_of_8": research_excluded},
        },
    )
    key = manifest["release"]
    materialize(key)
    scores = RoutingScores.load(key, rows, labels)
    if counts != report_counts(rows, labels, scores):
        raise ValueError("Published routing scores differ from the verified candidate counts")
    record = {
        "version": "v2.0",
        "release": key,
        "source_release": V1_RELEASE,
        "domains": counts,
        "totals": {
            mode: sum(count[mode]["total"] for count in counts.values())
            for mode in ("exclude_off", "exclude_on")
        },
    }
    path = pool.BASE / "rl-pool-v2.0.json"
    data = pool.canonical(record)
    with (pool.BASE / ".catalog.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError("Cannot redefine the recorded v2.0 release")
        else:
            pool.atomic(path, data)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--math-screen", type=Path, default=MATH_SCREEN)
    parser.add_argument("--research-screen", type=Path, default=RESEARCH_SCREEN)
    args = parser.parse_args()
    record = build(args.math_screen.resolve(), args.research_screen.resolve())
    sys.stdout.write(json.dumps(record, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
