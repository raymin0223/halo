"""Audit a prepared Gemma mix against the frozen development and reserved agent panels."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from datasets import load_from_disk

PHASE = Path(__file__).resolve().parents[2] / "private_record/phase1"
STORE = PHASE.parent / "sources"


def read(path):
    return json.loads(path.read_bytes())


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def reference_tasks():
    panel = [json.loads(line) for line in (PHASE / "panel.jsonl").read_text().splitlines()]
    by_id = {}
    for source, key, field, split in (
        ("aime", "problem_idx", "problem", "train"),
        ("mmlu", "question_id", "question", "test"),
    ):
        for row in pq.read_table(
            STORE / source / "data" / f"{split}-00000-of-00001.parquet", columns=[key, field]
        ).to_pylist():
            by_id[f"{source}-{row[key]}"] = row[field]
    for row in panel:
        instruction = (
            row["prompt"]
            .removeprefix("Locate the following target in the screenshot: ")
            .split("\nReturn its center")[0]
            if row["source"] == "screenspot"
            else by_id[row["id"]]
        )
        yield "compare", row["source"], row["id"], instruction
    issues = {
        r["instance_id"]: r["problem_statement"]
        for r in pq.read_table(
            STORE / "swe_verified/data/test-00000-of-00001.parquet", columns=["instance_id", "problem_statement"]
        ).to_pylist()
    }
    questions = {
        r["id"]: r["question"] for line in (STORE / "agenthop/qa/full.jsonl").open() if (r := json.loads(line))
    }
    reasons = {}
    for domain in ("retail", "airline", "telecom"):
        for row in read(PHASE / f"agent-envs/tau2/data/tau2/domains/{domain}/tasks.json"):
            reasons[domain, row["id"]] = row["user_scenario"]["instructions"]["reason_for_call"]
    for split in ("compare", "blind_final"):
        agents = read(PHASE / f"agent-panels/{split}.json")
        for row in agents["app"]:
            yield (
                split,
                "appworld",
                row["id"],
                read(STORE / "appworld/data/tasks" / row["id"] / "specs.json")["instruction"],
            )
        for row in agents["swe"]:
            yield split, "swe", row["id"], issues[row["id"]]
        for row in agents["research"]:
            yield split, "agenthop", row["id"], questions[row["id"]]
        for row in agents["support"]:
            yield split, "support", row["id"], reasons[row["domain"], row["task_id"]]


def audit(dest):
    exact, postings = defaultdict(set), defaultdict(set)
    sizes = {}
    counts = defaultdict(Counter)
    for split, source, uid, text in reference_tasks():
        key = split, source, uid
        text = normalized(text)
        if not text:
            raise ValueError(f"Missing reference task text for {key}")
        counts[split][source] += 1
        exact[text].add(key)
        words = text.split()
        grams = set(zip(*(words[i:] for i in range(5)), strict=False))
        sizes[text] = len(grams)
        for g in grams:
            postings[g].add(text)
    # Common short UI labels and question fragments need the screenshot or options to identify a task.
    # Compare short texts in full. Scan for longer embedded stems even inside an unrelated surrounding turn.
    texts_seen, matches = {}, set()
    data = load_from_disk(str(dest))["train"].select_columns(["messages"])
    with (dest / "provenance.jsonl").open() as provenance:
        for sample, line in zip(data, provenance, strict=True):
            r = json.loads(line)
            for msg in json.loads(sample["messages"]):
                for field in ("content", "reasoning", "reasoning_content", "tool_calls"):
                    value = msg.get(field)
                    if not value:
                        continue
                    if isinstance(value, list) and all(isinstance(x, dict) and x.get("type") == "text" for x in value):
                        value = "\n".join(x["text"] for x in value)
                    if not isinstance(value, str):
                        value = json.dumps(value, ensure_ascii=False)
                    digest = hashlib.sha256(value.encode()).digest()
                    if digest not in texts_seen:
                        s = normalized(value)
                        found = set(exact.get(s, ()))
                        words = s.split()
                        grams = set(zip(*(words[i:] for i in range(5)), strict=False))
                        for candidate, n in Counter(t for g in grams for t in postings.get(g, ())).items():
                            if (5 * n >= 4 * (len(grams) + sizes[candidate] - n)) or (
                                sizes[candidate] >= 8
                                and n == sizes[candidate]
                                and " " + candidate + " " in " " + s + " "
                            ):
                                found.update(exact[candidate])
                        texts_seen[digest] = found
                    for key in texts_seen[digest]:
                        matches.add((*key, r["source"], r["id"], msg["role"], field, digest.hex()))
    result = {
        "panel_sizes": counts,
        "distinct_text_fields": len(texts_seen),
        "matches": sorted(matches),
        "method": "Case-folded word equality, word-five-gram Jaccard >=0.8, or an embedded complete normalized reference with >=8 distinct five-grams. Scans recorded message content, reasoning and calls. Source-level image and scenario checks are separate.",
    }
    (dest / "panel-overlap.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", nargs="?", choices=("sft-native-app6k", "sft-native-served"), default="sft-native-app6k"
    )
    audit(PHASE / parser.parse_args().dataset)
