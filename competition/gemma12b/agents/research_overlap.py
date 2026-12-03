"""Audit the reserved AgentHop questions against the pinned research training pools."""

# ruff: noqa: T201
import json
import re
from collections import defaultdict

import pyarrow.parquet as pq
from research import DATA, DATA_REV, PRIVATE, fetch_checked, prepare, save, sha

HOT_REV = "1908d6afbbead072334abe2965f91bd2709910ab"
CHART_REV = "044eabfc306abfe9340c5741f0093aefc5973d06"
HOT_SHARDS = {
    "train-00000-of-00002.parquet": "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68",
    "train-00001-of-00002.parquet": "713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f",
}
CHART_FILES = {
    "train_augmented.json": "77342d8527d2a194a6011ce3f4389ea32d9c50cfe60b10c74dbe1cd2e49724da",
    "train_human.json": "4eaaa03e406dbbbe43caff925dbec9930b87fadba960f1c2ab30a5def287c384",
}


def grams(text):
    words = text.split()
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def audit():
    source = PRIVATE / "sources/research-overlap"
    hotpot, chart = [], []
    for name, digest in HOT_SHARDS.items():
        url = f"https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/{HOT_REV}/fullwiki/{name}"
        fetch_checked(source / name, url, digest)
        hotpot.extend(pq.read_table(source / name, columns=["question"]).column("question").to_pylist())
    for name, digest in CHART_FILES.items():
        url = f"https://raw.githubusercontent.com/vis-nlp/ChartQA/{CHART_REV}/ChartQA%20Dataset/train/{name}"
        fetch_checked(source / name, url, digest)
        chart.extend(r["query"] for r in json.loads((source / name).read_text()))
    seeker = PRIVATE / "sources/seeker/0.8k_train_data.json"
    if sha(seeker) != "638dac3e6cb9012d1d4498795195da16f89cefa0bbb42f554c606b2d872d659d":
        raise ValueError("SimpleDeepSearcher data differ from the SFT recipe")
    training_sources = {
        "HotpotQA fullwiki train": hotpot,
        "ChartQA train (human and augmented)": chart,
        "SimpleDeepSearcher full SFT source": [r["question"] for r in json.loads(seeker.read_text())],
    }
    questions = {r["id"]: r for r in map(json.loads, (DATA / "qa/full.jsonl").read_text().splitlines())}
    compare, blind = prepare()
    split_papers = []
    targets = set()
    for partition in (compare, blind):
        papers = set()
        for row in partition:
            q = questions[row["id"]]
            papers.update([q["seed_paper_id"], *q["bridge_paper_ids"], *q["gold_paper_ids"]])
            targets.add(normalize(q["question"]))
        split_papers.append(papers)
    if len(targets) != 128 or split_papers[0] & split_papers[1]:
        raise ValueError("Reserved questions or evidence papers overlap")
    fingerprints = {t: grams(t) for t in targets}
    inverted = defaultdict(set)
    for text, shingles in fingerprints.items():
        for g in shingles:
            inverted[g].add(text)
    result = {
        "agenthop_revision": DATA_REV,
        "compare": len(compare),
        "blind": len(blind),
        "shared_seed_bridge_target_papers": len(split_papers[0] & split_papers[1]),
        "hotpotqa_revision": HOT_REV,
        "chartqa_revision": CHART_REV,
        "sources": {},
    }
    for source_name, prompts in training_sources.items():
        exact, near = set(), set()
        for prompt in prompts:
            text = normalize(prompt)
            if text in targets:
                exact.add(text)
            shingles = grams(text)
            candidates = {candidate for g in shingles for candidate in inverted.get(g, ())}
            for candidate in candidates:
                known = fingerprints[candidate]
                if len(known & shingles) / len(known | shingles) >= 0.8:
                    near.add(candidate)
        result["sources"][source_name] = {
            "train_rows": len(prompts),
            "matched_exact": len(exact),
            "matched_jaccard_0.8": len(near),
        }
    dest = PRIVATE / "phase1/agenthop-overlap.json"
    save(dest, result)
    print(json.dumps(result, indent=2))
    if any(count["matched_exact"] or count["matched_jaccard_0.8"] for count in result["sources"].values()):
        raise ValueError(f"AgentHop overlap found; review {dest} before training")


if __name__ == "__main__":
    audit()
