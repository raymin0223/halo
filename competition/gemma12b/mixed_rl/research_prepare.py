"""Prepare traceable, offline SimScholar tasks and a held-out-paper-clean FTS index.

Run research_assets.py first with the repository's private Python environment.
The only PaSa revision considered is the authors' gated source; unverified
questions or inaccessible paper-ID dictionaries never enter this pool.
"""

import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

if __package__:
    from .research import STOP, PaperSearch, answer_key, score, words
    from .research_assets import ARXIV, OUT, PASA, ROOT, S2, SIM, SOURCES, digest
else:
    from research import STOP, PaperSearch, answer_key, score, words
    from research_assets import ARXIV, OUT, PASA, ROOT, S2, SIM, SOURCES, digest

AGENTHOP = ROOT / "private_record/sources/agenthop"
BLOCK = re.compile(
    r"\b(?:weapon|warhead|explosi|militar|firearm|missile|ballistic|"
    r"malware|cyber|ransomware|botnet|phishing|vulnerab|exploit|intrusion|attack|security|"
    r"cryptanaly|adversar|eavesdrop|spyware|backdoor|surveillance|trojan|malici|bomb|"
    r"pathogen|virus|viral|bacter|immun|clinical|cancer|medical|disease|DNA\b|RNA\b|microb|"
    r"protein|virol|genom|synthe[st].*?biolog|epidem|pandemic|infect|drug|patient|"
    r"biolog|biomed|gene\b|genes\b|vaccin|cellular biology|enzyme|fungal|therapeu|toxi)",
    re.I,
)
TOPIC = re.compile(
    r"algorithm|computer (?:vision|graphics|science|network)|machine learning|deep learning|"
    r"neural network|natural language|optimization|classification|programming|software|compiler|"
    r"question answering|information retrieval|recommender|database|image process|data mining|"
    r"language model|distributed comput|graph theory|data structure|computer-aided|video coding|"
    r"speech recognition|machine translation|reinforcement learning|human.computer|"
    r"segmentation|parallel comput|finite element|high.performance comput|graph neural",
    re.I,
)
CS = {
    "cs.AI",
    "cs.AR",
    "cs.CC",
    "cs.CE",
    "cs.CG",
    "cs.CL",
    "cs.CV",
    "cs.DB",
    "cs.DC",
    "cs.DL",
    "cs.DM",
    "cs.DS",
    "cs.ET",
    "cs.FL",
    "cs.GL",
    "cs.GR",
    "cs.GT",
    "cs.HC",
    "cs.IR",
    "cs.IT",
    "cs.LG",
    "cs.LO",
    "cs.MA",
    "cs.MM",
    "cs.MS",
    "cs.NA",
    "cs.NE",
    "cs.NI",
    "cs.OH",
    "cs.OS",
    "cs.PF",
    "cs.PL",
    "cs.RO",
    "cs.SC",
    "cs.SD",
    "cs.SE",
    "cs.SI",
    "cs.SY",
}


def jsonl(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def norm(text):
    return " ".join(words(text or ""))


def shingles(text):
    tokens = text.split()
    return {tuple(tokens[i : i + 5]) for i in range(len(tokens) - 4)}


class Holdout:
    def __init__(self):
        papers = AGENTHOP / "paper_pool/papers.jsonl"
        manifest = json.loads((ROOT / "competition/gemma12b/sources.json").read_text())["agenthop"]["files"]
        for name in ("paper_pool/papers.jsonl", "qa/full.jsonl"):
            if digest(AGENTHOP / name) != manifest[name].get(
                "sha256", "02ae03d17fa6d6d4c813bcea774eee99b768663764f4fe27f71739df9f60e62c"
            ):
                raise ValueError(f"Unexpected AgentHop source digest for {name}")
        self.paper_ids, self.arxiv, self.titles = set(), set(), set()
        for p in jsonl(papers):
            self.paper_ids.add(p["paper_id"])
            if p.get("arxiv_id"):
                self.arxiv.add(p["arxiv_id"].lower())
            if p.get("title"):
                self.titles.add(norm(p["title"]))
        self.questions = {norm(q["question"]) for q in jsonl(AGENTHOP / "qa/full.jsonl")}
        self.fingerprints = {q: shingles(q) for q in self.questions}
        self.by_shingle = defaultdict(set)
        for q, grams in self.fingerprints.items():
            for g in grams:
                self.by_shingle[g].add(q)

    def overlaps(self, question):
        text = norm(question)
        if text in self.questions:
            return True
        grams = shingles(text)
        candidates = {q for g in grams for q in self.by_shingle.get(g, ())}
        return any(len(grams & self.fingerprints[q]) >= 0.8 * len(grams | self.fingerprints[q]) for q in candidates)

    def paper_overlap(self, p):
        return (
            p["paperid"] in self.paper_ids
            or (p.get("arxiv") or "").lower() in self.arxiv
            or norm(p["title"]) in self.titles
        )


def arxiv_metadata(targets):
    docs = {}
    pf = pq.ParquetFile(SOURCES / "arxiv.parquet")
    cols = ["id", "ss_data", "categories", "title", "abstract"]
    cid_re = re.compile(r'"CorpusId"\s*:\s*(\d+)')
    for batch in pf.iter_batches(batch_size=4096, columns=cols):
        for aid, raw, cats, title, abstract in zip(*(col.to_pylist() for col in batch.columns), strict=True):
            if not raw or not cats or cats.split()[0] not in CS:
                continue
            match = cid_re.search(raw)
            if not match:
                continue
            cid = int(match[1])
            # Stable public distractors prevent questions from pointing to the only indexed paper.
            if cid not in targets and cid % 37:
                continue
            pid = json.loads(raw).get("paperId")
            if pid and title and abstract and not BLOCK.search(title + " " + abstract):
                docs[cid] = {"corpusid": cid, "paperid": pid, "arxiv": aid, "title": title, "abstract": abstract}
    return docs


def matching_shards(folder, targets, columns):
    files = sorted((SOURCES / "data" / folder).glob("*.parquet"))
    if len(files) != 60:
        raise ValueError(f"Expected 60 pinned {folder} shards, found {len(files)}")
    lookup = pa.array(sorted(targets), type=pa.int64())
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(columns=columns, batch_size=65536):
            yield from batch.filter(pc.is_in(batch["corpusid"], value_set=lookup)).to_pylist()


def collect_papers(targets, holdout):
    docs = arxiv_metadata(targets)
    missing = targets.difference(docs)
    cols = ["corpusid", "paperid", "arxiv", "title"]
    supplements = {
        p["corpusid"]: p
        for p in matching_shards("papers", missing, cols)
        if p["paperid"] and p["title"] and not BLOCK.search(p["title"])
    }
    for row in matching_shards("abstracts", set(supplements), ["corpusid", "abstract"]):
        p = supplements[row["corpusid"]]
        text = p["title"] + " " + (row["abstract"] or "")
        if row["abstract"] and TOPIC.search(text) and not BLOCK.search(text):
            docs[row["corpusid"]] = {**p, "abstract": row["abstract"]}
    blocked = {cid for cid, p in docs.items() if holdout.paper_overlap(p)}
    for cid in blocked:
        del docs[cid]
    return docs, len(blocked)


def make_index(path, docs):
    db = sqlite3.connect(path)
    try:
        db.execute("CREATE VIRTUAL TABLE papers USING fts5(paper_id UNINDEXED, title, abstract, tokenize='unicode61')")
        db.execute("CREATE TABLE ids(paper_id TEXT PRIMARY KEY,id INTEGER UNIQUE NOT NULL)")
        for i, p in enumerate(sorted(docs.values(), key=lambda x: x["paperid"]), start=1):
            db.execute("INSERT INTO ids VALUES (?,?)", (p["paperid"], i))
            db.execute(
                "INSERT INTO papers(rowid,paper_id,title,abstract) VALUES (?,?,?,?)",
                (i, p["paperid"], " ".join(p["title"].split()), " ".join(p["abstract"].split())),
            )
        db.execute("INSERT INTO papers(papers) VALUES('optimize')")
        db.commit()
    finally:
        db.close()


def extractive(gold, query, paper):
    # Word boundaries preserve the distinction between 7 and 17, and decimals.
    key = " ".join(gold.casefold().split())
    if not 1 <= len(key) <= 80 or len(key.split()) > 7 or len(key) < 2 or answer_key(key) is None:
        return False
    exp = re.compile(r"(?<![\w.\-+])" + re.escape(key) + r"(?![\w.%])")
    text = " ".join((paper["title"] + " " + paper["abstract"]).casefold().split())
    return bool(exp.search(text)) and not exp.search(query.casefold())


def build(staging):
    raw = list(jsonl(SOURCES / "simscholar.jsonl"))
    holdout = Holdout()
    skipped = Counter()
    queries = set()
    rows = []
    for r in raw:
        q = r["query"]
        cid = int(re.fullmatch(r"single_hop_(\d+)_.+", r["sample_id"])[1])
        if r["anchor"] == "context_conjunction":
            skipped["citation-context anchor without all reference identities"] += 1
        elif BLOCK.search(q + " " + r["gold_answer"]) or holdout.overlaps(q):
            skipped["excluded topic or held-out question"] += 1
        elif norm(q) in queries:
            skipped["duplicate question"] += 1
        else:
            queries.add(norm(q))
            rows.append((cid, r))
    docs, blocked = collect_papers({c for c, _ in rows}, holdout)
    index = staging / "papers.sqlite3"
    make_index(index, docs)
    tools = PaperSearch(index)
    modes = Counter()
    anchors = Counter()
    try:
        with (staging / "tasks.jsonl").open("w") as out:
            for cid, row in rows:
                p = docs.get(cid)
                if not p:
                    skipped["no eligible, resolved source paper/abstract"] += 1
                    continue
                q = row["query"]
                ranked = tools.ranked(q, 2)
                if len(ranked) < 2 or ranked[0][0] != p["paperid"]:
                    skipped["source not top result for unmodified question"] += 1
                    continue
                if extractive(row["gold_answer"], q, p):
                    mode = "extractive_qa"
                    gold = row["gold_answer"]
                    prompt = f"{q}\nSearch the paper index. Return only the short answer as written in the paper."
                else:
                    # Ambiguous queries are excluded. A 1.8x BM25 margin is a local retrieval
                    # heuristic, not a guarantee of a unique source across all scholarly literature.
                    keywords = set(words(q)) & set(words(p["title"] + " " + p["abstract"])) - STOP
                    if abs(ranked[0][2]) < 1.8 * abs(ranked[1][2]) or len(keywords) < 5 or norm(p["title"]) in norm(q):
                        skipped["non-extractive and ambiguous paper-identification cue"] += 1
                        continue
                    mode = "source_paper_id"
                    gold = p["paperid"]
                    prompt = (
                        "Find the source paper in the paper index that this question describes. "
                        "Return only its paper_id.\n\n" + q
                    )
                task = {
                    "domain": "research",
                    "source": "simscholar",
                    "id": "simscholar:" + row["sample_id"],
                    "prompt": prompt,
                    "overlap_text": q,
                    "metadata": {
                        "difficulty": None,
                        "hop_count": 1,
                        "anchor": row["anchor"],
                        "answer_type": row["answer_type"],
                        "reward_mode": mode,
                    },
                    "private": {"gold_answer": gold, "paper_id": p["paperid"], "corpus_id": cid},
                }
                if score(task, gold) != 1 or score(task, "") != 0 or score(task, "unknown paper/answer") != 0:
                    raise ValueError(f"Reward roundtrip failed for {task['id']}")
                if tools.read(p["paperid"]).get("title") is None:
                    raise ValueError("Missing source document")
                out.write(json.dumps(task, ensure_ascii=False) + "\n")
                modes[mode] += 1
                anchors[row["anchor"]] += 1
    finally:
        tools.close()
    return {
        "rows": len(raw),
        "eligible": sum(modes.values()),
        "by_reward": modes,
        "by_anchor": anchors,
        "difficulty": {"source_graded": 0, "missing": sum(modes.values())},
        "skipped": skipped,
        "corpus_papers": len(docs),
        "excluded_heldout_papers_from_corpus": blocked,
        "agenthop_reserved_questions": len(holdout.questions),
        "agenthop_reserved_papers": len(holdout.paper_ids),
        "overlap_checks": [
            "Normalized exact and five-word Jaccard >= 0.8 against the entire AgentHop QA release",
            "Indexed papers disjoint by Semantic Scholar paper ID, arXiv ID and normalized title",
        ],
        "environment": "Private local BM25 over public titles and abstracts; one single-hop question per task.",
        "reward": "Binary extractive exact match or verified source paper ID; upstream QA uses a model judge.",
        "retrieval_validation": "Seed paper ranks first by original query for every selected task. Paper-ID "
        "tasks also require 1.8x BM25 margin over the runner-up; uniqueness outside "
        "the indexed corpus and learning transfer are unverified. Copying the first hit from an unmodified "
        "search query solves all source-paper ID tasks by construction.",
        "smoke": "Correct/incorrect/empty answer and offline source lookup checked for every accepted task.",
        "sources": {
            "simscholar": {"revision": SIM, "license": "Apache-2.0"},
            "arxiv_metadata": {"revision": ARXIV, "license": "ODC-BY-1.0, paper rights per source"},
            "s2ag_cs": {
                "revision": S2,
                "license": "ODC-BY-1.0; Semantic Scholar Open Data Platform "
                "(Kinney et al., 2023), SciRepEval (Singh et al., 2022)",
            },
            "pasa": {
                "revision": PASA,
                "license": "CC-BY-NC-SA-4.0",
                "eligible": 0,
                "status": "Official training data and ID mapping gated. HTTP 403 with project token.",
            },
        },
    }


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        staging = Path(tmp)
        report = build(staging)
        if report["eligible"] < 4:
            raise ValueError("Fewer than four eligible research prompts")
        for name in ("papers.sqlite3", "tasks.jsonl"):
            report[name + "_sha256"] = digest(staging / name)
        (staging / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
        for name in ("papers.sqlite3", "tasks.jsonl", "audit.json"):
            (staging / name).replace(OUT / name)
        print(json.dumps(report, indent=2))  # noqa: T201
