"""Turn pinned SimScholar-SFT tool observations into offline RL citation fixtures."""

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from competition.gemma12b.mixed_rl.pool import atomic, canonical, lines
from competition.gemma12b.mixed_rl.research import CITATION_MODE
from competition.gemma12b.mixed_rl.research_assets import S2, digest
from competition.gemma12b.mixed_rl.research_prepare import BLOCK, Holdout, matching_shards

SOURCE = "trillionlabs/SimScholar-SFT@db65ed940ae56b94ed5dc3f26a8c1d8506f2d4d9"
SHARDS = (
    "ab32c76e47c3ce6e205415294051048f7ec5abd2a117b621377de4c7ba659617",
    "743260aaa6c70fd184e3f0ae78e46a5137ce39bf04771f45f14a89057434c675",
    "fca4b8fb7aa1b283f5c2550157e96f10e563c52a52b2fb85e1fdfbfa2d3484d9",
)


def decode(value):
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return None


def observations(messages):
    """Pair returned tool data with the assistant call that requested it."""
    calls = {}
    for message in messages:
        if message["role"] == "assistant":
            for call in message["tool_calls"] or ():
                calls[call["id"]] = call["function"]
        elif message["role"] == "tool":
            call = calls.pop(message["tool_call_id"], None)
            if not call or call["name"] not in ("paper_info", "read_paper", "list_references"):
                continue
            arguments = decode(call["arguments"])
            result = decode(message["content"])
            if isinstance(arguments, dict) and type(arguments.get("paper_id")) is int:
                yield arguments["paper_id"], call["name"], result


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def literal(answer):
    text = normalize(answer).removesuffix(".")
    if text in {"yes", "no"} or len(text) > 160 or not any(char.isalnum() for char in text):
        return None
    left, right = (r"(?<![\w.])", r"(?!\w|\.\d)") if text[0].isdigit() else (r"(?<!\w)", r"(?!\w)")
    return re.compile(left + re.escape(text) + right)


def source_index(directory, candidates):
    seed_ids = {row["private"]["seed_corpus_id"] for row in candidates.values()}
    target_ids = {row["private"]["target_corpus_id"] for row in candidates.values()}
    allowed_sections = seed_ids | target_ids
    metadata, references, sections = {}, defaultdict(dict), defaultdict(dict)
    matched = set()
    for index, expected in enumerate(SHARDS):
        path = directory / f"train-{index:05d}-of-{len(SHARDS):05d}.parquet"
        if digest(path) != expected:
            raise ValueError(f"Upstream digest mismatch: {path}")
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=64, columns=["sample_id", "query", "gold_answer", "messages"]
        ):
            for trace in batch.to_pylist():
                candidate = candidates.get(trace["sample_id"])
                if candidate and (trace["query"].strip(), trace["gold_answer"].strip()) == (
                    candidate["overlap_text"],
                    candidate["private"]["gold_answer"],
                ):
                    matched.add(trace["sample_id"])
                for paper_id, name, result in observations(trace["messages"]):
                    if name == "paper_info" and isinstance(result, dict) and paper_id == result.get("corpus_id"):
                        metadata.setdefault(paper_id, result)
                    if name == "list_references" and paper_id in seed_ids and isinstance(result, list):
                        for ref in result:
                            if isinstance(ref, dict) and type(ref.get("corpus_id")) is int:
                                references[paper_id][ref["corpus_id"]] = None
                    if name == "read_paper" and paper_id in allowed_sections and isinstance(result, dict):
                        idx, offset, body = result.get("section_idx"), result.get("offset", 0), result.get("text")
                        if result.get("paper_id") == paper_id and type(idx) is int and isinstance(body, str):
                            body = body.strip()
                            if body and type(offset) is int and len(body) <= 16_000 and not BLOCK.search(body):
                                # Multiple traces may read the same section in different line windows.
                                key = idx, offset
                                if len(body) > len(sections[paper_id].get(key, "")):
                                    sections[paper_id][key] = body
    return metadata, references, sections, matched


def paper_view(info, sections):
    titles = {row["section_idx"]: row["title"] for row in info.get("sections", ())}
    return {
        "title": info["title"],
        "abstract": info.get("abstract") or "",
        "references": [],
        "sections": {
            f"{idx}.{offset} {titles.get(idx, 'Section')}": text for (idx, offset), text in sorted(sections.items())
        },
    }


def fixture(row, papers, references, sections):
    private = row["private"]
    seed, target = private["seed_corpus_id"], private["target_corpus_id"]
    if seed not in papers or target not in papers:
        return "paper_metadata_unavailable_or_excluded"
    if target not in references.get(seed, {}):
        return "citation_edge_unobserved"
    answer = literal(private["gold_answer"])
    if answer is None or answer.search(normalize(row["overlap_text"])):
        return "answer_unsupported_or_in_question"
    target_view = paper_view(papers[target], sections.get(target, {}))
    evidence = [name for name, text in target_view["sections"].items() if answer.search(normalize(text))]
    if not evidence and answer.search(normalize(target_view["abstract"])):
        target_view["sections"]["Abstract"] = target_view["abstract"]
        evidence = ["Abstract"]
    if not evidence:
        return "no_matching_target_section"
    distractors = [ref for ref in references[seed] if ref in papers and ref not in {seed, target}][:16]
    if not distractors:
        return "no_observed_cited_distractor"
    neighbors = [ref for ref in references[seed] if ref == target or ref in distractors]
    seed_view = paper_view(papers[seed], sections.get(seed, {}))
    seed_view["references"] = list(map(str, neighbors))
    corpus = {str(ref): paper_view(papers[ref], {}) for ref in distractors}
    corpus.update({str(seed): seed_view, str(target): target_view})
    return {"papers": corpus, "evidence_sections": {str(target): evidence}}


def public_papers(rows, observations, references, holdout):
    task_papers = {
        row["private"][f"{role}_corpus_id"]: row["private"][f"{role}_paper_id"]
        for row in rows.values()
        for role in ("seed", "target")
    }
    neighbors = {ref for cited in references.values() for ref in cited}
    columns = ["corpusid", "paperid", "arxiv", "title"]
    papers, excluded = {}, set()
    for paper in matching_shards("papers", task_papers.keys() | neighbors, columns):
        corpus = paper["corpusid"]
        if holdout.paper_overlap(paper):
            excluded.add(corpus)
        elif paper["paperid"]:
            papers[corpus] = paper
    for corpus, paper_id in task_papers.items():
        if corpus not in papers and corpus not in excluded and corpus in observations:
            observed = {"paperid": paper_id, "title": observations[corpus].get("title") or ""}
            if observed["title"] and not holdout.paper_overlap(observed):
                papers[corpus] = observed
    targets = {row["private"]["target_corpus_id"] for row in rows.values()}
    needs_abstract = {corpus for corpus in targets & papers.keys() if not observations.get(corpus, {}).get("abstract")}
    for paper in matching_shards("abstracts", needs_abstract, ["corpusid", "abstract"]):
        papers[paper["corpusid"]]["abstract"] = paper["abstract"]
    usable = {}
    for corpus, paper in papers.items():
        observed = observations.get(corpus, {})
        title = observed.get("title") or paper.get("title")
        abstract = observed.get("abstract") or paper.get("abstract") or ""
        if title and not BLOCK.search(title + " " + abstract) and not holdout.paper_overlap({**paper, "title": title}):
            usable[corpus] = {**observed, "title": title, "abstract": abstract}
    return usable


def prepare(labels, source, output):
    rows = {
        row["source_id"]: row
        for row in lines(labels / "candidates.jsonl")
        if row["metadata"].get("source_record") == SOURCE and row["metadata"].get("answer_format") == "short_answer"
    }
    metadata, references, sections, matched = source_index(source, rows)
    holdout = Holdout()
    eligible_papers = public_papers(rows, metadata, references, holdout)
    ready, outcomes = [], Counter()
    for sample_id, row in sorted(rows.items()):
        if sample_id not in matched:
            outcomes["upstream_identity_not_matched"] += 1
            continue
        if BLOCK.search(row["overlap_text"]) or holdout.overlaps(row["overlap_text"]):
            outcomes["question_excluded"] += 1
            continue
        result = fixture(row, eligible_papers, references, sections)
        if isinstance(result, str):
            outcomes[result] += 1
            continue
        row["metadata"].update(reward_mode=CITATION_MODE, tool_reachability="observed_source_citation")
        row["private"]["citation_fixture"] = result
        ready.append(row)
        outcomes["ready"] += 1
    atomic(output, b"".join(canonical(row) + b"\n" for row in ready))
    atomic(
        output.with_suffix(".audit.json"),
        canonical(
            {
                "source": SOURCE,
                "shards_sha256": SHARDS,
                "paper_metadata_revision": S2,
                "short_answer_candidates": len(rows),
                "outcomes": outcomes,
            }
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.labels, args.source, args.output)
