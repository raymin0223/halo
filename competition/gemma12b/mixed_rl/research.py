"""Offline research tools. Send only the prompt and tool outputs to the policy.

Paper IDs are Semantic Scholar paper IDs. Final answers are the contents of the
last submitted answer, after the serving adapter has parsed the actor message.
The QA reward uses an extractive exact match on a verified subset; the upstream
SimScholar QA implementation uses a model judge instead.
"""

import re
import sqlite3
import unicodedata
from collections import Counter
from decimal import Decimal
from pathlib import Path

STOP = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "give",
    "has",
    "have",
    "how",
    "in",
    "into",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "paper",
    "papers",
    "study",
    "studies",
    "that",
    "the",
    "their",
    "these",
    "they",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
    "using",
    "according",
    "used",
    "authors",
    "research",
    "author",
    "present",
    "presented",
    "proposed",
    "propose",
}

CITATION_MODE = "citation_short_answer"
GROUNDED_SPAN_MODE = "grounded_spans"
CITATION_CALL_TOKENS = 6144
CITATION_EPISODE_TOKENS = 12288
CITATION_ROLLOUT_TOTAL_TOKENS = 200_000


def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def answer_key(value):
    if not isinstance(value, str):
        return None
    text = " ".join(unicodedata.normalize("NFKC", value).casefold().split()).strip()
    number = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d{1,3})?)\s*(%?)", text)
    if number:
        return (Decimal(number[1]), number[2])
    return text.removesuffix(".") or None


def uses_research_sections(task):
    return task["domain"] == "research" and task.get("metadata", {}).get("reward_mode") in (
        CITATION_MODE,
        GROUNDED_SPAN_MODE,
    )


def normalized_span(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("−", "-")
    text = " ".join(text.split()).strip(" \"'“”").rstrip(" .,:;!?")
    text = re.sub(r"(?<!\w)\d{1,3}(?:,\d{3})+(?!\d)", lambda m: m[0].replace(",", ""), text)
    return re.sub(r"^(?:the|a|an) ", "", text)


def matches_spans(spans, gold):
    """Match the ordered reference content, allowing surface and list separator variation."""
    if not spans:
        return False
    prediction = [normalized_span(span) for span in spans]
    expected = [normalized_span(span) for span in gold]
    if not all(prediction) or not all(expected):
        return False
    if tuple(map(answer_key, prediction)) == tuple(map(answer_key, expected)):
        return True
    if len(expected) < 2:
        return False
    separator = r"(?:\s*[,;]\s*(?:and\s+)?|\s+and\s+|\s+)"
    chunks = [r"(?:(?:a|an|the) )?" + re.escape(span) for span in expected]
    return re.fullmatch(separator.join(chunks), "; ".join(prediction)) is not None


def score(task, final_answer, section_reads=()):
    """Grade a submitted answer and, where required, the observed evidence reads."""
    private = task["private"]
    mode = task.get("metadata", {}).get("reward_mode")
    if mode == GROUNDED_SPAN_MODE:
        if not isinstance(final_answer, list) or not all(isinstance(span, str) for span in final_answer):
            return 0.0
        reads = {tuple(pair) for pair in section_reads}
        return float(any(
            reference["evidence_sections"]
            and {tuple(pair) for pair in reference["evidence_sections"]} <= reads
            and matches_spans(final_answer, reference["spans"])
            for reference in private["span_references"]
        ))
    expected = private["gold_answer"]
    prediction = answer_key(final_answer)
    if mode != CITATION_MODE:
        return float(prediction is not None and prediction == answer_key(expected))
    accepted = {answer_key(answer) for answer in [expected, *private.get("answer_aliases", [])]}
    if prediction is None or prediction not in accepted:
        return 0.0
    reads = {tuple(pair) for pair in section_reads}
    required = private["citation_fixture"]["evidence_sections"]
    return float(
        bool(required)
        and all(any((paper, section) in reads for section in sections) for paper, sections in required.items())
    )


class CitationSearch:
    """Search a frozen question's corpus and record the excerpts delivered to the policy."""

    def __init__(self, fixture):
        self.papers = fixture["papers"]
        self.section_reads = []
        self.terms = {}
        self.frequency = Counter()
        for paper_id, paper in self.papers.items():
            title = Counter(words(paper["title"]))
            abstract = Counter(words(paper["abstract"]))
            self.terms[paper_id] = (title, abstract)
            self.frequency.update(set(title) | set(abstract))

    def search(self, query):
        terms = set(words(query[:4096])) - STOP
        ranked = []
        for paper_id, (title, abstract) in self.terms.items():
            weight = sum(
                (3 * min(title[term], 2) + min(abstract[term], 2)) / self.frequency[term]
                for term in sorted(terms)
                if self.frequency[term]
            )
            if weight:
                ranked.append((-weight, paper_id))
        return [self.info(paper_id) for _, paper_id in sorted(ranked)[:5]]

    def info(self, paper_id):
        paper = self.papers.get(paper_id)
        if paper is None:
            return {"error": "Unknown paper ID."}
        return {"paper_id": paper_id, "title": paper["title"]}

    def references(self, paper_id):
        paper = self.papers.get(paper_id)
        if paper is None:
            return {"error": "Unknown paper ID."}
        return [self.info(ref) for ref in paper["references"] if ref in self.papers]

    def sections(self, paper_id):
        paper = self.papers.get(paper_id)
        if paper is None:
            return {"error": "Unknown paper ID."}
        return list(paper["sections"])

    def read_section(self, paper_id, section):
        paper = self.papers.get(paper_id)
        if paper is None or section not in paper["sections"]:
            return {"error": "Unknown paper ID or section name. Use list_sections for available sections."}
        self.section_reads.append((paper_id, section))
        return {"paper_id": paper_id, "section": section, "text": paper["sections"][section]}


class PaperSearch:
    """One read-only connection per worker. The index stores only public paper text."""

    def __init__(self, path):
        uri = Path(path).resolve().as_uri() + "?mode=ro&immutable=1"
        self.db = sqlite3.connect(uri, uri=True)

    def close(self):
        self.db.close()

    def ranked(self, query, k=5):
        if not isinstance(query, str):
            return []
        tokens = list(dict.fromkeys(t for t in words(query[:4096]) if t not in STOP and len(t) > 1))[:64]
        if not tokens:
            return []
        expression = " OR ".join(f'"{t}"' for t in tokens)
        return self.db.execute(
            "SELECT paper_id,title,bm25(papers,0,2,1) AS cost FROM papers "
            "WHERE papers MATCH ? ORDER BY cost,paper_id LIMIT ?",
            (expression, max(1, min(20, int(k)))),
        ).fetchall()

    def search(self, query, k=5):
        return [{"paper_id": pid, "title": title} for pid, title, _ in self.ranked(query, k)]

    def read(self, paper_id):
        row = self.db.execute(
            "SELECT title,abstract FROM papers WHERE rowid=(SELECT id FROM ids WHERE paper_id=?)",
            (paper_id,),
        ).fetchone()
        if row is None:
            return {"error": "Unknown paper ID."}
        return {"paper_id": paper_id, "title": row[0], "abstract": row[1]}
