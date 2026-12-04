"""Offline research tools. Send only the prompt and tool outputs to the policy.

Paper IDs are Semantic Scholar paper IDs. Final answers are the contents of the
last submitted answer, after the serving adapter has parsed the actor message.
The QA reward uses an extractive exact match on a verified subset; the upstream
SimScholar QA implementation uses a model judge instead.
"""

import re
import sqlite3
import unicodedata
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


def score(task, final_answer):
    """Binary terminal reward. Empty, wrong, or multiple answers earn zero."""
    expected = task["private"]["gold_answer"]
    prediction = answer_key(final_answer)
    return float(prediction is not None and prediction == answer_key(expected))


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
