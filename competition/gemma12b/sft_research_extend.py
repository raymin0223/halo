"""Append 480 disjoint research demonstrations to the byte-exact frozen 800-row prefix."""

# ruff: noqa: T201
import hashlib
import io
import json
import os
import re
import struct
import tempfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipExtFile

import pyarrow.parquet as pq
import sft_research_rows as base
from PIL import Image

FROZEN = base.PHASE / "sft-main-parts/research.jsonl"
FROZEN_SHA = "905ebce8f9075560ee90bb8808933bae9cb2aee9673937ad95028651df0e6a45"
DEST = base.PHASE / "sft-6400-parts"
EXTRA = {"openseeker": 150, "openresearcher": 120, "simpledeepsearcher": 90, "spiqa": 120}
# Omit examples eliciting procedural hazardous or offensive content from the additional training set.
RESTRICTED = re.compile(
    r"\b(?:oxidizers?|detonat\w*|explosives?|bioweapons?|weaponiz\w*|malware|shellcode|"
    r"propellants?|nerve agents?|mass destruction|improvised weapon|zero.day exploit|"
    r"ransomware|payload injection|gain.of.function|primer design)\b",
    re.I,
)


def reserve_frozen(rows):
    reserved = base.Reservations()
    pilot_ids = {
        r["source_id"] for r in base.json_rows(base.PHASE / "sft-provenance.jsonl") if r["source"] == "seeker"
    }
    for item in json.loads((base.PRIVATE / "sources/seeker/0.8k_train_data.json").read_text()):
        if str(item["id"]) in pilot_ids:
            reserved.add(item["question"])
    # Recover original question text; a source model's user message may add generation instructions.
    gold = pq.read_table(base.asset("ores-gold.parquet"), columns=["query_id", "query"]).to_pylist()
    questions = {ref["query_id"]: ref["query"] for ref in gold}
    for r in rows:
        if r["source"] == "openresearcher":
            q = questions[r["evidence"]["qid"]]
        else:
            q = next(m["content"] for m in r["messages"] if m["role"] == "user")
        reserved.add(q)
        if r["source"] == "spiqa":
            reserved.papers.add(r["group"])
        elif base.digest(base.normalize(q)) != r["group"]:
            raise ValueError(f"Frozen question does not match its group for {r['source']}/{r['id']}.")
    return reserved


def text_examples(source, reserved):
    candidates = []
    for question, row in base.text_pool(source):
        if RESTRICTED.search(question):
            continue
        if source == "simpledeepsearcher":
            band = sum(m["role"] == "tool" for m in row["messages"]) < 2
        else:
            band = sum(len(m["content"]) + len(m.get("reasoning", "")) for m in row["messages"]) // 40000
        candidates.append(((band, base.stable_rank(row["group"])), question, row))
    chosen = []
    for _, question, row in sorted(candidates, key=lambda item: item[0]):
        if not reserved.matches(question):
            reserved.add(question)
            chosen.append(row)
            if len(chosen) == EXTRA[source]:
                break
    return chosen


def verified_png(args):
    name, info = args
    if Path(name).name != name:
        raise ValueError(f"Unexpected figure path {name}.")
    destination = DEST / "research-spiqa-images" / name
    if destination.is_file():
        payload = destination.read_bytes()
    else:
        start = info.header_offset
        raw = base.file_range(start, min(base.ZIP_BYTES - 1, start + 30 + 131070 + info.compress_size))
        if raw[:4] != b"PK\x03\x04":
            raise ValueError(f"Invalid ZIP local header for {name}.")
        name_len, extra_len = struct.unpack_from("<HH", raw, 26)
        if raw[30 : 30 + name_len].decode("utf-8") != info.filename:
            raise ValueError(f"ZIP member name mismatch for {name}.")
        offset = 30 + name_len + extra_len
        with ZipExtFile(io.BytesIO(raw[offset : offset + info.compress_size]), "r", info) as member:
            payload = member.read()

    if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
        raise ValueError(f"SPIQA member checksum mismatch for {name}.")
    with Image.open(io.BytesIO(payload)) as image:
        if image.format != "PNG":
            raise ValueError(f"Unexpected file type for {name}.")
        image.load()
    if not destination.is_file():
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as f:
            f.write(payload)
        os.replace(f.name, destination)
    return str(destination), hashlib.sha256(payload).hexdigest()


def image_examples(reserved):
    papers = json.loads(base.asset("SPIQA_train.json").read_text())
    archive = base.figure_index()
    counts = Counter()
    chosen, members = [], []
    for paper_id in sorted(papers, key=base.stable_rank):
        parent = base.arxiv_base(paper_id)
        if parent in reserved.papers:
            continue
        paper = papers[paper_id]
        for idx in sorted(range(len(paper["qa"])), key=lambda i: base.stable_rank(f"{paper_id}/{i}")):
            qa = paper["qa"][idx]
            name, q, answer = qa["reference"], qa["question"], qa["answer"]
            if name not in archive or not answer.strip() or RESTRICTED.search(q) or reserved.matches(q):
                continue
            fig = paper["all_figures"][name]
            kind = fig["content_type"]
            if kind not in ("table", "figure") or counts[kind] == EXTRA["spiqa"] // 2:
                continue
            if base.normalize(answer) in base.normalize(fig["caption"]):
                continue
            proof = {"source": "SPIQA_train.qa.answer", "paper_id": paper_id, "figure": name, "content_type": kind}
            messages = [base.message("user", q), base.message("assistant", answer)]
            row = base.row("spiqa", f"{paper_id}/{idx}", q, messages, proof)
            row["group"] = parent
            chosen.append(row)
            members.append((name, archive[name]))
            counts[kind] += 1
            reserved.add(q)
            reserved.papers.add(parent)
            break
        if len(chosen) == EXTRA["spiqa"]:
            break
    (DEST / "research-spiqa-images").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        for item, (path, sha) in zip(chosen, pool.map(verified_png, members), strict=True):
            item["image_path"] = path
            item["evidence"]["image_sha256"] = sha
    return chosen


def main():
    prefix = FROZEN.read_bytes()
    if hashlib.sha256(prefix).hexdigest() != FROZEN_SHA or not prefix.endswith(b"\n"):
        raise ValueError("The frozen research prefix changed.")
    frozen = [json.loads(line) for line in prefix.splitlines()]
    reserved = reserve_frozen(frozen)
    added = []
    for source, n in EXTRA.items():
        batch = image_examples(reserved) if source == "spiqa" else text_examples(source, reserved)
        if len(batch) != n or any(r["revision"] != base.REVS[source][1] for r in batch):
            raise ValueError(f"Invalid {source} selection.")
        added.extend(batch)
        print(f"Selected {len(batch)} additional {source} records.", flush=True)
    combined = [*frozen, *added]
    if len({(r["source"], r["id"]) for r in combined}) != 1280 or len({r["group"] for r in combined}) != 1280:
        raise ValueError("A source ID or parent group is repeated.")
    output = DEST / "research.jsonl"
    with tempfile.NamedTemporaryFile(dir=DEST, delete=False) as f:
        f.write(prefix)
        for r in added:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
    os.replace(f.name, output)
    print(f"{output}: {hashlib.sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
