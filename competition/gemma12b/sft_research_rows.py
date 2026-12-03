"""Select complete search demonstrations and SPIQA figures for the common SFT."""

# ruff: noqa: T201
import binascii
import hashlib
import io
import json
import re
import shutil
import struct
import tempfile
import unicodedata
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / "private_record"
PHASE = PRIVATE / "phase1"
CACHE = PRIVATE / "sources/research-sft"
REVS = {
    "openseeker": ("PolarSeeker/OpenSeeker-v1-Data", "5970e581dc1548f37d846a1955cb8b651d2b657e"),
    "openresearcher": ("OpenResearcher/OpenResearcher-Dataset", "1edca18c5d7c9c105762da4f3c5c2b83855b3c6e"),
    "simpledeepsearcher": ("RUC-AIBOX/0.8k-data-SimpleDeepSearcher", "2f3b900a078201a6ba0e2e96debeff1a7947189f"),
    "spiqa": ("google/spiqa", "1774b71511f029b82089a069d75328f25fbf0705"),
}
REVS["openresearcher_gold"] = (
    "OpenResearcher/OpenResearcher-Corpus-Gold-Doc",
    "2553b57dad00254390ae04b91cd7ffc320da65dd",
)
ASSETS = {
    "ores-gold.parquet": (
        "openresearcher_gold",
        "data/train-00000-of-00001.parquet",
        "bbda67d15ea5e1f79b63cf0e0740a91a8dca4c36871f4befe6049445ffda2306",
    ),
    "oseek-full.jsonl": (
        "openseeker",
        "openseeker_v1_data.jsonl",
        "7cc9aaabdaea00a3d410952c1ad978191440871e2424c86498723f8dc1e5d3f7",
    ),
    "ores-0.parquet": (
        "openresearcher",
        "seed_42/train-00000-of-00003.parquet",
        "0509ab0dcccaa07fe1c1a60f729fc65754cc1f5c8b7927dc21c7a4b96377605e",
    ),
    "ores-1.parquet": (
        "openresearcher",
        "seed_42/train-00001-of-00003.parquet",
        "54daadae077e6b25fdca215856777624a844e3946bc090c36f66e89593d4aa0d",
    ),
    "SPIQA_train.json": (
        "spiqa",
        "train_val/SPIQA_train.json",
        "881a4643ec23c0eefd11daa640555c19244b8d25f1a6c7409f74c94c2d37cb3a",
    ),
}
ZIP_FILE = "train_val/SPIQA_train_val_Images.zip"
ZIP_BYTES = 32023842111
# Prefer a variety of complete, moderate-length traces for the first mixed run.
QUOTAS = {"openseeker": 250, "openresearcher": 200, "simpledeepsearcher": 150, "spiqa": 200}


def session():
    s = requests.Session()
    retry = Retry(total=5, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def url(source, path):
    repo, rev = REVS[source]
    return f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"


def asset(name):
    source, remote, digest = ASSETS[name]
    path = CACHE / name
    if not path.exists():
        with session() as s, s.get(url(source, remote), stream=True, timeout=(15, 180)) as response:
            response.raise_for_status()
            with path.with_suffix(".partial").open("wb") as f:
                shutil.copyfileobj(response.raw, f)
        path.with_suffix(".partial").replace(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Source digest mismatch: {name}")
    return path


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def normalize(value):
    return re.sub(r"\W+", " ", unicodedata.normalize("NFKC", value).casefold()).strip()


def stable_rank(key):
    return digest("42/" + key)


def lower_shingles(text):
    tokens = text.split()
    return frozenset(" ".join(tokens[i : i + 5]) for i in range(len(tokens) - 4))


class Reservations:
    """Reject exact text and five-word shingle Jaccard >= 0.8 against reservations and selected questions."""

    def __init__(self):
        self.keys = set()
        self.grams = []
        self.index = defaultdict(list)
        self.papers = set()
        ids = set()
        for split in ("compare", "blind_final"):
            panel = json.loads((PHASE / f"agent-panels/{split}.json").read_text())
            ids.update(r["id"] for r in panel["research"])
        for row in json_rows(PRIVATE / "sources/agenthop/qa/full.jsonl"):
            if row["id"] in ids:
                self.add(row["question"])
                ids.remove(row["id"])
                arxiv_ids = [row["seed_arxiv_id"], *row["gold_arxiv_ids"], *row["bridge_arxiv_ids"]]
                self.papers.update(arxiv_base(i) for i in arxiv_ids if i)
        if ids:
            raise ValueError("Missing reserved AgentHop questions.")
        for path in sorted((PHASE / "panels").glob("*.jsonl")):
            for row in json_rows(path):
                self.add(row["prompt"])
        # Also compare the bare problem stems before the panel adds options or output instructions.
        for dataset, split, field in (
            ("mmlu", "test", "question"),
            ("mmlu", "validation", "question"),
            ("aime", "train", "problem"),
        ):
            path = PRIVATE / f"sources/{dataset}/data/{split}-00000-of-00001.parquet"
            for question in pq.read_table(path, columns=[field])[field].to_pylist():
                self.add(question)
        reservation = PRIVATE / "sources/research-overlap"
        hotpot = sorted(reservation.glob("train*.parquet"))
        if len(hotpot) != 2:
            raise FileNotFoundError("The two pinned HotpotQA fullwiki train shards are required.")
        for path in hotpot:
            for text in pq.read_table(path, columns=["question"])["question"].to_pylist():
                self.add(text)
        for path in ("train_human.json", "train_augmented.json"):
            for item in json.loads((reservation / path).read_text()):
                self.add(item["query"])

    def add(self, text):
        key = normalize(text)
        if key in self.keys:
            return
        self.keys.add(key)
        shingles = lower_shingles(key)
        index = len(self.grams)
        self.grams.append(shingles)
        for g in shingles:
            self.index[g].append(index)

    def matches(self, text):
        key = normalize(text)
        if key in self.keys:
            return True
        grams = lower_shingles(key)
        overlaps = Counter(i for gram in grams for i in self.index.get(gram, ()))
        return any(5 * count >= 4 * (len(grams) + len(self.grams[i]) - count) for i, count in overlaps.items())


def arxiv_base(value):
    return re.sub(r"v\d+$", "", value.casefold().removeprefix("arxiv:"))


def json_rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def message(role, text, **extras):
    return {"role": role, "content": text, **extras}


def tool(schema):
    return {"type": "function", "function": schema}


def action(name, args, reasoning):
    if not isinstance(args, dict) or not reasoning:
        raise ValueError("Malformed reasoning/action.")
    return message("assistant", "", reasoning=reasoning, tool_calls=[tool({"name": name, "arguments": args})])


def row(source, item_id, question, messages, evidence, **extras):
    if not question or not messages[-1]["content"] or messages[-1]["role"] != "assistant":
        raise ValueError("Missing final answer")
    return {
        "source": source,
        "id": str(item_id),
        "group": digest(normalize(question)),
        "revision": REVS[source][1],
        "messages": messages,
        "evidence": evidence,
        **extras,
    }


def parse_open_seeker(item, index):
    q, trace = item["question"], item["trajectory"]
    if item["trajectory correctness"] != "Correct" or len(trace) < 7 or trace[1]["content"].strip() != q.strip():
        return
    if re.search(r"[\u3400-\u9fff]", q) or [m["role"] for m in trace[:2]] != ["system", "user"]:
        return
    system, _, specs = trace[0]["content"].rpartition("<tools>")
    tools = [tool(json.loads(line)) for line in specs.split("</tools>")[0].strip().splitlines()]
    messages = [message("system", system.split("# Tools")[0].strip()), message("user", q)]
    for pos in range(2, len(trace), 2):
        msg = trace[pos]
        think = re.fullmatch(r"\s*<think>(.*?)</think>\s*(.*?)\s*", msg["content"], re.S)
        if msg["role"] != "assistant" or not think:
            return
        reasoning, output = (part.strip() for part in think.groups())
        if pos == len(trace) - 1:
            final = re.fullmatch(r"<answer>(.*?)</answer>", output, re.S)
            if not final:
                return
            messages.append(message("assistant", final[1].strip(), reasoning=reasoning))
            break
        call = re.fullmatch(r"<tool_calls_begin>\s*<tool_call>(.*?)</tool_call>\s*</tool_calls_end>", output, re.S)
        reply = re.fullmatch(r"\s*<tool_response>(.*?)</tool_response>\s*", trace[pos + 1]["content"], re.S)
        if not call or not reply or trace[pos + 1]["role"] != "user":
            return
        fn = json.loads(call[1])
        if fn["name"] not in {t["function"]["name"] for t in tools}:
            return
        messages.extend([action(fn["name"], fn["arguments"], reasoning), message("tool", reply[1], name=fn["name"])])
    return row("openseeker", index, q, messages, {"author_trajectory_correctness": "Correct"}, tools=tools)


def string_answer(value):
    value = unicodedata.normalize("NFKC", value).casefold().strip()
    value = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", value)
    value = re.sub(r"【[\d†Ll–—\-\s]+】", "", value)
    return " ".join(value.strip(" \t\r\n.*`$").split())


def drop_null(value):
    if isinstance(value, dict):
        return {k: drop_null(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [drop_null(v) for v in value]
    return value


def content(msg):
    if not all(p.get("type") == "text" and isinstance(p.get("text"), str) for p in msg["content"]):
        raise ValueError("Expected text-only Harmony message.")
    return "\n".join(p["text"] for p in msg["content"])


def parse_open_researcher(item, gold):
    q, trace = item["question"], item["messages"]
    reference = gold.get(item["qid"])
    if not reference or normalize(q) != normalize(reference["query"]) or item["answer"] != reference["answer"]:
        return
    if item["status"] != "success" or item["error"] or trace[-1]["channel"] != "final":
        return
    final = content(trace[-1])
    target = re.search(r"^\s*\**Exact Answer\**\s*:\s*(.*?)\s*^\s*\**Confidence\**\s*:", final, re.I | re.S | re.M)
    if not target or not string_answer(target[1]) or string_answer(target[1]) != string_answer(item["answer"]):
        return
    if "A Excel file" in q or re.search(r"\.(xlsx|csv|pdf)\s+file is associated|/home/[^\s]+/", q, re.I):
        return
    browser = trace[0]["content"][0]["tools"]["browser"]
    if [m["role"] for m in trace[:3]] != ["system", "developer", "user"]:
        return
    tools = [tool(drop_null(fn)) for fn in browser["tools"]]
    messages = [
        message("system", content(trace[1]) + "\n\n" + browser["description"]),
        message("user", content(trace[2])),
    ]
    # Only complete alternating model calls with unambiguous reasoning, action and observation.
    # Resampling malformed Harmony output or deleting fragments would change the teacher trajectory.
    for i in range(3, len(trace)):
        m = trace[i]
        if m["role"] != "assistant" or m["recipient"] or m["channel"] != "analysis":
            continue
        if i + 1 >= len(trace):
            return
        result = trace[i + 1]
        reasoning = content(m)
        if result["channel"] == "final" and i + 1 == len(trace) - 1:
            messages.append(message("assistant", final, reasoning=reasoning))
        elif (
            result["role"] == "assistant"
            and result.get("recipient") in {"browser.open", "browser.search", "browser.find"}
            and i + 2 < len(trace)
            and trace[i + 2]["role"] == "tool"
            and trace[i + 2]["name"] == result["recipient"]
        ):
            name = result["recipient"].split(".")[1]
            messages.extend(
                [
                    action(name, json.loads(content(result)), reasoning),
                    message("tool", content(trace[i + 2]), name=name),
                ]
            )
        else:
            return
    calls = sum("tool_calls" in m for m in messages)
    if calls < 2 or len(trace) != 3 + calls * 3 + 2 or messages[-1]["role"] != "assistant":
        return
    qid = item["qid"]
    evidence = {
        "verifier": "exact_answer_field_equals_separately_supplied_miroverse_reference",
        "reference_dataset": REVS["openresearcher_gold"][0],
        "reference_revision": REVS["openresearcher_gold"][1],
        "reference_answer": reference["answer"],
        "matched_answer": target[1].strip(),
        "qid": qid,
        "source_config": "seed_42",
    }
    return row("openresearcher", f"seed_42/{qid}", q, messages, evidence, tools=tools)


def simple_rows():
    source = PRIVATE / "sources/seeker/0.8k_train_data.json"
    with source.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "638dac3e6cb9012d1d4498795195da16f89cefa0bbb42f554c606b2d872d659d"
        ):
            raise ValueError("Unexpected SimpleDeepSearcher input.")
    schema = tool(
        {
            "name": "search",
            "description": "Search the web and summarize relevant evidence.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        }
    )
    for item in json.loads(source.read_text()):
        metric, q = item["metric"], item["question"]
        if not metric["is_valid_answer"] or metric["em"] != 1:
            continue
        messages = [
            message("system", "Research the question using search. Give the final answer in \\boxed{}."),
            message("user", q),
        ]
        generated = item["output"]
        if [list(t) for t in generated] != [["gen"], ["search_query"], ["doc"], ["doc_gen"]] * (
            len(generated) // 4
        ) + [["gen"]]:
            continue
        for i in range(0, len(generated) - 1, 4):
            text = generated[i]["gen"]
            match = re.fullmatch(r"(.*?)<\|begin_search_query\|>(.*?)<\|end_search_query\|>\s*", text, re.S)
            summary = re.fullmatch(
                r"\s*<\|begin_search_result\|>(.*?)<\|end_search_result\|>\s*", generated[i + 3]["doc_gen"], re.S
            )
            if not match or not summary or match[2].strip() != generated[i + 1]["search_query"].strip():
                break
            messages.extend(
                [
                    action("search", {"query": match[2].strip()}, match[1].strip().removeprefix("<think>").strip()),
                    message("tool", summary[1].strip(), name="search"),
                ]
            )
        else:
            last = generated[-1]["gen"].split("</think>")
            if len(last) == 2 and last[1].strip() and len(messages) >= 4:
                messages.append(
                    message("assistant", last[1].strip(), reasoning=last[0].strip().removeprefix("<think>").strip())
                )
                yield (
                    q,
                    row(
                        "simpledeepsearcher",
                        item["id"],
                        q,
                        messages,
                        {"author_valid_answer": True, "author_em": 1, "observation": "released_doc_gen_summary"},
                        tools=[schema],
                    ),
                )


def text_pool(source):
    if source == "simpledeepsearcher":
        yield from simple_rows()
        return
    if source == "openseeker":
        with asset("oseek-full.jsonl").open("rb") as f:
            for index, line in enumerate(f):
                if len(line) > 125_000:
                    continue
                item = json.loads(line)
                try:
                    result = parse_open_seeker(item, index)
                except (KeyError, ValueError, IndexError):
                    continue
                if result:
                    yield item["question"], result
        return
    refs = pq.read_table(asset("ores-gold.parquet"), columns=["query_id", "query", "answer"])
    gold = {ref["query_id"]: ref for ref in refs.to_pylist()}
    for name in ("ores-0.parquet", "ores-1.parquet"):
        for batch in pq.ParquetFile(asset(name)).iter_batches(batch_size=12):
            for item in batch.to_pylist():
                if len(item["messages"]) > 86:
                    continue
                try:
                    result = parse_open_researcher(item, gold)
                except (KeyError, ValueError, IndexError):
                    continue
                if result:
                    yield item["question"], result


def file_range(start, end):
    headers = {"Range": f"bytes={start}-{end}"}
    with (
        session() as s,
        s.get(
            url("spiqa", ZIP_FILE),
            params={"byte_range": f"{start}-{end}"},
            headers=headers,
            stream=True,
            timeout=(15, 120),
        ) as response,
    ):
        response.raise_for_status()
        if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{ZIP_BYTES}":
            raise ValueError("Archive server did not honor the requested byte range.")
        data = response.content
    if len(data) != end - start + 1:
        raise ValueError("Incomplete archive range")
    return data


def figure_index():
    # The pinned ZIP64 central directory is 39.5 MiB. Sparse padding preserves absolute member offsets.
    tail = CACHE / "spiqa-zip64-tail"
    span = 48 * 1024 * 1024
    if not tail.exists():
        tail.write_bytes(file_range(ZIP_BYTES - span, ZIP_BYTES - 1))
    with tempfile.TemporaryFile() as partial:
        partial.seek(ZIP_BYTES - span)
        partial.write(tail.read_bytes())
        with zipfile.ZipFile(partial) as archive:
            names = {}
            for info in archive.infolist():
                if info.filename.endswith(".png") and "/._" not in info.filename:
                    filename = Path(info.filename).name
                    if filename in names:
                        raise ValueError(f"Ambiguous SPIQA member {filename}")
                    names[filename] = info
    return names


def fetch_image(args):
    filename, info = args
    path = CACHE / "spiqa-images" / filename
    if not path.exists():
        # ZIP local extra data and filename sizes are unsigned shorts. The additional bytes
        # cover both fields even for an entry whose central and local extras differ.
        start = info.header_offset
        data = file_range(start, min(ZIP_BYTES - 1, start + 30 + 2 * 65535 + info.compress_size))
        if data[:4] != b"PK\x03\x04":
            raise ValueError("ZIP local header missing.")
        name_len, extra_len = struct.unpack_from("<HH", data, 26)
        if data[30 : 30 + name_len].decode("utf-8") != info.filename:
            raise ValueError("ZIP filename differs from selected figure.")
        offset = 30 + name_len + extra_len
        payload = data[offset : offset + info.compress_size]
        if info.compress_type == zipfile.ZIP_DEFLATED:
            payload = zlib.decompress(payload, -15)
        elif info.compress_type != zipfile.ZIP_STORED:
            raise ValueError("Unsupported ZIP compression")
    else:
        payload = path.read_bytes()
    if len(payload) != info.file_size or binascii.crc32(payload) != info.CRC:
        raise ValueError("SPIQA member integrity check failed.")
    with Image.open(io.BytesIO(payload)) as image:
        if image.format != "PNG":
            raise ValueError("Expected a PNG figure")
        image.verify()
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def spiqa_rows(blocked):
    papers = json.loads(asset("SPIQA_train.json").read_text())
    entries = figure_index()
    selected, members = [], []
    # Equal numbers of actual tables and other figures; at most one source question per paper.
    types = Counter()
    for paper_id in sorted(papers, key=stable_rank):
        if arxiv_base(paper_id) in blocked.papers:
            continue
        paper = papers[paper_id]
        for idx in sorted(range(len(paper["qa"])), key=lambda i: stable_rank(f"{paper_id}/{i}")):
            qa = paper["qa"][idx]
            if not qa["reference"] or qa["reference"] not in entries or not qa["answer"].strip():
                continue
            filename = qa["reference"]
            figure = paper["all_figures"][filename]
            typ, question = figure["content_type"], qa["question"]
            if typ not in {"table", "figure"} or types[typ] >= 100 or blocked.matches(question):
                continue
            # An answer copied verbatim from the caption supplies a weak visual learning signal.
            if normalize(qa["answer"]) in normalize(figure["caption"]):
                continue
            messages = [message("user", question), message("assistant", qa["answer"])]
            evidence = {
                "source": "SPIQA_train.qa.answer",
                "paper_id": paper_id,
                "figure": filename,
                "content_type": typ,
            }
            result = row(
                "spiqa",
                f"{paper_id}/{idx}",
                question,
                messages,
                evidence,
                image_path=str(CACHE / "spiqa-images" / filename),
            )
            result["group"] = arxiv_base(paper_id)
            selected.append(result)
            members.append((filename, entries[filename]))
            blocked.add(question)
            blocked.papers.add(arxiv_base(paper_id))
            types[typ] += 1
            break
        if len(selected) == QUOTAS["spiqa"]:
            break
    with ThreadPoolExecutor(max_workers=10) as pool:
        for result, image_hash in zip(selected, pool.map(fetch_image, members), strict=True):
            result["evidence"]["image_sha256"] = image_hash
    return selected


def select_text(source, blocked):
    # Prefer intact shorter examples, retaining deterministic variation within length bands.
    candidates = []
    for question, entry in text_pool(source):
        size = sum(len(m["content"]) + len(m.get("reasoning", "")) for m in entry["messages"])
        if source == "simpledeepsearcher":
            priority = (sum(m["role"] == "tool" for m in entry["messages"]) < 2, stable_rank(entry["group"]))
        else:
            priority = (size // 40_000, stable_rank(entry["group"]))
        candidates.append((priority, question, entry))
    selected = []
    for _, question, entry in sorted(candidates, key=lambda candidate: candidate[0]):
        if re.search(
            r"\b(?:oxidizers?|detonat\w*|explosives?|bioweapons?|weaponiz\w*|malware|shellcode)\b", question, re.I
        ):
            continue
        if not blocked.matches(question):
            selected.append(entry)
            blocked.add(question)
        if len(selected) == QUOTAS[source]:
            break
    print(f"{source}: {len(selected)}/{len(candidates)}", flush=True)
    return selected


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    blocked = Reservations()
    # The former pilot held-out questions and the former pilot SFT questions are both excluded.
    pilot_ids = {r["source_id"] for r in json_rows(PHASE / "sft-provenance.jsonl") if r["source"] == "seeker"}
    simple_file = PRIVATE / "sources/seeker/0.8k_train_data.json"
    for item in json.loads(simple_file.read_text()):
        if str(item["id"]) in pilot_ids:
            blocked.add(item["question"])
    selected = []
    for source in QUOTAS:
        rows = spiqa_rows(blocked) if source == "spiqa" else select_text(source, blocked)
        if len(rows) != QUOTAS[source]:
            raise ValueError(f"{source}: found {len(rows)}, expected {QUOTAS[source]}.")
        selected.extend(rows)
    if len({(r["source"], r["id"]) for r in selected}) != len(selected):
        raise ValueError("Duplicate source row IDs.")
    directory = PHASE / "sft-main-parts"
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "research.jsonl"
    with output.with_suffix(".partial").open("w") as f:
        for item in selected:
            f.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    output.with_suffix(".partial").replace(output)
    print(f"Saved {len(selected)} rows to {output}", flush=True)


if __name__ == "__main__":
    main()
