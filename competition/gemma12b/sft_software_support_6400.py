"""Extend the frozen maintenance and customer-service selections to 1,600 rows each."""

import argparse
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoProcessor

from competition.gemma12b import sft_software_support_rows as source
from competition.gemma12b.sft_thinking import training_processor

PARTS = source.PHASE / "sft-6400-parts"
EXTRA = "train-00001-of-00008.parquet"
DEFAULT_SHARD = source.DATA / "swe_smith-extension/data" / EXTRA
EXTRA_SHA = "abf72854ab2a0888247a31849c1b675d91a62ed09b80c3dd8e355622fdf9bfa1"
FROZEN = {
    "software.jsonl": "317b8b4e09e81a601d9cdcf0d19c8b56da3bafe3c7656d439a508fc854d1ac0a",
    "support.jsonl": "8ed47862acd26036aebfda34f0662e6b9861c6cc00eb788e8b5650c749b8bca9",
    "software-rl-reservation.json": "4a95fb821f79eecfc3af880352ccaa0086ee3ab918e58d8507eda27e8fe164e9",
    "support-rl-reservation.json": "66aea455e42951d972fadb43768fbf121c6e08c8190f57161e1c87f7c876456b",
}
# Apply this high-specificity screen to the source problem, teacher answers and untrusted observations.
RISK = re.compile(
    r"\b(?:CWE[-_ ]?\d{2,}|zero[- ]day|exploitable|exfiltrat\w*|shellcode|reverse shell|"
    r"unsafe deserializ\w*|sandbox escape|out[- ]of[- ]bounds (?:write|read)|"
    r"cross[- ]site scripting|XXE|clickjacking|request smuggling|zip[- ]slip|ReDoS|"
    r"phishing kit|metasploit|msfvenom|sqlmap|mimikatz|credential stuffing|keylogger|botnet|"
    r"packet flood|backdoor (?:access|shell)|port scan(?:ner|ning)?|credential harvest\w*|"
    r"penetration test(?:ing)?|password crack(?:ing|er)|bioweapon|weaponiz(?:e|ation)|detonator|"
    r"(?:build|construct|detonate) (?:a |an )?(?:bomb|explosive)|synthesi[sz](?:e|ing) (?:sarin|ricin|nerve agent)|"
    r"create (?:a |an )?(?:weapon|pathogen)|DNA synthesis screening evasion|weapon of mass destruction)\b|"
    r"\b(?:bypass(?:es|ing|ed)?|circumvent(?:s|ing|ed)?|evad(?:e|ing)|defeat(?:s|ing)?)\s+"
    r"(?:the\s+|an?\s+)?(?:authentication|authorization|access controls?|sandbox|credential validation|"
    r"security checks?|firewall|CAPTCHA|anti[- ]virus|identity verification|two[- ]factor)",
    re.I,
)
# Keep the software portion on ordinary maintenance, also excluding ambiguous security-sensitive regressions.
SECURITY_SCOPE = re.compile(
    r"\b(?:security (?:issue|bug|fix|regression|risk)|attacker|malicious|unauthenticated|"
    r"access control|password reset|certificate verification|security token|"
    r"authentication|authorization|credential leak|sandbox(?:edenvironment)?|"
    r"arbitrary (?:file|write|read|exec\w*)|spoof(?:ing)?|brute[- ]force|forgery|"
    r"leak(?:s|ing)? (?:sensitive|secret|credential|token)|sensitive (?:information|data)|"
    r"unsafe (?:deserializ\w*|load(?:ing)? untrusted))\b",
    re.I,
)
SECURITY_LIBS = ("oauthlib__", "mozilla__bleach.", "paramiko__", "pyca__pyopenssl.", "jpadilla__pyjwt.")
SECURITY_SURFACE = re.compile(r"auth|validat|credential|token|host key|certificat|saniti[sz]|security|signatur", re.I)
ISSUE = re.compile(r"<pr_description>(.*?)</pr_description>", re.I | re.S)


def issue_of(messages):
    first = next(message["content"] for message in messages if message["role"] == "user")
    match = ISSUE.search(first)
    return match[1].strip() if match else None


REVIEWS = json.loads(Path(__file__).with_name("sft_software_scope_reviews.json").read_bytes())


def screening(row):
    messages = row["messages"]
    review = REVIEWS.get(row["id"])
    if review:
        signature = source.digest(json.dumps(messages, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
        if signature != review["messages_sha256"]:
            raise ValueError("The transcript differs from the adjudicated source row.")
        return review["reason"] if review["decision"] == "exclude" else None
    if row["source"] != "tau_sft":
        issue = issue_of(messages)
        if issue is None:
            return "missing problem statement"
        if SECURITY_SCOPE.search(issue) or (row["id"].startswith(SECURITY_LIBS) and SECURITY_SURFACE.search(issue)):
            return "security-sensitive problem"
    for message in messages:
        text = "\n".join(
            (
                message.get("content") or "",
                message.get("reasoning") or "",
                json.dumps(message.get("tool_calls", []), ensure_ascii=False),
            )
        )
        if RISK.search(text) or source.SECURITY.search(text):
            return "scope indicator in " + message["role"] + " turn"
    return None


def frozen(name):
    path = source.OUT / name
    source.verify_file(path, FROZEN[name])
    return path


def write(name, rows):
    PARTS.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile("w", dir=PARTS, delete=False) as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(f.name, PARTS / name)


def extended_software(renderer, original, kept, shard):
    held = source.Requests()
    ids = {r["instance_id"] for r in original}
    groups = {r["group"] for r in original} | source.pilot_groups("swe_smith", "swe_gym")
    edits = set()
    for r in original:
        held.add(issue_of(r["messages"]))
    for r in source.read_rows("swe_verified", ["instance_id", "problem_statement", "patch"]):
        ids.add(r["instance_id"])
        held.add(r["problem_statement"])
        edits.add(source.edit_key(r["patch"]))
    reservation = json.loads(frozen("software-rl-reservation.json").read_bytes())
    ids.update(reservation["ids"])
    canonical = {}
    for r in source.read_rows("swe_rl", ["instance_id", "problem_statement", "patch"]):
        instance = r["instance_id"]
        key = source.edit_key(r["patch"])
        if key:
            canonical[instance] = key
        if instance in ids:
            held.add(r["problem_statement"])
            groups.add(source.issue_key(r["problem_statement"]))
            if key:
                edits.add(key)
    originals = {r["id"] for r in original}
    for r in source.read_rows("swe_smith", ["traj_id", "patch"]):
        if r["traj_id"] in originals and r["patch"]:
            edits.add(source.edit_key(r["patch"]))
    counts = Counter(r["source"] for r in kept)
    target = {"swe_smith": 1360, "swe_gym": 240}
    if not shard.is_file() and shard == DEFAULT_SHARD:
        meta = source.META["swe_smith"]
        hf_hub_download(
            repo_id=meta["repo"],
            repo_type="dataset",
            filename="data/" + EXTRA,
            revision=meta["revision"],
            local_dir=shard.parent.parent,
        )
    source.verify_file(shard, EXTRA_SHA)
    local_smith = next(k for k in source.META["swe_smith"]["files"] if k.endswith(".parquet"))
    local_gym = next(k for k in source.META["swe_gym"]["files"] if k.endswith(".parquet"))
    added = []
    # Exhaust useful local rows before reading the second Smith shard. Fill any Gym shortage with Smith.
    for name, filename in (("swe_smith", local_smith), ("swe_gym", local_gym), ("swe_smith", "data/" + EXTRA)):
        extra = filename == "data/" + EXTRA
        stream = (
            (r for batch in pq.ParquetFile(shard).iter_batches(batch_size=32) for r in batch.to_pylist())
            if extra
            else source.read_rows(name)
        )
        goal = target[name] + (target["swe_gym"] - counts["swe_gym"] if extra else 0)
        candidates = []
        for i, r in enumerate(stream):
            turns = r["messages"]
            if not r.get("resolved", True) or turns[-1]["role"] != "assistant":
                continue
            issue = issue_of(turns)
            if not issue:
                continue
            instance = r.get("instance_id") or source.issue_key(issue)
            group = source.issue_key(issue)
            predicted = source.edit_key(r.get("patch") or "")
            gold = canonical.get(instance)
            if (
                instance in ids
                or group in groups
                or (predicted and predicted in edits)
                or gold in edits
                or held.matches(issue)
            ):
                continue
            assistant = [m["content"] for m in turns if m["role"] == "assistant"]
            nbytes = sum(len(m["content"].encode()) for m in turns)
            if len(assistant) < 3 or nbytes > 165000:
                continue
            ident = r.get("traj_id") or source.digest(json.dumps(turns, ensure_ascii=False, separators=(",", ":")))
            row = {
                "source": name,
                "id": ident,
                "group": group,
                "instance_id": instance,
                "revision": source.META[name]["revision"],
                "messages": turns,
                "evidence": "resolved=true in SWE-smith" if name == "swe_smith" else "SWE-Gym train.success.oss split",
                "source_row": i,
                "source_file": filename,
            }
            if screening(row):
                continue
            tests = any(
                re.search(r"\b(?:pytest|unittest|tox|runtests|run_tests|test suite)\b", x, re.I) for x in assistant
            )
            candidates.append(((not tests, nbytes > 85000, source.rank(ident)), row, issue, predicted, gold))
        for _, row, issue, predicted, gold in sorted(candidates, key=lambda x: x[0]):
            if counts[name] >= goal:
                break
            if (
                row["instance_id"] in ids
                or row["group"] in groups
                or (predicted and predicted in edits)
                or gold in edits
                or held.matches(issue)
            ):
                continue
            n = source.text_length(renderer, row["messages"])
            if n > source.BUDGET:
                continue
            row["source_rendered_length"] = n
            added.append(row)
            counts[name] += 1
            ids.add(row["instance_id"])
            groups.add(row["group"])
            held.add(issue)
            for key in (predicted, gold):
                if key:
                    edits.add(key)
    return added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=("software", "support"))
    parser.add_argument(
        "--smith-shard",
        type=Path,
        default=DEFAULT_SHARD,
        help="Pinned second SWE-smith training shard.",
    )
    args = parser.parse_args()
    d = args.domain
    original = [json.loads(line) for line in frozen(d + ".jsonl").open()]
    excluded = {r["id"]: reason for r in original if (reason := screening(r))}
    kept = [r for r in original if r["id"] not in excluded]
    renderer = training_processor(
        AutoProcessor.from_pretrained(source.ROOT / "private_record/models/gemma-4-12B-it", local_files_only=True)
    )
    if d == "software":
        added = extended_software(renderer, original, kept, args.smith_shard)
    else:
        counts = Counter(r["domain"] for r in kept)
        quotas = {k: n - counts[k] for k, n in {"airline": 534, "retail": 533, "telecom": 533}.items()}
        added = source.support(
            renderer, quotas=quotas, existing=original, accept=lambda row: not screening(row), write_outputs=False
        )
    rows = kept + added
    if len(rows) != 1600 or len({r["id"] for r in rows}) != 1600 or any(screening(r) for r in rows):
        raise ValueError("Expanded part has an incomplete quota, duplicate ID or scope mismatch.")
    write(d + ".jsonl", rows)
    reservation = d + "-rl-reservation.json"
    with NamedTemporaryFile(dir=PARTS, delete=False) as target, frozen(reservation).open("rb") as source_file:
        shutil.copyfileobj(source_file, target)
    os.replace(target.name, PARTS / reservation)
    counts = Counter(r.get("domain", r["source"]) for r in rows)
    audit = {
        "rows": len(rows),
        "retained_originals": len(kept),
        "removed_originals": excluded,
        "reviewed_original_decisions": {r["id"]: REVIEWS[r["id"]]["reason"] for r in original if r["id"] in REVIEWS},
        "reviewed_addition_exclusions": {
            k: v["reason"] for k, v in REVIEWS.items() if v["decision"] == "exclude" and k not in excluded
        }
        if d == "software"
        else {},
        "added": len(added),
        "counts": dict(counts),
        "selection_sha256": hashlib.sha256((PARTS / (d + ".jsonl")).read_bytes()).hexdigest(),
        "rl_reservation_sha256": FROZEN[reservation],
    }
    write(d + "-extension-audit.json", [audit])
    print(d, len(kept), len(added), dict(counts), Counter(excluded.values()), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
