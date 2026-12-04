"""Index only the public NanoSWE per-trajectory grading metadata at its frozen revision."""

# ruff: noqa: PLC0415

import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

from competition.gemma12b.mixed_rl.pool import BASE, atomic, canonical

REV = "dcc7697705e596906de8fe16f50c862748f7b235"
REPO = "nanoswe/swesmith-qwen3.6-35b-a3b"
DEST = BASE / "labels/smith-public.json"


def fetch(entry):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = entry["path"]
    with urlopen(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{path}", timeout=120) as stream:
        data = stream.read()
    if hashlib.sha256(data).hexdigest() != entry["lfs"]["oid"]:
        raise ValueError("Incorrect public grading shard")
    return pq.read_table(pa.BufferReader(data), columns=["instance_id", "graded", "resolved"]).to_pylist()


def build():
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/data?limit=100"
    with urlopen(url, timeout=30) as stream:
        entries = json.load(stream)
    shards = [e for e in entries if e["path"].endswith(".parquet")]
    if len(shards) != 53:
        raise ValueError("Incomplete NanoSWE release")
    groups = defaultdict(dict)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for chunk in pool.map(fetch, shards):
            for row in chunk:
                key, trial = re.fullmatch(r"(.+)__s([012])", row["instance_id"]).groups()
                if trial in groups[key]:
                    raise ValueError("Duplicate public attempt")
                groups[key][trial] = int(row["resolved"]) if row["graded"] else None
    stats = {}
    for uid, trials in groups.items():
        graded = [v for v in trials.values() if v is not None]
        if graded:
            stats[uid] = {
                "successes": sum(graded),
                "graded_retained_patches": len(graded),
                "retained_patches": len(trials),
            }
    atomic(DEST, canonical({"revision": REV, "source": REPO, "tasks": stats}))


if __name__ == "__main__":
    build()
