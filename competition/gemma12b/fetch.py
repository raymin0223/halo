"""Fetch pinned inputs into the checkout's ignored, persistent storage."""

# ruff: noqa: T201
# CLI output.

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ASSETS = ROOT / "private_record"
SOURCES = json.loads((HERE / "sources.json").read_text())


def directory(key):
    if key == "model":
        return ASSETS / "models" / "gemma-4-12B-it"
    return ASSETS / "sources" / key


def fetch_file(item, token, verify):
    key, name, meta = item
    src = SOURCES[key]
    if "url" in meta:
        path = directory(key) / name
        if not path.exists():
            with urlopen(meta["url"], timeout=30) as response:
                payload = response.read(meta["bytes"] + 1)
            if hashlib.sha256(payload).hexdigest() != meta["sha256"]:
                raise ValueError(f"Digest mismatch: {key}/{name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
    else:
        path = hf_hub_download(
            src["repo"],
            name,
            repo_type="model" if key == "model" else "dataset",
            revision=src["revision"],
            local_dir=directory(key),
            token=token,
        )
    if Path(path).stat().st_size != meta["bytes"]:
        raise ValueError(f"Size mismatch: {key}/{name}")
    if verify:
        digest = hashlib.sha256() if "sha256" in meta else hashlib.sha1()
        if "git_blob" in meta:
            digest.update(f"blob {meta['bytes']}\0".encode())
        with open(path, "rb") as handle:
            while data := handle.read(8 << 20):
                digest.update(data)
        if digest.hexdigest() != meta.get("sha256", meta.get("git_blob")):
            raise ValueError(f"Digest mismatch: {key}/{name}")
    print(f"Ready: {key}/{name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="*", help="Source names in sources.json (default: all)")
    parser.add_argument("--verify", action="store_true", help="Rehash local files against upstream digests")
    args = parser.parse_args()
    keys = args.sources or list(SOURCES)
    if unknown := set(keys) - SOURCES.keys():
        parser.error(f"Unknown sources: {sorted(unknown)}")
    token = os.environ.get("HF_TOKEN")
    if not token and (ROOT / ".env").is_file():
        for line in (ROOT / ".env").read_text().splitlines():
            if line.startswith("HF_TOKEN="):
                token = line.partition("=")[2].strip().strip("\"'")
                break
    files = [(key, n, m) for key in keys for n, m in SOURCES[key]["files"].items()]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda item: fetch_file(item, token, args.verify), files))
