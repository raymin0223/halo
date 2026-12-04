"""Download pinned public sources used by the private paper-search environment."""

import argparse
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "private_record/phase1/mixed-rl/research"
SOURCES = OUT / "sources"
SIM = "571ff9c696d33de9ebb85b656e9e584295da8368"
ARXIV = "886ea62c5f7fe51d2373c6ba6e760f0c5f592ef2"
S2 = "57683bfa8264e21d6f31f921295603c1a6e94347"
PASA = "232428b0c867268c3b8ded90db4d98c1b30501d6"
HUB = "https://huggingface.co"
S2REPO = "zhongshsh/s2ag-2026-11-10-cs-v2"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(source):
    repo, revision, name, path, expected = source
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists() and digest(path) == expected:
        return
    for attempt in range(4):
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp_path = Path(tmp.name)
                try:
                    with urlopen(f"{HUB}/datasets/{repo}/resolve/{revision}/{name}", timeout=90) as response:
                        shutil.copyfileobj(response, tmp, length=1024 * 1024)
                    tmp.flush()
                    if digest(tmp_path) != expected:
                        raise ValueError(f"Unexpected digest for {name}")
                    tmp_path.replace(path)
                finally:
                    tmp_path.unlink(missing_ok=True)
            return
        except OSError:
            if attempt == 3:
                raise
            sleep(2**attempt)


def download():
    files = [
        (
            "trillionlabs/SimScholar-RL",
            SIM,
            "trainer_13k.jsonl",
            SOURCES / "simscholar.jsonl",
            "1fdcaaeed1868ee19bd1f25fea8df28957e56d3d3b3ea35610d4854066d5f65e",
        ),
        (
            "trillionlabs/SimScholar-RL",
            SIM,
            "LICENSE",
            SOURCES / "simscholar-LICENSE",
            "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
        ),
        (
            "CarlanLark/pasa-dataset",
            PASA,
            "LICENSE",
            SOURCES / "pasa-LICENSE",
            "9e502ba75fd0fd30cea5497b438a4bc12f07f02bc932a7a6041fd6a18b8f46a0",
        ),
        (
            "dx2102/arxiv-semantic-scholar",
            ARXIV,
            "arxiv.parquet",
            SOURCES / "arxiv.parquet",
            "b479c770bd51446cc61a09b4560254c802461dc19e1f2a6060dec80e5cd22c1d",
        ),
    ]
    for section in ("papers", "abstracts"):
        with urlopen(f"{HUB}/api/datasets/{S2REPO}/tree/{S2}/data/{section}", timeout=45) as response:
            shards = json.load(response)
        for row in shards:
            name = row["path"]
            files.append((S2REPO, S2, name, SOURCES / name, row["lfs"]["oid"]))
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, files))


def fetch_authorized_pasa():
    """Stage the canonical training split and private ID map after upstream access is granted."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    for name in ("AutoScholarQuery/train.jsonl", "paper_database/id2paper.json"):
        hf_hub_download(
            repo_id="CarlanLark/pasa-dataset",
            repo_type="dataset",
            revision=PASA,
            filename=name,
            local_dir=SOURCES / "pasa",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pasa", action="store_true", help="Stage gated PaSa train assets using the Hub login")
    args = parser.parse_args()
    if args.pasa:
        fetch_authorized_pasa()
    else:
        download()
