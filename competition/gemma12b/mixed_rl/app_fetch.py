"""Fetch pinned app fixtures and verify every upstream LFS or Git blob digest."""

import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

try:
    from .app_prepare import AWM_REV, SOURCES, SYNC_REV
except ImportError:
    from app_prepare import AWM_REV, SOURCES, SYNC_REV


def get(url):
    return urlopen(Request(url, headers={"User-Agent": "halo-native-app-data/1.0"}), timeout=90)


def fetch(item):
    url, dest, expected, git_blob = item
    dest.parent.mkdir(parents=True, exist_ok=True)

    def digest(path):
        h = hashlib.sha1() if git_blob else hashlib.sha256()
        if git_blob:
            h.update(f"blob {path.stat().st_size}\0".encode())
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    if dest.is_file() and digest(dest) == expected:
        return
    for attempt in range(3):
        try:
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
                tmp = Path(out.name)
                with get(url) as request:
                    for chunk in iter(lambda: request.read(1024 * 1024), b""):
                        out.write(chunk)
            if digest(tmp) != expected:
                raise ValueError(f"digest mismatch for {dest}")
            tmp.replace(dest)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
        finally:
            if "tmp" in locals():
                tmp.unlink(missing_ok=True)


def main():
    awm = "Snowflake/AgentWorldModel-1K"
    names = {"gen_tasks.jsonl", "gen_envs.jsonl", "gen_db.jsonl", "gen_sample.jsonl", "gen_verifier.pure_code.jsonl"}
    tree = json.load(get(f"https://huggingface.co/api/datasets/{awm}/tree/{AWM_REV}?recursive=true&limit=1000"))
    files = [
        (
            f"https://huggingface.co/datasets/{awm}/resolve/{AWM_REV}/{r['path']}",
            SOURCES / "awm" / r["path"],
            r["lfs"]["oid"],
            False,
        )
        for r in tree
        if r["path"] in names
    ]
    git = "hkust-nlp/ProgAgent"
    tree = json.load(get(f"https://api.github.com/repos/{git}/git/trees/{SYNC_REV}?recursive=1"))
    if tree.get("truncated"):
        raise ValueError("incomplete Git tree")
    prefix = "task-sync/environments/standard/"
    members = [
        r
        for r in tree["tree"]
        if r["path"].startswith(prefix)
        and len(r["path"].removeprefix(prefix).split("/")) == 3
        and r["path"].split("/")[-2] == "v0"
        and r["path"].split("/")[-1] in {"data.py", "env.py", "prompt.md"}
    ]
    if len(files) != len(names) or len(members) != 3 * 215:
        raise ValueError("incomplete pinned app sources")
    files.extend(
        (
            f"https://raw.githubusercontent.com/{git}/{SYNC_REV}/{r['path']}",
            SOURCES / "tasksync" / r["path"].removeprefix(prefix),
            r["sha"],
            True,
        )
        for r in members
    )
    with ThreadPoolExecutor(10) as pool:
        list(pool.map(fetch, files))
    (SOURCES / "tasksync/source_tree.json").write_text(json.dumps(members) + "\n")


if __name__ == "__main__":
    main()
