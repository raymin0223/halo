"""Pack and restore the frozen agent training catalog, runtime fixtures and dev panel."""

# ruff: noqa: PLC0415, T201

import argparse
import hashlib
import io
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from competition.gemma12b import dev_dataset

RECORD = dev_dataset.PHASE.parent
RELEASE = "c4112b91041ca21f66a366b02352d47d028614522ad3904dbe3444ac1a52973a"
RL = Path("phase1/mixed-rl")
TRAIN = RL / "releases" / (RELEASE + ".jsonl")
DEV = Path("phase1") / dev_dataset.V3_MANIFEST.name
FIXTURES = RL / "app/fixtures"
INDEX = RL / "research/papers.sqlite3"
METADATA = {
    RL / "rl-pool-v3.0.json": "afaee082a9faa95fc9c463c61cbf6d66f0814962387bd5b741a17fbc816b5dc7",
    TRAIN.with_suffix(".manifest.json"): "c52d8bd748a0f0f93d75749ffcc60e7f63cf35c2ae3cafabe64e998152711f94",
    TRAIN.with_suffix(".labels.json"): "48230768aee492a362a9aa14c0800783369c00deb088b2a52c3d386fc4d17785",
    TRAIN.with_suffix(".routing-scores.json"): "33366a9e1caad54dacc181a1069a21faaf32703c4b08b5ab43b1498cdae04860",
}
PAPERS_SHA = "3999fda72b00a8fbd8309405161ff5a1b96670d70dbeb285a08411584569959c"
FIXTURE_TREE_SHA = "02b1d00407c24c4dcde8cea4f44bf86785d9a56aef2c1e7327ef1e3e93ab2d07"
TRAIN_BUNDLE = "train/appworld.bundle"
EVAL_BUNDLE = "eval/dev-v3.0.bundle"
OTHER_ROWS = "train/agents.jsonl"
TOOLS = "runtime/fixtures.zip"
PAPERS = "runtime/papers.sqlite3"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(name, data, expected):
    if sha(data) != expected:
        raise ValueError(f"Unexpected SHA-256 for {name}")
    return data


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def bundle(path, files):
    from appworld.common.constants import PASSWORD, SALT
    from appworld.common.utils import pack_bundle

    with tempfile.TemporaryDirectory() as tmp:
        for name, data in files.items():
            save(Path(tmp) / "protected" / name, data)
        pack_bundle(str(path), tmp, ["protected"], PASSWORD, SALT)


def read_bundle(path, names):
    from appworld.common.constants import PASSWORD, SALT
    from appworld.common.utils import decrypt_bytes

    # Read named files only. Never extract arbitrary names from a downloaded archive.
    with ZipFile(io.BytesIO(decrypt_bytes(path.read_bytes(), PASSWORD, SALT))) as z:
        return {name: z.read("protected/" + name) for name in names}


def fixture_entries(rows, root):
    entries = set()
    for row in rows:
        if row["source"] not in ("awm", "tasksync"):
            continue
        base = Path(row["source"]) / row["fixture"]
        entries.update((str(base / "env.py"), str(base / "initial.db")))
        if row["source"] == "awm":
            entries.update((str(base / "tools.json"), str(base / row["verifier"])))
        else:
            workspace = root / base / "workspace"
            if not workspace.is_dir():
                raise FileNotFoundError(workspace)
            entries.add(str(base / "workspace") + "/")
            for path in workspace.rglob("*"):
                if path.is_symlink():
                    raise ValueError(f"Symlink in TaskSync fixture: {path}")
                entries.add(str(path.relative_to(root)) + ("/" if path.is_dir() else ""))
    return sorted(entries)


def pack_fixtures(path, rows):
    root = RECORD / FIXTURES
    tree = {}
    with ZipFile(path, "x", ZIP_DEFLATED) as z:
        for name in fixture_entries(rows, root):
            data = b"" if name.endswith("/") else (root / name).read_bytes()
            tree[name] = None if name.endswith("/") else sha(data)
            z.writestr(name, data)
        checked("fixture tree", canonical(tree), FIXTURE_TREE_SHA)
        z.writestr("inventory.json", canonical(tree))


def restore_fixtures(path, root):
    with ZipFile(path) as z:
        tree = json.loads(checked("fixture tree", z.read("inventory.json"), FIXTURE_TREE_SHA))
        for name, expected in tree.items():
            if expected is None:
                (root / name).mkdir(parents=True, exist_ok=True)
            else:
                save(root / name, checked(name, z.read(name), expected))


def pack(target):
    if target.exists():
        raise FileExistsError(f"Choose an unused package directory: {target}")
    panel, _ = dev_dataset.load(dev_dataset.V3_NAME)
    payload = checked(DEV, canonical(panel), dev_dataset.V3_SHA256)
    catalog = checked(TRAIN, (RECORD / TRAIN).read_bytes(), RELEASE)
    rows = list(map(json.loads, catalog.splitlines()))
    appworld, others = [], []
    for row, line in zip(rows, catalog.splitlines(keepends=True), strict=True):
        (appworld if row["source"] == "appworld" else others).append(line)
    protected = {p.name: checked(p, (RECORD / p).read_bytes(), h) for p, h in METADATA.items()}
    protected["appworld.jsonl"] = b"".join(appworld)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp) / "dataset"
        save(folder / OTHER_ROWS, b"".join(others))
        bundle(folder / TRAIN_BUNDLE, protected)
        bundle(folder / EVAL_BUNDLE, {DEV.name: payload})
        save(folder / PAPERS, checked(INDEX, (RECORD / INDEX).read_bytes(), PAPERS_SHA))
        pack_fixtures(folder / TOOLS, rows)
        files = {p.relative_to(folder).as_posix(): sha(p.read_bytes()) for p in sorted(folder.glob("*/*"))}
        save(folder / "manifest.json", canonical({"release": RELEASE, "dev": dev_dataset.V3_SHA256, "files": files}))
        folder.rename(target)
    print(
        f"Packed {len(rows)} training rows ({len(appworld)} AppWorld) and {sum(dev_dataset.V3_COUNTS.values())} development rows in {target}"
    )


def merge_rows(agents, appworld):
    lines = agents.splitlines(keepends=True) + appworld.splitlines(keepends=True)
    merged = b"".join(sorted(lines, key=lambda line: json.loads(line)["id"]))
    return checked(TRAIN, merged, RELEASE)


def unpack(package, stage, eval_only):
    manifest = json.loads((package / "manifest.json").read_bytes())
    if (manifest["release"], manifest["dev"]) != (RELEASE, dev_dataset.V3_SHA256):
        raise ValueError("Unexpected training or evaluation version")
    for name in [EVAL_BUNDLE] if eval_only else [EVAL_BUNDLE, TRAIN_BUNDLE, OTHER_ROWS, TOOLS, PAPERS]:
        checked(name, (package / name).read_bytes(), manifest["files"][name])
    panel = read_bundle(package / EVAL_BUNDLE, [DEV.name])
    save(stage / DEV, checked(DEV, panel[DEV.name], dev_dataset.V3_SHA256))
    if eval_only:
        return
    protected = read_bundle(package / TRAIN_BUNDLE, ["appworld.jsonl", *(p.name for p in METADATA)])
    save(stage / TRAIN, merge_rows((package / OTHER_ROWS).read_bytes(), protected["appworld.jsonl"]))
    for path, expected in METADATA.items():
        save(stage / path, checked(path, protected[path.name], expected))
    save(stage / INDEX, checked(INDEX, (package / PAPERS).read_bytes(), PAPERS_SHA))
    restore_fixtures(package / TOOLS, stage / FIXTURES)


def install(stage, destination):
    # Check all existing paths before filling any gaps in a prepared checkout.
    pending = []
    for src in sorted(stage.rglob("*")):
        dest = destination / src.relative_to(stage)
        if dest.is_symlink() or (dest.exists() and dest.is_dir() != src.is_dir()):
            raise ValueError(f"Conflicting path {dest}")
        if not dest.exists():
            pending.append((src, dest))
        elif src.is_file() and dest.read_bytes() != src.read_bytes():
            raise ValueError(f"Refusing to overwrite different content in {dest}")
    for src, dest in pending:
        if src.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
        else:
            with src.open("rb") as reader, dest.open("xb") as writer:
                shutil.copyfileobj(reader, writer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("pack", help="Create a local candidate package from the frozen experiment").add_argument(
        "folder", type=Path
    )
    restore = actions.add_parser("restore", help="Verify and install files in a prepared checkout")
    restore.add_argument("folder", type=Path)
    restore.add_argument("--record-dir", default=RECORD, type=Path, help="Destination private_record directory")
    restore.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    if args.action == "pack":
        pack(args.folder.resolve())
        return
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        unpack(args.folder, stage, args.eval_only)
        install(stage, args.record_dir.resolve())
    print(f"Verified dev-v3.0 {dev_dataset.V3_SHA256}")
    if not args.eval_only:
        print(f"Verified v3.0 {RELEASE}, routing, paper index and application fixtures")


if __name__ == "__main__":
    main()
