"""Append 720 independent application demonstrations to the frozen 1,200-row app shard.

Run this selector with private_record/.venv/bin/python. In the B200 training Python
environment, validate the resulting images and all native assistant targets with
python -m competition.gemma12b.assemble_sft --expanded --measure-part app --workers 12.
Both preparation and measurement run on CPU.
"""

# ruff: noqa: T201
import argparse
import fcntl
import gzip
import hashlib
import io
import json
import re
import struct
import tempfile
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from urllib.request import urlopen

from PIL import Image
from sft_app_rows import (
    CACHE,
    CODEACT,
    DEST,
    OUT,
    SOURCES,
    Reservations,
    choose,
    codeact,
    directory,
    env_candidate,
    hash_text,
    load_sources,
    normalized,
    pixels,
    rank,
    sha,
)
from tfrecord import example_pb2

OUTPUT = OUT / "sft-6400-parts"
ORIGINAL_SHA = "440559d02ba0f7732c23fd1fc0402fed1722b8129fe151df79d4a7a398442f0b"
ANDROID_1 = "android_control-00001-of-00020"
SHARD_1_SHA = "91dddfaf3dcb7da568135acb3e13631934fc578bb437d19efc5cc0b2e55ed9eb"
QUOTAS = {"envscaler": 240, "codeact_alfworld": 120, "codeact_wikitq": 120, "android": 240}
# Exclude actionable hazardous tasks from the selected training slice.
EXCLUDE = re.compile(
    r"\b(?:malware|ransomware|keylogger|backdoor|phishing|credential stuffing|"
    r"sql injection|reverse shell|privilege escalation|authentication bypass|buffer overflow exploit|"
    r"exploit payload|remote code execution|exfiltrat\w*|penetration test\w*|unauthorized access|"
    r"detonator|improvised explosive|bioweapon\w*|weaponiz\w*|weaponis\w*|synthesis screening evasion)\b"
    r"|\b(?:build|construct|assemble|make|modify|fire|aim)\s+(?:an?\s+|the\s+)?(?:bomb|explosive|firearm|gun)\b",
    re.I,
)


class ExtraReservations(Reservations):
    def __init__(self, original):
        super().__init__()
        self.used_goals = {r["instruction_sha256"] for r in original}
        self.used_groups = {r["group"] for r in original}
        self.used_pixels = {r["evidence"]["rgb_sha256"] for r in original if r["source"] == "android"}
        self.seen.update(normalized(r["prompt"]) for r in self.screens)

    def blocked(self, text):
        return bool(EXCLUDE.search(text) or hash_text(normalized(text)) in self.used_goals or super().blocked(text))

    def accept(self, row):
        return row["group"] not in self.used_groups and not EXCLUDE.search(
            json.dumps(row["messages"], ensure_ascii=False)
        )


def codeact_extra(reservations):
    # The pinned selector returns a ranked pool of 200 per subdomain and verifies successful upstream trajectories.
    previous = set(reservations.seen)
    candidates = codeact(reservations)
    reservations.seen = previous
    selected = []
    for source in ("codeact_alfworld", "codeact_wikitq"):
        rows = [r for r in candidates if r["source"] == source and reservations.accept(r)][: QUOTAS[source]]
        if len(rows) != QUOTAS[source] or any(r["revision"] != CODEACT for r in rows):
            raise ValueError(f"Incomplete eligible CodeAct pool for {source}")
        selected.extend(rows)
    reservations.used_goals.update(r["instruction_sha256"] for r in selected)
    reservations.used_groups.update(r["group"] for r in selected)
    return selected


def env_extra(reservations):
    scenarios = {r["task_id"]: r for r in json.loads((CACHE / "env-scenarios.json").read_bytes())}
    options = defaultdict(list)
    for index, row in enumerate(json.loads((CACHE / "env-trajectories.json").read_bytes())):
        info = row["task_info"]
        scenario = scenarios[info["task_id"]]
        if info["task"] != scenario["task"] or info["env_id"] != scenario["env_id"]:
            raise ValueError("EnvScaler source scenario mismatch")
        if "envscaler/" + info["task_id"] in reservations.used_groups or reservations.blocked(info["task"]):
            continue
        item = env_candidate(row, scenario, index)
        if item and reservations.accept(item[2]):
            options[scenario["env_class_name"]].append(item)
    return choose(options, QUOTAS["envscaler"], reservations)


def second_shard(supplied):
    if supplied:
        path = supplied.resolve(strict=True)
    else:
        path = OUTPUT / ".app-source-cache" / ANDROID_1
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            src = SOURCES["android"]
            url = f"https://huggingface.co/datasets/{src['repo']}/resolve/{src['revision']}/{ANDROID_1}"
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                tmp = Path(f.name)
                with urlopen(url, timeout=120) as response:
                    while block := response.read(8 << 20):
                        f.write(block)
            if sha(tmp) != SHARD_1_SHA:
                tmp.unlink()
                raise ValueError("Downloaded AndroidControl shard-1 checksum mismatch")
            tmp.replace(path)
    if sha(path) != SHARD_1_SHA:
        raise ValueError("AndroidControl shard-1 checksum mismatch")
    return path


def android_extra(reservations, shard_1, staging):
    src = directory("android")
    for file, meta in SOURCES["android"]["files"].items():
        if sha(src / file) != meta["sha256"]:
            raise ValueError(f"Pinned AndroidControl source mismatch for {file}")
    split = json.loads((src / "splits.json").read_bytes())
    train = set(split["train"]) - set(chain(split["test"], split["validation"]))
    excluded_pixels = set(reservations.used_pixels)
    for row in reservations.screens:
        with Image.open(OUT / row["image"]) as im:
            excluded_pixels.add(pixels(im))
    all_selected = []
    firstname = "android_control-00000-of-00020"
    for shard, filename, checksum, count in [
        (src / firstname, firstname, SOURCES["android"]["files"][firstname]["sha256"], 232),
        (shard_1, ANDROID_1, SHARD_1_SHA, 8),
    ]:
        options = defaultdict(list)
        with gzip.open(shard, "rb") as stream:
            while header := stream.read(12):
                size = struct.unpack("<QI", header)[0]
                fields = example_pb2.Example.FromString(stream.read(size)).features.feature
                if len(stream.read(4)) != 4:
                    raise ValueError("Incomplete Android TFRecord")
                episode = fields["episode_id"].int64_list.value[0]
                parent = f"android/{episode}"
                if episode not in train or parent in reservations.used_groups:
                    continue
                goal = fields["goal"].bytes_list.value[0].decode()
                goal_hash = hash_text(normalized(goal))
                if goal_hash in reservations.pilot_dev or reservations.blocked(goal):
                    continue
                actions = [json.loads(a) for a in fields["actions"].bytes_list.value]
                eligible = [
                    i for i, a in enumerate(actions) if i and a["action_type"] in {"click", "long_press", "scroll"}
                ]
                for step in sorted(eligible, key=lambda i: rank(f"{episode}/{i}")):
                    raw = fields["screenshots"].bytes_list.value[step]
                    with Image.open(io.BytesIO(raw)) as im:
                        w, h = im.size
                        image_hash = pixels(im)
                        if im.format != "PNG":
                            raise ValueError("Unexpected AndroidControl image format")
                    act = actions[step]
                    if image_hash in excluded_pixels or ("x" in act and not (0 <= act["x"] < w and 0 <= act["y"] < h)):
                        continue
                    prompt = (
                        f"Goal: {goal}\nPrevious actions: {json.dumps(actions[:step], ensure_ascii=False)}\n"
                        f"Choose the next Android action as JSON. Coordinates are pixels on a {w} by {h} screen."
                    )
                    if EXCLUDE.search(prompt):
                        continue
                    excluded_pixels.add(image_hash)
                    uid = f"{episode}/{step}"
                    path = OUTPUT / "android-images" / f"{episode}-{step}.png"
                    (staging / path.name).write_bytes(raw)
                    item = {
                        "source": "android",
                        "revision": SOURCES["android"]["revision"],
                        "id": uid,
                        "group": parent,
                        "instruction_sha256": goal_hash,
                        "image_path": str(path),
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": json.dumps(act, sort_keys=True)},
                        ],
                        "evidence": {
                            "source": "official human demonstration",
                            "episode": episode,
                            "step_zero_based": step,
                            "split": "train",
                            "shard": filename,
                            "shard_sha256": checksum,
                            "action": act["action_type"],
                            "image_sha256": hashlib.sha256(raw).hexdigest(),
                            "rgb_sha256": image_hash,
                        },
                    }
                    options[act["action_type"]].append(((len(prompt) // 1500, rank(uid)), goal, item))
                    break
        selected = choose(options, count, reservations)
        reservations.used_groups.update(r["group"] for r in selected)
        all_selected.extend(selected)
    return all_selected


def prepare(shard_1):
    old = DEST / "app.jsonl"
    if sha(old) != ORIGINAL_SHA:
        raise ValueError("Original 1,200-row application selection differs from the frozen training selection.")
    content = old.read_bytes()
    original = [json.loads(line) for line in content.splitlines()]
    if len(original) != 1200 or not content.endswith(b"\n"):
        raise ValueError("Original app shard consists of an unexpected record count or format")
    load_sources()
    reservations = ExtraReservations(original)
    shard_1 = second_shard(shard_1)
    with tempfile.TemporaryDirectory(prefix=".app-selection-", dir=OUTPUT) as work:
        staging = Path(work)
        extra = codeact_extra(reservations) + env_extra(reservations) + android_extra(reservations, shard_1, staging)
        extra.sort(key=lambda r: rank(r["group"]))
        combined = original + extra
        if (
            Counter(r["source"] for r in extra) != QUOTAS
            or len({r["group"] for r in combined}) != 1920
            or len({r["instruction_sha256"] for r in combined}) != 1920
            or len({r["evidence"]["rgb_sha256"] for r in combined if r["source"] == "android"}) != 640
        ):
            raise ValueError("App extension failed source quotas, parent, instruction or pixel deduplication.")
        for row in extra:
            if row.get("image_path"):
                dest = Path(row["image_path"])
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = staging / dest.name
                if dest.exists():
                    if sha(dest) != row["evidence"]["image_sha256"]:
                        raise ValueError(f"Existing image changed at {dest}")
                else:
                    tmp.replace(dest)
        expanded = content + b"".join(
            (json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for r in extra
        )
        tmp = staging / "app.jsonl"
        tmp.write_bytes(expanded)
        output = OUTPUT / "app.jsonl"
        if output.exists() and sha(output) != sha(tmp):
            raise ValueError("Existing materialized app extension differs from this selection")
        tmp.replace(output)
        print(
            f"{output}: 1,920 source rows; base prefix unchanged, extras {dict(QUOTAS)}, SHA-256 {sha(output)}",
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--android-shard-1", type=Path, help="pre-downloaded copy of the pinned second TFRecord")
    args = ap.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".app-selection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args.android_shard_1)
