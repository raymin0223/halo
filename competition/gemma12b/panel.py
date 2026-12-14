"""Build a fixed, paired Phase 1 evaluation panel without loading model weights."""

# ruff: noqa: T201
# CLI output.

import hashlib
import io
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from fetch import ASSETS, SOURCES, directory
from PIL import Image

OUT = ASSETS / "phase1"
SEED = 42


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def normalized(text):
    return re.sub(r"\W+", " ", text.casefold()).strip()


def rank(key):
    return digest(f"{SEED}/{key}")


def ordered(items, key):
    return sorted(items, key=lambda item: rank(str(key(item))))


def lines(rows):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def parquet(source, split):
    import pyarrow.parquet as pq  # noqa: PLC0415

    path = next((directory(source) / "data").glob(f"{split}-*.parquet"))
    return pq.read_table(path).to_pylist()


def choices(r):
    options = [s for s in r["options"] if s != "N/A"]
    return (
        "Question:\n"
        + r["question"]
        + "\nOptions:\n"
        + "\n".join(f"{chr(65 + i)}. {s}" for i, s in enumerate(options))
    )


def mmlu_groups(test):
    validation = parquet("mmlu", "validation")
    examples = defaultdict(list)
    for row in validation:
        examples[row["category"]].append(row)
    excluded = {normalized(row["question"]) for row in validation}
    by_stem = defaultdict(list)
    for row in test:
        by_stem[normalized(row["question"])].append(row)
    by_subject = defaultdict(list)
    for stem, variants in by_stem.items():
        if stem not in excluded and len(variants) == 1:
            by_subject[variants[0]["category"]].append(variants[0])
    if len(by_subject) != 14:
        raise ValueError("Expected 14 MMLU-Pro subjects")
    return by_subject, examples


def mmlu_prompt(subject, demos, row):
    if len(demos) != 5 or any(not demo["cot_content"].strip() for demo in demos):
        raise ValueError(f"Expected five official worked validation examples for {subject}")
    fewshot = f"The following are multiple choice questions with worked answers about {subject}.\n\n" + "".join(
        f"{choices(demo)}\nAnswer: {demo['cot_content'].removeprefix('A: ').strip()}\n\n" for demo in demos
    )
    return fewshot + choices(row) + "\nGive your final answer on its own line as Answer: <letter>."


def build():
    rows, refs, seen = [], [], set()

    def add(key, source, group, prompt, answer, quick, image=None):
        if group in seen:
            raise ValueError(f"Duplicate evaluation parent {group}")
        seen.add(group)
        row = {
            "id": key,
            "source": source,
            "revision": SOURCES[source]["revision"],
            "group": group,
            "prompt": prompt,
            "quick": quick,
        }
        if image:
            row["image"] = image
        rows.append(row)
        refs.append({"id": key, "answer": answer})

    for i, r in enumerate(ordered(parquet("aime", "train"), lambda r: r["problem_idx"])):
        add(
            f"aime-{r['problem_idx']}",
            "aime",
            digest(normalized(r["problem"])),
            r["problem"] + "\nGive your final answer on its own line as Answer: <integer>.",
            int(r["answer"]),
            i < 4,
        )
    if len(rows) != 30:
        raise ValueError("Expected 30 distinct AIME problems")

    by_subject, examples = mmlu_groups(parquet("mmlu", "test"))
    for subject, subset in sorted(by_subject.items()):
        if len(subset) < 8:
            raise ValueError(f"Insufficient unique questions for {subject}")
        for i, r in enumerate(ordered(subset, lambda r: r["question_id"])[:8]):
            add(
                f"mmlu-{r['question_id']}",
                "mmlu",
                digest(normalized(r["question"])),
                mmlu_prompt(subject, examples[subject], r),
                r["answer"],
                i == 0,
            )

    screen_dir = directory("screenspot")
    data = json.loads((screen_dir / "screenspot_mobile_v2.json").read_text())
    with zipfile.ZipFile(screen_dir / "screenspotv2_image.zip") as archive:
        for kind in ("text", "icon"):
            count = 0
            for r in ordered(
                [r for r in data if r["data_type"] == kind], lambda r: (r["img_filename"], r["instruction"])
            ):
                name = r["img_filename"]
                raw = archive.read("screenspotv2_image/" + name)
                group = hashlib.sha256(raw).hexdigest()
                if group in seen:
                    continue
                width, height = Image.open(io.BytesIO(raw)).size
                x, y, w, h = r["bbox"]
                if not (w > 0 and h > 0 and 0 <= x < x + w <= width and 0 <= y < y + h <= height):
                    continue
                path = OUT / "screens" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
                add(
                    "screen-" + group[:16],
                    "screenspot",
                    group,
                    "Locate the following target in the screenshot: "
                    + r["instruction"]
                    + "\nReturn its center as Answer: (x, y), with each coordinate normalized from 0 to 1000.",
                    [1000 * x / width, 1000 * y / height, 1000 * (x + w) / width, 1000 * (y + h) / height],
                    count < 4,
                    str(path.relative_to(OUT)),
                )
                count += 1
                if count == 32:
                    break
            if count != 32:
                raise ValueError(f"Insufficient unique screenshots for {kind}")
    OUT.mkdir(exist_ok=True)
    panel_path = OUT / "panel.jsonl"
    if panel_path.exists() and panel_path.read_text() != lines(rows):
        old = read_lines(panel_path)
        quick = [r for r in old if r["quick"]]
        smoke = [next(r for r in quick if r["source"] == name) for name in ("mmlu", "screenspot")]
        history = OUT / "panels"
        history.mkdir(exist_ok=True)
        for subset in (old, quick, smoke):
            serialized = lines(subset)
            (history / f"{digest(serialized)}.jsonl").write_text(serialized)
    with TemporaryDirectory(dir=OUT) as tmp:
        for name, records in [("panel", rows), ("references", refs)]:
            staged = Path(tmp) / f"{name}.jsonl"
            staged.write_text(lines(records))
            staged.replace(OUT / staged.name)
    print(f"Prepared {len(rows)} paired questions, including {sum(r['quick'] for r in rows)} quick questions.")


if __name__ == "__main__":
    build()
