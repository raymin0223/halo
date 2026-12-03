"""Assemble the four selected SFT domains and measure each final Gemma sequence on CPU."""

# ruff: noqa: T201

import argparse
import hashlib
import json
import multiprocessing
import os
import statistics
import tempfile
from collections import Counter
from itertools import chain
from pathlib import Path

import datasets
import torch
from PIL import Image
from transformers import AutoConfig, AutoProcessor, GenerationConfig

from competition.gemma12b.sft_targets import bake_targets
from competition.gemma12b.sft_thinking import target_collator, training_processor
from halo.data.pipeline.vlm_rows import build_vlm_row_processor
from halo.data.vlm_render import render_vlm_training_text, run_vlm_processor, vlm_row_template_kwargs

ROOT = Path(__file__).resolve().parents[2]
PHASE = ROOT / "private_record/phase1"
MODEL = ROOT / "private_record/models/gemma-4-12B-it"
PARTS = PHASE / "sft-main-parts"
BASE_QUOTAS = {"software": 1000, "support": 1000, "research": 800, "app": 1200}
QUOTAS = {"software": 1600, "support": 1600, "research": 1280, "app": 1920}
FEATURES = datasets.Features(
    {
        "messages": datasets.Value("string"),
        "tools": datasets.Value("string"),
        "images": [datasets.Image()],
        "supervised_assistant_turns": [datasets.Value("int32")],
        "rendered_length": datasets.Value("int64"),
    }
)


def init_worker():
    global native, normalize
    torch.set_num_threads(1)
    original = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    native = target_collator(
        training_processor(original),
        original.tokenizer,
        262144,
        AutoConfig.from_pretrained(MODEL),
        GenerationConfig.from_pretrained(MODEL),
    )
    normalize = build_vlm_row_processor("messages", tools_field="tools", images_field="images")


def measure(item):
    image_path = item.get("image_path")
    images = []
    if image_path:
        with Image.open(image_path) as im:
            images = [im.convert("RGB")]
    msg = item["messages"]
    tools = item.get("tools")
    data = normalize({"messages": msg, "tools": tools, "images": images})
    data["supervised_assistant_turns"] = item.get("supervised_assistant_turns")
    try:
        mask = bake_targets(data, native=native)
        text = render_vlm_training_text(
            native.processor, native.tokenizer, data["history"], native.eos_token_ids, **vlm_row_template_kwargs(data)
        )
        if images:
            encoded = run_vlm_processor(native.processor, [text], [images], padding=False)
            size = int(encoded["input_ids"].shape[-1])
        else:
            size = len(native.tokenizer.encode(text, add_special_tokens=False))
        _, selected, ranges = json.loads(mask["sft_target_mask"])
        if size > native.max_length:
            raise ValueError(f"rendered sequence has {size} tokens")
    except Exception as exc:
        raise ValueError(f"{item['source']}/{item['id']}: {exc}") from exc
    return size, sum(b - a for a, b in ranges), len(selected)


def read_part(domain, parts_dir=PARTS, quotas=BASE_QUOTAS):
    path = parts_dir / f"{domain}.jsonl"
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    rows = [dict(json.loads(line), domain=domain) for line in content.splitlines() if line.strip()]
    quota = quotas[domain]
    if len(rows) != quota or len({(r["source"], r["id"]) for r in rows}) != quota:
        raise ValueError(f"{domain} needs {quota} uniquely identified sequences, got {len(rows)}")
    return rows, digest


def measure_part(domain, rows, source_digest, workers, parts_dir=PARTS):
    # Reuse only the exact inputs and renderer used by the CPU length and label audit.
    key = hashlib.sha256(source_digest.encode())
    for path in (
        Path(__file__),
        Path(__file__).with_name("sft_thinking.py"),
        Path(__file__).with_name("sft_targets.py"),
        MODEL / "tokenizer.json",
        MODEL / "chat_template.jinja",
        MODEL / "processor_config.json",
        MODEL / "generation_config.json",
    ):
        key.update(path.read_bytes())
    for row in rows:
        if row.get("image_path"):
            key.update(hashlib.sha256(Path(row["image_path"]).read_bytes()).digest())
    cache = parts_dir / f"{domain}.{key.hexdigest()}.measurements.json"
    if cache.exists():
        return json.loads(cache.read_text())
    measurements = []
    for result in workers.imap(measure, rows, chunksize=4):
        measurements.append(result)
        if len(measurements) % 250 == 0:
            print(f"Validated {domain} {len(measurements)}/{len(rows)}", flush=True)
    with tempfile.NamedTemporaryFile("w", dir=parts_dir, delete=False) as f:
        json.dump(measurements, f)
    os.replace(f.name, cache)
    return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--measure-part", choices=QUOTAS)
    parser.add_argument("--expanded", action="store_true", help="assemble the 6,400-sequence training set")
    args = parser.parse_args()
    parts_dir = PHASE / "sft-6400-parts" if args.expanded else PARTS
    quotas = QUOTAS if args.expanded else BASE_QUOTAS
    if args.measure_part:
        records, digest = read_part(args.measure_part, parts_dir, quotas)
        with multiprocessing.get_context("fork").Pool(args.workers, initializer=init_worker) as workers:
            measure_part(args.measure_part, records, digest, workers, parts_dir)
        return
    target = PHASE / ("sft-6400" if args.expanded else "sft-main")
    items, part_digests = [], {}
    parts = {}
    for domain in quotas:
        parts[domain], part_digests[domain] = read_part(domain, parts_dir, quotas)
        items.extend(parts[domain])
    if target.exists():
        if json.loads((target / "selection.json").read_text())["part_sha256"] != part_digests:
            raise ValueError("The prepared data and selected source shards differ.")
        return
    with tempfile.TemporaryDirectory(prefix=".sft-build-", dir=PHASE) as staging:
        output = Path(staging) / "sft-main"
        # Keep the original disjoint pilot holdout as the trainer's test split.
        pilot = datasets.load_from_disk(PHASE / "sft")["test"].cast_column("images", [datasets.Image(decode=False)])
        heldout = []
        for i, sample in enumerate(pilot):
            path = None
            if sample["images"]:
                path = Path(staging) / f"holdout-{i}.png"
                path.write_bytes(sample["images"][0]["bytes"])
            heldout.append(
                {
                    "source": "pilot_holdout",
                    "id": i,
                    "group": sample["group"],
                    "domain": "holdout",
                    "messages": json.loads(sample["messages"]),
                    "image_path": path,
                }
            )
        train_count = len(items)
        items.extend(heldout)
        rows = {"train": [], "test": []}
        audit = []
        with multiprocessing.get_context("fork").Pool(args.workers, initializer=init_worker) as workers:
            results = [
                measure_part(domain, rows, part_digests[domain], workers, parts_dir) for domain, rows in parts.items()
            ]
            results.append(list(workers.imap(measure, heldout, chunksize=1)))
            for i, (item, (length, supervised, turns)) in enumerate(
                zip(items, chain.from_iterable(results), strict=True)
            ):
                split = "train" if i < train_count else "test"
                messages = json.dumps(item["messages"], ensure_ascii=False)
                tools = json.dumps(item["tools"], ensure_ascii=False) if item.get("tools") is not None else None
                image_bytes = Path(item["image_path"]).read_bytes() if item.get("image_path") else None
                rows[split].append(
                    {
                        "messages": messages,
                        "tools": tools,
                        "images": [{"bytes": image_bytes, "path": None}] if image_bytes else [],
                        "supervised_assistant_turns": item.get("supervised_assistant_turns"),
                        "rendered_length": length,
                    }
                )
                audit.append(
                    {k: item.get(k) for k in ("domain", "source", "id", "group", "evidence", "revision")}
                    | {
                        "split": split,
                        "rendered_tokens": length,
                        "target_tokens": supervised,
                        "target_turns": turns,
                        "messages_sha256": hashlib.sha256(messages.encode()).hexdigest(),
                        "image_sha256": hashlib.sha256(image_bytes).hexdigest() if image_bytes else None,
                    }
                )
                if (i + 1) % 250 == 0:
                    print(f"Verified {i + 1}/{len(items)} sequences", flush=True)
        by_split = [{v["messages_sha256"] for v in audit if v["split"] == s} for s in ("train", "test")]
        if by_split[0] & by_split[1]:
            raise ValueError("A held-out sequence also appears in training.")
        data = datasets.DatasetDict({k: datasets.Dataset.from_list(v, features=FEATURES) for k, v in rows.items()})
        data.save_to_disk(str(output))
        summary = {}
        for domain in quotas:
            selected = [v for v in audit if v["domain"] == domain]
            lens = sorted(v["rendered_tokens"] for v in selected)
            summary[domain] = {
                "sequences": len(lens),
                "sources": dict(Counter(v["source"] for v in selected)),
                "rendered_tokens": sum(lens),
                "median_tokens": statistics.median(lens),
                "max_tokens": max(lens),
                "target_tokens": sum(v["target_tokens"] for v in selected),
            }
        (output / "provenance.jsonl").write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in audit))
        (output / "selection.json").write_text(
            json.dumps({"part_sha256": part_digests, "domains": summary}, indent=2) + "\n"
        )
        os.rename(output, target)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
