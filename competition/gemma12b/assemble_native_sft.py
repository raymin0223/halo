"""Prepare terminal assistant targets using the same Gemma prompt as thinking-enabled serving."""

# ruff: noqa: T201
import argparse
import hashlib
import json
import multiprocessing
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk
from datasets.arrow_writer import ArrowWriter
from PIL import Image

from competition.gemma12b import assemble_sft as base
from competition.gemma12b.sft_targets import SelectedTargetCollator, _selection, native_terminal_mask
from competition.gemma12b.sft_thinking import canonical_assistant
from halo.data.vlm_render import render_vlm_text, run_vlm_processor, vlm_row_template_kwargs

PARTS = base.PHASE / "sft-native-parts"
PARENT = base.PHASE / "sft-thought-only"
DEST = base.PHASE / "sft-native-served"
PART_NAMES = ("parent", "software", "app", "gui")


def dump(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def read_items(part):
    if part != "parent":
        path = PARTS / f"{part}.jsonl"
        audit = json.loads((PARTS / f"{part}-audit.json").read_text())
        key = {"app": "artifact_sha256", "gui": "sha256", "software": "output_sha256"}[part]
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != audit[key]:
                raise ValueError(f"{part} rows differ from their qualification manifest")
        with path.open() as stream:
            for line in stream:
                yield json.loads(line)
        return
    train = load_from_disk(str(PARENT))["train"].select_columns(["messages", "tools", "supervised_assistant_turns"])
    with (PARENT / "provenance.jsonl").open() as stream:
        records = (r for line in stream if (r := json.loads(line))["split"] == "train")
        for row, record in zip(train, records, strict=True):
            if (
                record["image_sha256"]
                or hashlib.sha256(row["messages"].encode()).hexdigest() != record["messages_sha256"]
            ):
                raise ValueError("Parent row or image differs from its manifest")
            yield {
                **record,
                "messages": json.loads(row["messages"]),
                "tools": json.loads(row["tools"]) if row["tools"] else None,
                "supervised_assistant_turns": row["supervised_assistant_turns"],
            }


def prepare(item):
    history = []
    rows = []
    errors = Counter()
    messages = item["messages"]
    selected = set(_selection(item, sum(m["role"] == "assistant" for m in messages)))
    ordinal = -1
    tools = item.get("tools")
    declared = {t["function"]["name"] for t in tools or []}
    images = []
    image_path = item.get("image_path")
    if image_path:
        with Image.open(image_path) as img:
            images.append(img.convert("RGB"))
    for message in messages:
        if message["role"] != "assistant":
            history.append(message)
            continue
        ordinal += 1
        current = canonical_assistant(message)
        public = {k: v for k, v in current.items() if k != "reasoning"}
        if ordinal in selected:
            if not current.get("reasoning"):
                raise ValueError("The source selected a turn without a private thought")
            if any(call["function"]["name"] not in declared for call in current.get("tool_calls") or []):
                errors["undeclared target tool"] += 1
            else:
                prefix = history + [{**current, "halo_native_target": True}]
                data = base.normalize({"messages": prefix, "tools": tools, "images": images})
                data["supervised_assistant_turns"] = [ordinal]
                try:
                    mask, size, target_size = native_terminal_mask(data, base.native)
                    if images:
                        batch = SelectedTargetCollator(base.native)([{**data, **mask}])
                        stock = base.native.processor.stock_processor
                        served = render_vlm_text(
                            stock,
                            data["history"][:-1],
                            enable_thinking=True,
                            add_generation_prompt=True,
                            **vlm_row_template_kwargs(data),
                        )
                        served_ids = run_vlm_processor(stock, [served], [images], padding=False)["input_ids"][0]
                        scored = (batch["labels"][0] != -100).nonzero().flatten()
                        if int(scored[0]) != len(served_ids) or not served_ids.equal(
                            batch["input_ids"][0, : len(served_ids)]
                        ):
                            raise ValueError("Image-expanded serving prefix differs from training")
                        size = int(batch["attention_mask"].sum())
                        if int((batch["labels"] != -100).sum()) != target_size:
                            raise ValueError("Image-expanded target count mismatch")
                    if size > 262144:
                        raise ValueError("Context exceeds 262144")
                except ValueError as exc:
                    errors[str(exc)] += 1
                else:
                    rows.append(
                        (
                            {
                                "messages": dump(prefix),
                                "tools": dump(tools) if tools is not None else None,
                                "images": [image_path] if image_path else [],
                                "supervised_assistant_turns": [ordinal],
                                "rendered_length": size,
                            },
                            {
                                "domain": item["domain"],
                                "source": item["source"],
                                "id": item["id"],
                                "group": item["group"],
                                "turn": ordinal,
                                "rendered_tokens": size,
                                "target_tokens": target_size,
                            },
                        )
                    )
        # AgentHop's append_tool_results_openai resends reasoning on prior assistant
        # messages. The tau, AppWorld and Gemma OpenHands clients retain only public actions.
        if item["domain"] == "research" and current.get("reasoning"):
            public["reasoning_content"] = current["reasoning"]
        history.append(public)
    return rows, errors


def build_part(part, workers):
    PARTS.mkdir(parents=True, exist_ok=True)
    target = PARTS / f"{part}-ready"
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=PARTS) as tmp:
        stage = Path(tmp)
        writer = ArrowWriter(features=base.FEATURES, path=str(stage / "rows.arrow"), writer_batch_size=16)
        errors = Counter()
        with (stage / "provenance.jsonl").open("w") as log:
            base.init_worker()
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                for i, (rows, rejected) in enumerate(pool.imap(prepare, read_items(part), chunksize=1), 1):
                    errors.update(rejected)
                    for row, record in rows:
                        writer.write(row)
                        log.write(dump(record) + "\n")
                    if i % 200 == 0:
                        print(part, i, flush=True)
        writer.finalize()
        (stage / "rejected.json").write_text(dump(errors) + "\n")
        stage.rename(target)


APP6K = base.PHASE / "sft-native-app6k"


def envscaler_selection():
    """Equalize turns across tasks, preserving endpoints and spacing intermediate decisions."""
    tasks = defaultdict(list)
    for line in (PARTS / "parent-ready/provenance.jsonl").read_text().splitlines():
        record = json.loads(line)
        if record["source"] == "envscaler":
            tasks[record["id"]].append(record["turn"])
    budget = 5600  # The other 400 app decisions are 80 AppWorld and 320 AiTZ.
    if not len(tasks) <= budget <= sum(map(len, tasks.values())):
        raise ValueError("EnvScaler turn budget is outside the available task coverage")
    ordered = sorted(tasks, key=lambda task: hashlib.sha256(task.encode()).digest())
    quotas = Counter()
    while budget:
        for task in ordered:
            if quotas[task] < len(tasks[task]):
                quotas[task] += 1
                budget -= 1
                if not budget:
                    break
    keep = set()
    for task, count in quotas.items():
        turns = sorted(tasks[task])
        for i in range(count):
            index = round(i * (len(turns) - 1) / (count - 1)) if count > 1 else 0
            keep.add((task, turns[index]))
    if len(keep) != 5600:
        raise ValueError("EnvScaler turn identities are not unique")
    return keep


def combine(dest=DEST):
    if dest.exists():
        raise FileExistsError(dest)
    keep = envscaler_selection() if dest == APP6K else None
    datasets, conversations, turns = [], defaultdict(set), Counter()
    sources = defaultdict(set)
    source_turns = Counter()
    fingerprints = set()
    duplicates = Counter()
    largest = Counter()
    total_tokens = Counter()
    with tempfile.TemporaryDirectory(dir=base.PHASE) as tmp:
        output = Path(tmp) / dest.name
        output.mkdir()
        with (output / "provenance.jsonl").open("w") as log:
            for part in PART_NAMES:
                folder = PARTS / f"{part}-ready"
                data = Dataset.from_file(str(folder / "rows.arrow"))
                indices = []
                columns = data.select_columns(["messages", "tools", "rendered_length", "images"]).data.table
                with (folder / "provenance.jsonl").open() as source:
                    for index, line in zip(range(len(data)), source, strict=True):
                        r = json.loads(line)
                        if keep is not None and r["source"] == "envscaler" and (r["id"], r["turn"]) not in keep:
                            continue
                        if r["rendered_tokens"] != columns["rendered_length"][index].as_py():
                            raise ValueError("Row and manifest length mismatch")
                        image_refs = columns["images"][index].as_py() or []
                        entry = hashlib.sha256(columns["messages"][index].as_py().encode())
                        entry.update(dump(columns["tools"][index].as_py()).encode())
                        for image in image_refs:
                            entry.update(image["bytes"] or Path(image["path"]).read_bytes())
                        signature = entry.hexdigest()
                        if signature in fingerprints:
                            duplicates[r["source"]] += 1
                            continue
                        fingerprints.add(signature)
                        r["row_sha256"] = signature
                        indices.append(index)
                        sources[r["source"]].add(r["id"])
                        source_turns[r["source"]] += 1
                        total_tokens[r["domain"]] += r["target_tokens"]
                        largest["context"] = max(largest["context"], r["rendered_tokens"])
                        largest["response"] = max(largest["response"], r["target_tokens"])
                        conversations[r["domain"]].add((r["source"], r["id"]))
                        turns[r["domain"]] += 1
                        log.write(dump(r) + "\n")
                if indices:
                    datasets.append(data.select(indices))
        ds = DatasetDict(train=concatenate_datasets(datasets), test=load_from_disk(str(PARENT))["test"])
        ds.save_to_disk(str(output))
        summary = {
            "domains": {
                d: {
                    "conversations": len(conversations[d]),
                    "training_rows": turns[d],
                    "target_tokens": total_tokens[d],
                }
                for d in turns
            },
            "sources": {
                s: {"conversations": len(ids), "training_rows": source_turns[s]} for s, ids in sources.items()
            },
            "duplicates": dict(duplicates),
            "longest": dict(largest),
            "test_rows": len(ds["test"]),
        }
        (output / "selection.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(summary)
        if keep is not None and turns["app"] != 6000:
            raise ValueError("Expected exactly 6000 app training rows after deduplication")
        output.rename(dest)


def verify_row(item):
    row, record = item
    data = base.normalize(row)
    data["supervised_assistant_turns"] = row["supervised_assistant_turns"]
    mask, _, target_size = native_terminal_mask(data, base.native)
    batch = SelectedTargetCollator(base.native)([{**data, **mask}])
    stock = base.native.processor.stock_processor
    served = render_vlm_text(
        stock, data["history"][:-1], enable_thinking=True, add_generation_prompt=True, **vlm_row_template_kwargs(data)
    )
    ids = run_vlm_processor(stock, [served], [data["images"]], padding=False)["input_ids"][0]
    positions = (batch["labels"][0] != -100).nonzero().flatten()
    if (
        len(ids) != int(positions[0])
        or not ids.equal(batch["input_ids"][0, : len(ids)])
        or len(positions) != target_size
        or target_size != record["target_tokens"]
        or int(batch["attention_mask"].sum()) != row["rendered_length"]
        or row["rendered_length"] != record["rendered_tokens"]
    ):
        raise ValueError(
            f"Stored row failed serving and loss parity: {record['source']}/{record['id']}/{record['turn']}"
        )
    return record["domain"], target_size, bool(row["images"]), served.endswith("<|channel>thought\n")


def verify(workers, dest=DEST):
    """Reload the published Arrow data and compare every actual batch with a stock serving request."""
    ds = load_from_disk(str(dest))
    if not ds["test"].data.table.equals(load_from_disk(str(PARENT))["test"].data.table):
        raise ValueError("Historical pilot holdout differs from its parent")
    manifest = dest / "provenance.jsonl"
    rows, tokens, supplied_openers, images = Counter(), Counter(), Counter(), 0
    base.init_worker()
    with manifest.open() as stream, multiprocessing.get_context("fork").Pool(workers) as pool:
        records = (json.loads(line) for line in stream)
        for domain, size, has_image, supplied in pool.imap(
            verify_row, zip(ds["train"], records, strict=True), chunksize=8
        ):
            rows[domain] += 1
            tokens[domain] += size
            images += has_image
            supplied_openers[domain] += supplied
    domains = json.loads((dest / "selection.json").read_text())["domains"]
    if rows != {d: v["training_rows"] for d, v in domains.items()} or tokens != {
        d: v["target_tokens"] for d, v in domains.items()
    }:
        raise ValueError("Stored training rows differ from the selection totals")
    with manifest.open("rb") as stream:
        result = {
            "verified_train_rows": sum(rows.values()),
            "verified_target_tokens": sum(tokens.values()),
            "generated_thought_openers": {domain: n - supplied_openers[domain] for domain, n in rows.items()},
            "prefilled_thought_openers": dict(supplied_openers),
            "image_rows": images,
            "original_holdout_rows": len(ds["test"]),
            "provenance_sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
        }
    with tempfile.NamedTemporaryFile("w", dir=dest, delete=False) as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    Path(output.name).replace(dest / "validation.json")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=(*PART_NAMES, "combine", "verify"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--app-6k", action="store_true", help="Build or verify the 6,000-row app mix")
    args = parser.parse_args()
    if args.app_6k and args.part not in ("combine", "verify"):
        parser.error("--app-6k applies to combine and verify")
    dest = APP6K if args.app_6k else DEST
    if args.part == "combine":
        combine(dest)
    elif args.part == "verify":
        verify(args.workers, dest)
    else:
        build_part(args.part, args.workers)
