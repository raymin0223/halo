"""Exercise the real Halo VLM row mapper and completion-only collator on CPU."""

# ruff: noqa: T201
# CLI output.

import json
from collections import Counter

import torch
from datasets import load_from_disk
from fetch import directory
from panel import OUT, digest, read_lines
from transformers import AutoConfig, AutoProcessor, GenerationConfig

from halo.data.collators.vlm import VLMDataCollator
from halo.data.pipeline.vlm_rows import build_vlm_row_processor


def batches(processor, split):
    base = directory("model")
    collate = VLMDataCollator(
        processor,
        processor.tokenizer,
        8192,
        train_on_completions_only=True,
        response_prompt_template="<|turn>model\n",
        model_config=AutoConfig.from_pretrained(base),
        generation_config=GenerationConfig.from_pretrained(base),
    )
    transform = build_vlm_row_processor("messages", images_field="images")
    audit = {r["group"]: r for r in read_lines(OUT / "sft-provenance.jsonl") if r["split"] == split}
    dataset = load_from_disk(str(OUT / "sft"))[split]
    if len(audit) != len(dataset):
        raise ValueError("Provenance and dataset sizes disagree")
    for r in dataset:
        meta = audit.pop(r["group"])
        if digest(r["messages"]) != meta["content_sha256"]:
            raise ValueError(f"Demonstration changed: {r['group']}")
        batch = collate([transform(r)])
        labels = batch["labels"][0]
        targets = labels != -100
        ids = batch["input_ids"][0]
        marker = processor.tokenizer.encode("<|turn>model\n", add_special_tokens=False)
        starts = (ids.unfold(0, len(marker), 1) == torch.tensor(marker)).all(-1).nonzero().flatten()
        if len(starts) != 1 or targets[: int(starts[0])].any() or not targets[int(starts[0]) + len(marker) :].any():
            raise ValueError(f"Incorrect completion boundary for {r['group']}")
        if not torch.equal(ids[targets], labels[targets]) or any(
            (labels == token).any() for token in collate.image_token_ids
        ):
            raise ValueError(f"Incorrect image or text labels for {r['group']}")
        yield meta, batch


if __name__ == "__main__":
    processor = AutoProcessor.from_pretrained(directory("model"), local_files_only=True)
    seen = {r["group"] for r in read_lines(OUT / "panel.jsonl")}
    counts, tokens = Counter(), Counter()
    for split in ("train", "test"):
        for meta, batch in batches(processor, split):
            ids = {meta["group"]}
            if meta["image_sha256"]:
                ids.add(meta["image_sha256"])
            if seen & ids:
                raise ValueError(f"Duplicate group or image in {split}")
            seen.update(ids)
            counts[split] += 1
            tokens[split] += int((batch["labels"] != -100).sum())
    print(json.dumps({"checked_rows": counts, "supervised_tokens": tokens}))
