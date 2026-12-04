"""Build the next SFT train split from selected assistant turns with a native Gemma thought."""

import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

from datasets import DatasetDict, load_from_disk

from competition.gemma12b.sft_targets import _selection
from competition.gemma12b.sft_thinking import canonical_assistant

PHASE = Path(__file__).resolve().parents[2] / "private_record/phase1"


def main():
    source = PHASE / "sft-6400"
    dest = PHASE / "sft-thought-only"
    parent = load_from_disk(str(source))
    manifest = [json.loads(line) for line in (source / "provenance.jsonl").read_text().splitlines()]
    train = parent["train"].select_columns(["messages", "supervised_assistant_turns"])
    train_manifest = [entry for entry in manifest if entry["split"] == "train"]
    keep, records = [], []
    for index, (row, entry) in enumerate(zip(train, train_manifest, strict=True)):
        blob = row["messages"]
        if hashlib.sha256(blob.encode()).hexdigest() != entry["messages_sha256"]:
            raise ValueError(f"Unexpected message digest at training row {index}")
        replies = [msg for msg in json.loads(blob) if msg["role"] == "assistant"]
        selected = _selection(row, len(replies))
        thoughts = [bool(canonical_assistant(replies[i]).get("reasoning")) for i in selected]
        if len(thoughts) != entry["target_turns"] or not thoughts:
            raise ValueError(f"Unexpected target count at training row {index}")
        if any(thoughts) and not all(thoughts):
            raise ValueError(f"Mixed targets need a new turn mask at training row {index}")
        if all(thoughts):
            keep.append(index)
            records.append(entry)

    summary = {
        "parent": source.name,
        "train_rows": len(keep),
        "target_turns": sum(r["target_turns"] for r in records),
        "dropped_train_rows": len(train) - len(keep),
        "sources": dict(Counter(r["source"] for r in records)),
        "domains": dict(Counter(r["domain"] for r in records)),
        "test_rows": len(parent["test"]),
    }
    records.extend(r for r in manifest if r["split"] == "test")
    provenance = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    if dest.exists():
        if json.loads((dest / "selection.json").read_text()) != summary or (
            dest / "provenance.jsonl"
        ).read_text() != provenance:
            raise ValueError("The existing selection differs from the source")
        return
    with tempfile.TemporaryDirectory(dir=PHASE, prefix=".thought-selection-") as scratch:
        output = Path(scratch) / dest.name
        data = DatasetDict(train=parent["train"].select(keep), test=parent["test"])
        data.save_to_disk(str(output))
        (output / "selection.json").write_text(json.dumps(summary, indent=2) + "\n")
        (output / "provenance.jsonl").write_text(provenance)
        output.rename(dest)


if __name__ == "__main__":
    main()
