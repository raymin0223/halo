"""Score one resumable Gemma checkpoint on the same 26 standalone development items."""

import argparse
import json
import subprocess
import sys
from collections import Counter

from agent_eval import MODEL_PORT, server
from evaluate import correct, save, selected
from fetch import HERE
from panel import OUT

JOB = OUT / "jobs/sft-native-app6k-resumable"


def check_checkpoint(path, step):
    state = json.loads((path / "trainer_state.json").read_text())
    if state["global_step"] != step:
        raise ValueError(f"Unexpected trainer state at {path}")
    shards = set(json.loads((path / "model.safetensors.index.json").read_text())["weight_map"].values())
    required = {
        "optimizer_meta.pt",
        "scheduler.pt",
        "processor_config.json",
        "chat_template.jinja",
        "tokenizer.json",
        *(f"optimizer_shard_{rank:05}.pt" for rank in range(4)),
        *(f"rng_state_{rank}.pth" for rank in range(4)),
    }
    if not shards or any((path / name).stat().st_size == 0 for name in shards | required):
        raise ValueError(f"Incomplete checkpoint at {path}")


def evaluate(step):
    checkpoint = OUT / "checkpoints-native-app6k-resumable" / f"checkpoint-{step}"
    check_checkpoint(checkpoint, step)
    rows = selected("quick")
    counts = Counter(row["source"] for row in rows)
    if counts != {"aime": 4, "mmlu": 14, "screenspot": 8}:
        raise ValueError(f"Unexpected quick panel: {counts}")
    name = f"sft-native-app6k-resumable-step{step}"
    with server(checkpoint.resolve(), name, MODEL_PORT, "0,1,2,3", JOB / f"model-server-{step}.log", images=True):
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(HERE / "panel_http.py"),
                "--base-url",
                f"http://127.0.0.1:{MODEL_PORT}/v1",
                "--model",
                name,
                "--checkpoint",
                str(checkpoint),
                "--panel",
                "quick",
                "--name",
                name,
                "--workers",
                "26",
            ],
            check=True,
        )
    refs = {
        r["id"]: r["answer"] for line in (OUT / "references.jsonl").read_text().splitlines() if (r := json.loads(line))
    }
    report = {}
    for label, filename in (
        ("base", "base-5shot-b200-32k-confirmation-extended.json"),
        ("previous_sft", "sft-6400-3ep-step600-extended.json"),
        ("candidate", f"{name}-quick.json"),
    ):
        data = json.loads((OUT / "runs" / filename).read_text())
        if label == "candidate" and set(data["predictions"]) != {r["id"] for r in rows}:
            raise ValueError("The quick panel did not finish")
        scores = {}
        for row in rows:
            source, uid = row["source"], row["id"]
            hit_output_limit = data["token_usage"][uid]["hit_output_limit"]
            scores.setdefault(source, Counter()).update(
                total=1,
                correct=int(
                    correct(
                        source,
                        data["predictions"][uid],
                        refs[uid],
                        mmlu_pro_extraction=True,
                        finish_reason="length" if hit_output_limit else "stop",
                    )
                ),
                output_limit=int(hit_output_limit),
            )
        report[label] = scores
    save(JOB / f"quick-comparison-{step}.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int)
    evaluate(parser.parse_args().step)
