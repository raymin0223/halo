"""Reserve AgentHop tasks and run the authors' seven-tool benchmark against a local model."""

# ruff: noqa: PLC0415, T201
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import urlopen

RECIPE = Path(__file__).resolve().parents[1]
PRIVATE = RECIPE.parents[1] / "private_record"
DATA = PRIVATE / "sources/agenthop"
DATA_REV = "24e7076425ead02de2f858d8963846dc981ef9e3"
QA_HASH = "02ae03d17fa6d6d4c813bcea774eee99b768663764f4fe27f71739df9f60e62c"
CODE_REV = "419407e1b06f95f6baa0a6d2c12da43fc53045c2"
CODE = PRIVATE / "sources/agenthop-harness" / CODE_REV
CODE_FILES = {
    "data_loader.py": "8b6d18235cb6cefb21284dfd7e8d40d9eceaac6981f01ae15de25a4034889cf7",
    "testbed/harness.py": "feca15851e88c444fdc6b235d53e7b6c2759aa6bcd8cc50b4102c95c19e0d9f2",
    "testbed/tools.py": "99b21367fa7cdd5c7276dd9cdfd56e442778d7fb17934d22de3e552e317dd6b9",
    "testbed/evaluate.py": "244ff15d76c4f9f4c7b3ba4909877a24a56fd043f77dffbc563885e4b4ee19c3",
    "testbed/pricing.py": "0fabfd7dd3726e1cf80bc9b7a7f30559047f6e779f936d8306d7688a8cb70edd",
}
LABEL_HASH = "59489c34fe4e3a870f4424edbfe33aba2914b05b484f3eb6c1fbaa465883f13a"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch_checked(path, url, expected):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            with urlopen(url, timeout=90) as src, tmp.open("wb") as dst:
                while block := src.read(1 << 20):
                    dst.write(block)
            if sha(tmp) != expected:
                raise ValueError(f"Upstream digest mismatch: {path.name}")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    if sha(path) != expected:
        raise ValueError(f"Local digest mismatch: {path}")


def prepare():
    """Reserve distinct seed, target, and bridge paper IDs across both panels."""
    source = DATA / "qa/full.jsonl"
    if sha(source) != QA_HASH:
        raise ValueError("AgentHop QA revision mismatch")
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    rows.sort(key=lambda r: hashlib.sha256(f"42/{r['id']}".encode()).digest())
    compare, blind, used = [], [], set()
    for kind in ("single-target", "multi-target"):
        chosen = []
        for row in rows:
            seed = row["seed_paper_id"]
            evidence = {seed, *row["gold_paper_ids"], *row["bridge_paper_ids"]}
            if row["question_type"] == kind and seed and used.isdisjoint(evidence):
                chosen.append({"id": row["id"], "group": seed, "question_type": kind, "revision": DATA_REV})
                used.update(evidence)
                if len(chosen) == 64:
                    break
        if len(chosen) != 64:
            raise ValueError(f"Insufficient distinct AgentHop seeds for {kind}")
        compare.extend(chosen[:32])
        blind.extend(chosen[32:])
    return compare, blind


def setup():
    source = json.loads((RECIPE / "sources.json").read_text())["agenthop"]
    if source["revision"] != DATA_REV:
        raise ValueError("AgentHop source revisions disagree")
    data_url = f"https://huggingface.co/datasets/nlpai-lab/agenthop/resolve/{DATA_REV}"
    for name, meta in source["files"].items():
        fetch_checked(DATA / name, f"{data_url}/{name}", meta.get("sha256", QA_HASH))
    name = "audit/recall_labels.jsonl"
    fetch_checked(DATA / name, f"{data_url}/{name}", LABEL_HASH)
    for name, checksum in CODE_FILES.items():
        fetch_checked(CODE / name, f"https://raw.githubusercontent.com/JohnnyNLP/agenthop/{CODE_REV}/{name}", checksum)


def save(path, obj):
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(obj, f, ensure_ascii=False, sort_keys=True)
            f.write("\n")
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


async def run(output, model, base_url, workers=16, *, panel=None, seed=42):
    from openai import AsyncOpenAI

    endpoint = urlsplit(base_url)
    if endpoint.hostname not in ("localhost", "127.0.0.1", "::1") or endpoint.scheme not in ("http", "https"):
        raise ValueError("Supply the loopback OpenAI-compatible model endpoint.")
    setup()
    sys.path[:0] = [str(CODE), str(CODE / "testbed")]
    from data_loader import load_agenthop
    from testbed import evaluate, harness

    compare = prepare()[0] if panel is None else panel
    cfg = harness.HarnessConfig(
        model=model,
        workers=workers,
        api_key="local",
        base_url=base_url,
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        max_tokens=32768,
        budget=30,
        max_turns=20,
        max_total_tokens=200000,
    )
    protocol = {**asdict(cfg), "disabled_tools": list(cfg.disabled_tools)}
    del protocol["api_key"]
    protocol.update(
        seed=seed,
        thinking=True,
        ids=[r["id"] for r in compare],
        checkpoint=os.environ.get("HALO_EVAL_CHECKPOINT_SHA256"),
        dataset=DATA_REV,
        harness=CODE_REV,
        adapter=sha(Path(__file__)),
    )
    if not protocol["checkpoint"]:
        raise ValueError("Set HALO_EVAL_CHECKPOINT_SHA256 to the identity of the served checkpoint.")
    async with AsyncOpenAI(api_key="local", base_url=base_url, max_retries=0, timeout=30) as probe:
        info = next((entry for entry in (await probe.models.list()).data if entry.id == model), None)
        if info is None:
            raise ValueError(f"Endpoint does not serve {model}")
        protocol["served_context_tokens"] = getattr(info, "max_model_len", None)
    config_path = output / "protocol.json"
    if config_path.exists():
        saved = json.loads(config_path.read_text())
        if saved != protocol:
            review = output / "recovery/compatible-adapters.json"
            approved = json.loads(review.read_text()) if review.exists() else {}
            if (
                approved.get("recorded_sha256") != saved.get("adapter")
                or approved.get("resumed_sha256") != protocol["adapter"]
                or saved != {**protocol, "adapter": saved.get("adapter")}
            ):
                raise ValueError("Existing AgentHop run uses different settings, weights, or questions.")
    else:
        save(config_path, protocol)
    samples = {s["id"]: s for s in load_agenthop(DATA) if s["id"] in protocol["ids"]}
    labels = evaluate.load_recall_labels(DATA)
    if len(samples) != len(compare) or set(samples) - labels.keys():
        raise ValueError("Incomplete AgentHop sample or annotation coverage")
    item_dir = output / "trajectories"
    item_dir.mkdir(exist_ok=True)
    gate = asyncio.Semaphore(workers)
    done = 0
    schemas = harness._make_openai_tools(cfg.strategy, cfg.disabled_tools)
    async with AsyncOpenAI(api_key="local", base_url=base_url, max_retries=0, timeout=1800) as client:
        # Upstream exposes top-k but has no per-request controls for Gemma thinking or the seed.
        async def local_chat(messages, config):
            return await client.chat.completions.create(
                model=config.model,
                messages=messages,
                tools=schemas,
                temperature=config.temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                seed=seed,
                extra_body={"top_k": config.top_k, "chat_template_kwargs": {"enable_thinking": True}},
            )

        harness.call_openai_async = local_chat

        async def episode(task):
            nonlocal done
            item = task["id"]
            path = item_dir / f"{item}.json"
            failed = item_dir / f"{item}.error.json"
            if path.exists():
                trajectory = json.loads(path.read_text())
            else:
                trajectory = json.loads(failed.read_text()) if failed.exists() else {}
                # Old adapters rejected a recovered API error even after a native answer or budget termination.
                completed = {"answer", "max_turns", "budget", "token_limit"}
                if trajectory.get("terminated_by") not in completed:
                    async with gate:
                        trajectory = asdict(await harness.run_sample(samples[item], cfg))
                if trajectory["terminated_by"] not in completed:
                    save(failed, trajectory)
                    raise RuntimeError(f"AgentHop endpoint failure at {item}. Inspect the .error.json and resume.")
                if trajectory["sample_id"] != item or trajectory["model"] != model:
                    raise ValueError(f"Mismatched AgentHop trajectory at {item}")
                save(path, trajectory)
            done += 1
            print(f"AgentHop {done}/{len(compare)} {item}", flush=True)
            if trajectory["sample_id"] != item or trajectory["model"] != model:
                raise ValueError(f"Mismatched AgentHop trajectory: {path}")
            return trajectory

        trajectories = await asyncio.gather(*(episode(task) for task in compare), return_exceptions=True)
        failures = {
            task["id"]: failure
            for task, failure in zip(compare, trajectories, strict=True)
            if isinstance(failure, BaseException)
        }
        if failures:
            raise RuntimeError(f"Incomplete AgentHop tasks: {sorted(failures)}") from next(iter(failures.values()))
    report = evaluate.build_evaluation(trajectories, samples, labels, protocol, QA_HASH)
    save(output / "official-report.json", report)
    total = len(trajectories)
    scores = {t["sample_id"]: int(t["is_correct"]) for t in trajectories}
    if sum(scores.values()) != report["correct"] or report["total"] != len(compare):
        raise ValueError("AgentHop coverage or native scores differ")
    save(
        output / "scores.json",
        {
            "scores": scores,
            "metrics": {
                "accuracy": sum(scores.values()) / total,
                "submission_rate": sum(t["terminated_by"] == "answer" for t in trajectories) / total,
            },
            "usage": {"generated_tokens": sum(t["total_completion_tokens"] for t in trajectories)},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup")
    cli = sub.add_parser("run")
    cli.add_argument("--workers", type=int, choices=range(1, 65), default=16, metavar="1..64")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--model", required=True)
    cli.add_argument("--base-url", required=True)
    args = parser.parse_args()
    if args.command == "setup":
        setup()
    else:
        args.output.mkdir(exist_ok=True, parents=True)
        with (args.output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            asyncio.run(run(args.output, args.model, args.base_url, args.workers))
