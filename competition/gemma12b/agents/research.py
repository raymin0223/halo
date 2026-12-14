"""Reserve AgentHop tasks and run the authors' seven-tool benchmark against a local model."""

# ruff: noqa: PLC0415, T201
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import FunctionType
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
DEFAULT_TOOL_BUDGET = 30
SECTION_MODES = ("label", "strict")
DEFAULT_SECTION_MODE = "label"
LEGACY_STRICT_ADAPTER = "59755a70d20beceed3d007c7d8a24d00a6eb9266b95955de35b16a36f1ed4a23"
# This adapter used the same requests and grading with a fixed 30-point budget.
FIXED_BUDGET_ADAPTER = "3cbe3e6885f9ee223141a618c5f5083213ecf41aebb6d050824f46c4a5eb94a0"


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


def resolve_section(section, sections, tools):
    """Preserve native matches. Only translate a complete label from this paper's own list."""
    match = re.fullmatch(r"\(([A-Z]{1,3})\) (.+)", section) if isinstance(section, str) else None
    if match:
        alias, header = match.groups()
        index = tools._alias_to_index(alias)
        if (
            0 <= index < len(sections)
            and sections[index].get("header") == header
            and tools._match_section(section, sections) is None
            and tools._match_section(alias, sections) == index
        ):
            return alias
    return section


def sample_runner(harness, tools, chat, section_mode):
    """Bind the pinned runner's two dependencies locally so parallel trials cannot affect one another."""
    if section_mode not in SECTION_MODES:
        raise ValueError(f"Unknown AgentHop section mode: {section_mode}")

    class DisplayLabelTools(tools.AgentHopTools):
        def read_section(self, paper_id, section):
            sections = (self._get_content(paper_id) or {}).get("sections", [])
            return super().read_section(paper_id, resolve_section(section, sections, tools))

    # The pinned harness looks these up as module globals. Keep its tool dispatch,
    # raw call arguments, point charges, stopping rules and answer grading intact.
    native = harness.run_sample
    scope = dict(native.__globals__, call_openai_async=chat)
    if section_mode == "label":
        scope["AgentHopTools"] = DisplayLabelTools
    return FunctionType(native.__code__, scope, native.__name__, native.__defaults__, native.__closure__)


async def run(
    output,
    model,
    base_url,
    workers=16,
    *,
    panel=None,
    seed=42,
    tool_budget=DEFAULT_TOOL_BUDGET,
    section_mode=DEFAULT_SECTION_MODE,
):
    from openai import AsyncOpenAI

    if section_mode not in SECTION_MODES:
        raise ValueError(f"Unknown AgentHop section mode: {section_mode}")
    if type(tool_budget) is not int or tool_budget < 1:
        raise ValueError("Research tool budget must be a positive integer.")
    endpoint = urlsplit(base_url)
    if endpoint.hostname not in ("localhost", "127.0.0.1", "::1") or endpoint.scheme not in ("http", "https"):
        raise ValueError("Supply the loopback OpenAI-compatible model endpoint.")
    setup()
    sys.path[:0] = [str(CODE), str(CODE / "testbed")]
    import tools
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
        budget=tool_budget,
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
        section_mode=section_mode,
    )
    if not protocol["checkpoint"]:
        raise ValueError("Set HALO_EVAL_CHECKPOINT_SHA256 to the identity of the served checkpoint.")
    async with AsyncOpenAI(api_key="local", base_url=base_url, max_retries=0, timeout=30) as probe:
        info = next((entry for entry in (await probe.models.list()).data if entry.id == model), None)
        if info is None:
            raise ValueError(f"Endpoint does not serve {model}")
        protocol["served_context_tokens"] = getattr(info, "max_model_len", None)
    config_path = output / "protocol.json"
    item_dir = output / "trajectories"
    if config_path.exists():
        saved = json.loads(config_path.read_text())
        if saved.setdefault("section_mode", "strict") != section_mode:
            raise ValueError("AgentHop section mode changed. Choose a fresh output directory.")
        if saved != protocol:
            review = output / "recovery/compatible-adapters.json"
            approved = json.loads(review.read_text()) if review.exists() else {}
            saved_adapter = saved.get("adapter")
            fixed_budget_compatible = tool_budget == DEFAULT_TOOL_BUDGET and (
                saved_adapter == FIXED_BUDGET_ADAPTER
                or (
                    approved.get("recorded_sha256") == saved_adapter
                    and approved.get("resumed_sha256") == FIXED_BUDGET_ADAPTER
                )
            )
            explicitly_approved = (
                approved.get("recorded_sha256") == saved_adapter
                and approved.get("resumed_sha256") == protocol["adapter"]
            )
            legacy = section_mode == "strict" and saved_adapter == LEGACY_STRICT_ADAPTER
            compatible = fixed_budget_compatible or explicitly_approved or legacy
            if not compatible or saved != {**protocol, "adapter": saved_adapter}:
                raise ValueError("Existing AgentHop run uses different settings, weights, or questions.")
    else:
        if any(item_dir.glob("*.json")):
            raise ValueError("Existing AgentHop trajectories require their original protocol.")
        save(config_path, protocol)
    samples = {s["id"]: s for s in load_agenthop(DATA) if s["id"] in protocol["ids"]}
    labels = evaluate.load_recall_labels(DATA)
    if len(samples) != len(compare) or set(samples) - labels.keys():
        raise ValueError("Incomplete AgentHop sample or annotation coverage")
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

        run_sample = sample_runner(harness, tools, local_chat, section_mode)

        async def episode(task):
            nonlocal done
            item = task["id"]
            path = item_dir / f"{item}.json"
            failed = item_dir / f"{item}.error.json"
            cached = path.exists()
            if cached:
                trajectory = json.loads(path.read_text())
            else:
                trajectory = json.loads(failed.read_text()) if failed.exists() else {}
                # Old adapters rejected a recovered API error even after a native answer or budget termination.
                completed = {"answer", "max_turns", "budget", "token_limit"}
                if trajectory.get("terminated_by") not in completed:
                    async with gate:
                        trajectory = asdict(await run_sample(samples[item], cfg))
                if trajectory["terminated_by"] not in completed:
                    save(failed, trajectory)
                    raise RuntimeError(f"AgentHop endpoint failure at {item}. Inspect the .error.json and resume.")
            if (
                trajectory["sample_id"] != item
                or trajectory["model"] != model
                or trajectory["budget_total"] != tool_budget
            ):
                raise ValueError(f"Mismatched AgentHop trajectory or tool budget: {path}")
            if not cached:
                save(path, trajectory)
            done += 1
            print(f"AgentHop {done}/{len(compare)} {item}", flush=True)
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
    name = "official-report.json" if section_mode == "strict" else "label-report.json"
    save(output / name, {**report, "section_mode": section_mode})
    total = len(trajectories)
    scores = {t["sample_id"]: int(t["is_correct"]) for t in trajectories}
    if sum(scores.values()) != report["correct"] or report["total"] != len(compare):
        raise ValueError("AgentHop coverage or native scores differ")
    save(
        output / "scores.json",
        {
            "scores": scores,
            "section_mode": section_mode,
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
    cli.add_argument("--tool-budget", type=int, default=DEFAULT_TOOL_BUDGET, help="Tool points per AgentHop question")
    cli.add_argument("--research-section-mode", choices=SECTION_MODES, default=DEFAULT_SECTION_MODE)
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
            asyncio.run(
                run(
                    args.output,
                    args.model,
                    args.base_url,
                    args.workers,
                    tool_budget=args.tool_budget,
                    section_mode=args.research_section_mode,
                )
            )
