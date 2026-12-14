"""Compare stock E4B IT and Inkling v6 on the complete Dev v3.0 agent panel."""

import argparse
import fcntl
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from competition.gemma12b import dev_dataset as dev
from competition.gemma12b import oprd_quick_eval as quick
from competition.gemma12b.agents import app, research, support
from competition.gemma12b.agents.serving import selected_eval_lock_path, server
from competition.gemma12b.looped.inkling_layout import DIFFERENTIAL_CONFIG
from competition.gemma12b.native_e4b import STOCK_E4B_ARCHITECTURE
from competition.gemma12b.reproduce.export_model import FILES

# The native evaluation scripts import their siblings from the recipe directory.
sys.path.insert(0, str(quick.HERE))
from agent_eval import MODEL_PORT, USER_PORT, python_for  # noqa: E402
from evaluate import save, weights_digest  # noqa: E402
from fetch import ASSETS, SOURCES, directory  # noqa: E402
from run_selected_evals import BASE_WEIGHTS, RUNS, sha  # noqa: E402

STOCK_ID = "google/gemma-4-E4B-it"
STOCK = ASSETS / "models/gemma-4-E4B-it"
STOCK_WEIGHTS = "93bc1cfd4d0b203aaa461ec033a2dfd31d2c44765d1598f51f9eca2e8d697e86"
SEEDS = (42, 43, 44)
PORTS = {"base": MODEL_PORT, "p1": USER_PORT + 1, "p2": USER_PORT + 2}
PROMPT = quick.support_prompt.guidance_identity()
IMPLEMENTATIONS = (
    "reproduce/evaluate_v6.py",
    "reproduce/export_model.py",
    "oprd_quick_eval.py",
    "dev_dataset.py",
    "agent_eval.py",
    "mixed_rl/support_prompt.py",
    "agents/serve.sh",
    "agents/serving.py",
    "agents/support.py",
    "agents/research.py",
    "agents/app.py",
    "agents/app_react.py",
    "agents/appworld_world.py",
    "agents/run_app_react.py",
    "looped/vllm_serve.sh",
    "looped/inkling_layout.py",
    "looped/loop_readers.py",
    "looped/vllm_plugin/vllm_looped_gemma.py",
    "looped/vllm_plugin/split_reader_kernels.py",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--checkpoint", type=Path, help="Local v6 checkpoint, or stock E4B with --seed or --single")
    target.add_argument("--model", help="Public Hugging Face model ID for a single --seed trial")
    parser.add_argument("--revision", help="Hugging Face revision for a submitted model")
    parser.add_argument(
        "--output", type=Path, required=True, help="Fresh directory, or matching interrupted evaluation"
    )
    parser.add_argument("--single", action="store_true", help="Only score --checkpoint, without a separate baseline")
    parser.add_argument("--depths", type=int, choices=(1, 2), nargs="+", help="Default: all supported depths")
    trials = parser.add_mutually_exclusive_group()
    trials.add_argument("--seed", type=int, help="Score one model once, using depth 1 for stock E4B or depth 2 for v6")
    trials.add_argument(
        "--seeds", type=int, nargs="+", default=list(SEEDS), help="Matched trial seeds (default: 42 43 44)"
    )
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3], help="Device indices, customer GPU last")
    parser.add_argument(
        "--appworld-mode",
        choices=quick.APPWORLD_PROMPTS,
        default=quick.DEFAULT_APPWORLD_MODE,
        help="AppWorld demonstration and date handling for every model (fixed or original)",
    )
    parser.add_argument(
        "--research-section-mode",
        choices=research.SECTION_MODES,
        default=research.DEFAULT_SECTION_MODE,
        help="AgentHop section identifiers for every model in this comparison (label or strict)",
    )
    parser.add_argument("--preflight", action="store_true", help="Check paths and panel without opening GPU servers")
    args = parser.parse_args(argv)
    if args.seed is not None:
        if args.depths is not None:
            parser.error("--seed selects the model depth automatically. For a depth study use --seeds and --depths.")
        args.single = True
        args.seeds = [args.seed]
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0 or max(args.seeds) >= 2**32:
        parser.error("Seeds must be distinct unsigned 32-bit integers")
    if args.depths and len(set(args.depths)) != len(args.depths):
        parser.error("Depths must be unique")
    if len(args.gpus) < 2 or min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus):
        parser.error("Use at least two distinct nonnegative GPU indices")
    if args.revision and args.model in (None, STOCK_ID):
        parser.error(
            "--revision applies only to the submitted Hub model. The original model uses the pinned snapshot."
        )
    if args.model is not None:
        if args.seed is None:
            parser.error("--model requires exactly one --seed")
        if args.model == STOCK_ID:
            args.checkpoint = STOCK
        else:
            from huggingface_hub import snapshot_download  # noqa: PLC0415

            args.checkpoint = Path(
                snapshot_download(
                    repo_id=args.model,
                    revision=args.revision,
                    token=False,
                    allow_patterns=list(FILES),
                    local_files_only=args.preflight,
                )
            )
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.output = args.output.resolve()
    return args


def select_models(args):
    arch, layout, context, layers, shared, recurrent, maximum = quick.model_layout(args.checkpoint)
    if arch == STOCK_E4B_ARCHITECTURE:
        if not args.single or args.depths not in (None, [1]):
            raise ValueError("Stock E4B requires --single and supports only depth 1")
        return {"base": (args.checkpoint, 1)}
    config = quick.read(args.checkpoint / "config.json")
    if (
        arch != "LoopedGemma4E4BForConditionalGeneration"
        or (layout, context, layers, shared, recurrent, maximum) != ("split_qkv", 131072, 42, 18, 18, 2)
        or type(config.get("loop_gate_rank")) is not int
        or config["loop_gate_rank"] < 1
        or config.get("inkling_arch_version") != "6.0"
        or any(config.get(k) != v for k, v in DIFFERENTIAL_CONFIG.items())
    ):
        raise ValueError("Expected an Inkling v6.0 E4B checkpoint with differential attention")
    models = {} if args.single else {"base": (STOCK.resolve(strict=True), 1)}
    depths = (2,) if args.seed is not None else (args.depths or (1, 2))
    models.update({f"p{depth}": (args.checkpoint, depth) for depth in depths})
    return models


def check_assets(rows):
    for key in quick.DOMAINS:
        python_for(key)
    required = [
        ASSETS / ".venv-agent-serve/bin/vllm",
        app.STORE / "data/datasets/train.txt",
        app.STORE / "react-a072b7a/instructions.txt",
        *(app.STORE / "data/tasks" / row["id"] / "specs.json" for row in rows["app"]),
        *(support.UPSTREAM / "data/tau2/domains" / d / "tasks.json" for d in {r["domain"] for r in rows["support"]}),
        *(research.DATA / name for name in SOURCES["agenthop"]["files"]),
        research.DATA / "audit/recall_labels.jsonl",
        *(research.CODE / name for name in research.CODE_FILES),
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    for split in app.SPLIT_HASHES:
        app.split_ids(split)


def build_plan(args, models, panel_hash, rows):
    check_assets(rows)
    customer = directory("model").resolve(strict=True)
    if quick.model_layout(STOCK)[0] != STOCK_E4B_ARCHITECTURE:
        raise ValueError("The serving tokenizer and config must come from stock E4B")
    settings = (
        "config.json",
        "chat_template.jinja",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    )
    plan = {
        "panel": dev.V3_NAME,
        "panel_sha256": panel_hash,
        "task_ids": {k: [r["id"] for r in v] for k, v in rows.items()},
        "scored_episodes": len(models) * len(args.seeds) * sum(map(len, rows.values())),
        "seeds": args.seeds,
        "models": {
            k: {"checkpoint": str(p), "depth": d, "config_sha256": sha(p / "config.json")}
            for k, (p, d) in models.items()
        },
        "customer": str(customer),
        "tokenizer_and_config_sha256": {
            name: {f: sha(p / f) for f in settings} for name, p in (("stock", STOCK), ("customer", customer))
        },
        "sampling": quick.SAMPLING,
        "customer_seed": 42,
        "support_agent_prompt": PROMPT,
        "support_customer_max_output_tokens": dev.SUPPORT_CUSTOMER_MAX_OUTPUT_TOKENS,
        "research_tool_budget": dev.V3_RESEARCH_TOOL_BUDGET,
        "research_section_mode": args.research_section_mode,
        "appworld_mode": args.appworld_mode,
        "appworld_prompt_sha256": quick.APPWORLD_PROMPTS[args.appworld_mode],
        "research_cached_prompt_accounting": True,
        "appworld_max_episode_output_tokens": dev.APPWORLD_MAX_EPISODE_OUTPUT_TOKENS,
        "gpus": args.gpus,
        "sequences_per_replica": quick.DEV_V2_CONCURRENCY,
        "gpu_memory_utilization": float(os.getenv("HALO_EVAL_GPU_MEMORY_UTILIZATION", "0.80")),
        "implementations_sha256": {name: sha(quick.HERE / name) for name in IMPLEMENTATIONS},
    }
    for path in {p for p, _ in models.values()} | {customer}:
        index = path / "model.safetensors.index.json"
        shards = set(quick.read(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
        if not shards or any(not (path / name).is_file() for name in shards):
            raise ValueError(f"Missing weights under {path}")
    if not args.preflight:
        digests = {weights: weights_digest(weights) for weights in {p for p, _ in models.values()}}
        if "base" in models and digests[models["base"][0]] != STOCK_WEIGHTS:
            raise ValueError("Baseline weights do not match the original E4B IT snapshot")
        if weights_digest(customer) != BASE_WEIGHTS:
            raise ValueError("Expected the frozen Gemma 4 12B IT customer")
        plan["customer_weights_sha256"] = BASE_WEIGHTS
        for label, (path, _) in models.items():
            plan["models"][label]["weights_sha256"] = digests[path]
    return plan


def native_lengths(folder, rows, scores, seed, digest, model, section_mode, appworld_mode):
    """Match native evidence to each score and sum assistant completion tokens over the episode."""
    totals = {}
    for key, items in rows.items():
        root = folder / f"seed-{seed}" / key
        protocol = quick.read(root / ("support-protocol.json" if key == "support" else "protocol.json"))
        if protocol["seed"] != seed or protocol["checkpoint" if key == "research" else "checkpoint_sha256"] != digest:
            raise ValueError(f"Wrong seed or weights at {root}")
        alias = protocol["agent"]["id"] if key == "support" else protocol["model"]
        if alias != model:
            raise ValueError(f"Wrong served model or depth at {root}")
        if key == "support":
            if (
                protocol["support_agent_prompt"] != PROMPT
                or protocol["llm_args"]["simulator"]["max_tokens"] != dev.SUPPORT_CUSTOMER_MAX_OUTPUT_TOKENS
                or protocol["panel_digest"] != support.sha(items)
            ):
                raise ValueError("Unexpected support protocol")
        elif protocol["ids"] != [row["id"] for row in items]:
            raise ValueError(f"Unexpected {key} tasks")
        elif key == "research" and protocol["budget"] != dev.V3_RESEARCH_TOOL_BUDGET:
            raise ValueError("Unexpected AgentHop tool budget")
        elif key == "research" and protocol.get("section_mode", "strict") != section_mode:
            raise ValueError("Unexpected AgentHop section mode")
        elif key == "app" and protocol["max_episode_output_tokens"] != dev.APPWORLD_MAX_EPISODE_OUTPUT_TOKENS:
            raise ValueError("Unexpected AppWorld episode budget")
        elif key == "app" and (
            protocol.get("appworld_mode") != appworld_mode
            or protocol.get("prompt_sha256") != quick.APPWORLD_PROMPTS[appworld_mode]
        ):
            raise ValueError("Unexpected AppWorld prompt or mode")
        total = 0
        for row in items:
            uid = row["id"]
            if key == "support":
                episode = quick.read(root / "support-trials" / f"{support.sha(uid)}.json")
                if episode["seed"] != seed or episode["task_id"] != row["task_id"]:
                    raise ValueError(f"Unexpected support trial for {uid}")
                score = episode["reward_info"]["reward"]
                tokens = 0
                for index, msg in enumerate(episode["messages"]):
                    # The harness adds a scripted greeting before the first customer message.
                    if msg["role"] != "assistant" or (index == 0 and msg.get("usage") is None):
                        continue
                    count = (msg.get("usage") or {}).get("completion_tokens")
                    if type(count) is not int or count < 0:
                        raise ValueError(f"Missing or invalid assistant usage for {uid}")
                    tokens += count
            elif key == "research":
                episode = quick.read(root / "trajectories" / f"{uid}.json")
                if episode["sample_id"] != uid or episode["model"] != protocol["model"]:
                    raise ValueError(f"Unexpected AgentHop trajectory for {uid}")
                score, tokens = episode["is_correct"], episode["total_completion_tokens"]
            else:
                episode = quick.read(root / "tasks" / f"{uid}.json")
                if (
                    episode["id"] != uid
                    or episode.get("appworld_mode") != appworld_mode
                    or episode.get("prompt_sha256") != protocol["prompt_sha256"]
                ):
                    raise ValueError(f"Unexpected AppWorld episode for {uid}")
                score, tokens = episode["score"], episode["output_tokens"]
            if scores[key][uid] != score or type(tokens) is not int or tokens < 0:
                raise ValueError(f"Native result or length does not match {uid}")
            total += tokens
        totals[key] = total
    return totals


def aggregate(trials):
    """Pool one attempt per task per seed. Keep the three support categories equally weighted for macro."""
    pooled = {}
    for key in quick.DOMAINS:
        records = [outcome[key] for outcome in trials.values()]
        correct = sum(r["correct"] for r in records)
        episodes = sum(r["tasks"] for r in records)
        pooled[key] = {
            "correct": correct,
            "episodes": episodes,
            "mean_pass_at_1": correct / episodes,
            "mean_completion_tokens": sum(r["completion_tokens"] for r in records) / episodes,
        }
        if key == "support":
            pooled[key]["micro_success_at_1"] = correct / episodes
            pooled[key]["macro_success_at_1"] = sum(r["macro_success_at_1"] for r in records) / len(records)
    return pooled


def score_arm(label, spec, seed, folder, devices, rows, section_mode, appworld_mode):
    digest, depth = spec["weights_sha256"], spec["depth"]
    scores = quick.run_depth(
        Path(spec["checkpoint"]),
        digest,
        depth,
        folder,
        candidate_panel=dev.V3_NAME,
        support_prompt_version=PROMPT["version"],
        research_tool_budget=dev.V3_RESEARCH_TOOL_BUDGET,
        research_section_mode=section_mode,
        appworld_mode=appworld_mode,
        devices=devices,
        seed=seed,
        port=PORTS[label],
    )
    metrics = quick.checkpoint_metrics(scores, rows)
    lengths = native_lengths(
        folder, rows, scores, seed, digest, quick.served_alias(digest, depth), section_mode, appworld_mode
    )
    for key, total in lengths.items():
        metrics[key].update(completion_tokens=total, mean_completion_tokens=total / len(rows[key]))
    metrics["support"]["micro_success_at_1"] = metrics["support"]["pass_at_1"]
    return metrics


def evaluate(out, plan, rows, *, invocation_start=None):
    customer_startup = 0.0
    manifest = out / "plan.json"
    if manifest.exists():
        if quick.read(manifest) != plan:
            raise ValueError("Evaluation plan changed. Choose a fresh output directory.")
    elif any(path.name != ".lock" for path in out.iterdir()):
        raise ValueError("Existing results require their original plan.json")
    else:
        save(manifest, plan)
    models = plan["models"]
    student_gpus, customer_gpu = plan["gpus"][:-1], plan["gpus"][-1]
    trials = {label: {} for label in models}
    width = min(len(models), len(student_gpus))
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=width) as pool:
        started = False
        for seed in plan["seeds"]:
            for index in range(0, len(models), width):
                batch = list(models)[index : index + width]
                jobs = {}
                for lane, label in enumerate(batch):
                    folder = out / label / f"trial-{seed}"
                    path = folder / f"seed-{seed}" / "app"
                    if not (path / "protocol.json").is_file() and any(
                        (path / d).exists() for d in ("tasks", "responses")
                    ):
                        raise ValueError("AppWorld artifacts require their original protocol")
                    if not started and not (folder / "scores.json").exists():
                        starting = time.monotonic()
                        stack.enter_context(
                            server(
                                Path(plan["customer"]),
                                "gemma-base",
                                USER_PORT,
                                str(customer_gpu),
                                out / "customer.log",
                                images=False,
                            )
                        )
                        customer_startup = time.monotonic() - starting
                        started = True
                    devices = ",".join(map(str, student_gpus[lane :: len(batch)]))
                    jobs[label] = pool.submit(
                        score_arm,
                        label,
                        models[label],
                        seed,
                        folder,
                        devices,
                        rows,
                        plan["research_section_mode"],
                        plan["appworld_mode"],
                    )
                for label, future in jobs.items():
                    trials[label][str(seed)] = future.result()
                    save(out / "progress.json", trials)
    summary = {
        "complete": True,
        "panel": plan["panel"],
        "panel_sha256": plan["panel_sha256"],
        "research_section_mode": plan["research_section_mode"],
        "appworld_mode": plan["appworld_mode"],
        "appworld_prompt_sha256": plan["appworld_prompt_sha256"],
        "seeds": plan["seeds"],
        "scored_episodes": plan["scored_episodes"],
        "weights_sha256": {label: spec["weights_sha256"] for label, spec in models.items()},
        "per_seed": trials,
        "aggregate": {label: aggregate(records) for label, records in trials.items()},
    }
    summary["agent_mean_pct"] = {
        label: 100 * sum(values[key]["mean_pass_at_1"] for key in quick.DOMAINS) / len(quick.DOMAINS)
        for label, values in summary["aggregate"].items()
    }
    save(out / "summary.json", summary)
    if invocation_start is not None:
        # Only a fresh, single-model invocation has two non-overlapping launch intervals.
        (label,) = models
        (seed,) = plan["seeds"]
        trial = quick.read(out / label / f"trial-{seed}" / "timing.json")
        startup = trial["server_startup_seconds"]
        wall = time.monotonic() - invocation_start
        save(
            out / "trial-timing.json",
            {
                "model": label,
                "seed": seed,
                "scored_episodes": plan["scored_episodes"],
                "wall_seconds": wall,
                "customer_startup_seconds": customer_startup,
                "model_startup_seconds": startup,
                "seconds_excluding_vllm_startup": wall - startup - customer_startup,
            },
        )
    return summary


def main(argv=None):
    invocation_start = time.monotonic()
    args = parse_args(argv)
    panel, panel_hash = dev.load(panel=dev.V3_NAME)
    rows = panel["rows"]
    models = select_models(args)
    plan = build_plan(args, models, panel_hash, rows)
    if args.preflight:
        print(json.dumps(plan, indent=2))  # noqa: T201
        return
    os.environ.update(HALO_OPRD_ROLLOUT="0", HALO_NATIVE_SCREEN="0", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    args.output.mkdir(exist_ok=True, parents=True)
    RUNS.mkdir(exist_ok=True, parents=True)
    with (args.output / ".lock").open("a") as run_lock, selected_eval_lock_path(RUNS).open("a") as lease:
        for lock in (run_lock, lease):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fresh_trial = args.seed is not None and not (args.output / "plan.json").exists()
        summary = evaluate(args.output, plan, rows, invocation_start=invocation_start if fresh_trial else None)
    print(json.dumps({"agent_mean_pct": summary["agent_mean_pct"], "aggregate": summary["aggregate"]}, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
