"""Measure pass@1 on frozen development benchmarks at each recurrent depth."""

# ruff: noqa: PLC0415, T201
# Each benchmark has a separate pinned interpreter. Only load its harness in that worker.
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE = HERE.parents[1] / "private_record/phase1"
PILOT = ["df61dc5_3", "396c5a2_1", "3ab5b8b_3", "383cbac_2"]
COMPARE_SHA = "477961ec4999bd9f2a78907cefd352131097e395399e1debd22cfba811d7a727"
DOMAINS = ("support", "research", "app")
KNOWLEDGE_COUNTS = {
    "quick": {"aime": 4, "mmlu": 14},
    "extended": {"aime": 30, "mmlu": 112},
    "half": {"aime": 15, "mmlu": 56},
}
AGENT_WORKERS = {"support": 24, "research": 16, "app": 16}
SEED = 42
METRIC = "pass@1"
SAMPLING = {"thinking": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64, "max_new_tokens": 32768}


def read(path):
    return json.loads(path.read_bytes())


def half_sample(rows):
    ranked = sorted(rows, key=lambda row: hashlib.sha256(f"{SEED}:{row['id']}".encode()).digest())
    return ranked[: len(rows) // 2]


def panel(*, half=False):
    path = PHASE / "agent-panels/compare.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != COMPARE_SHA:
        raise ValueError("Development panel fingerprint changed")
    full = read(path)
    if half:
        return {key: half_sample(full[key]) for key in DOMAINS}
    selected = {}
    for key, column, strata in [
        ("support", "domain", ("airline", "retail", "telecom")),
        ("research", "question_type", ("single-target", "multi-target")),
    ]:
        selected[key] = []
        for name in strata:
            bucket = [row for row in full[key] if row[column] == name]
            selected[key].extend(bucket[:2])
    by_id = {r["id"]: r for r in full["app"]}
    selected["app"] = [by_id[key] for key in PILOT]
    return selected


def worker(args):
    key = args.worker
    rows = panel(half=args.half_panel)[key]
    args.output.mkdir(parents=True, exist_ok=True)
    args.workers = min(len(rows), AGENT_WORKERS[key])
    if key == "support":
        import support

        support.run(args, panel=rows, seed=args.seed)
    elif key == "research":
        import research

        asyncio.run(research.run(args.output, args.model, args.base_url, args.workers, panel=rows, seed=args.seed))
    else:
        import run_app_react

        args.weights = os.environ["HALO_EVAL_CHECKPOINT_SHA256"]
        if args.half_panel:
            run_app_react.run(args, seed=args.seed, task_ids=[row["id"] for row in rows])
        else:
            if run_app_react.pilot_ids(read(PHASE / "agent-panels/compare.json")["app"]) != PILOT:
                raise ValueError("AppWorld pilot changed")
            args.stage = "pilot"
            run_app_react.run(args, seed=args.seed)


def model_layout(checkpoint):
    config = read(checkpoint / "config.json")
    architectures = config.get("architectures")
    e4b = ["LoopedGemma4E4BForConditionalGeneration"]
    variant = config.get("loop_variant", "inkling")
    if variant == "inkling" and architectures in (["LoopedGemmaForConditionalGeneration"], e4b):
        layout = config.get("loop_reader_layout", "shared")
    elif variant == "dory" and architectures == e4b and config.get("loop_boundary") == "anchor_gated":
        layout = "dory:anchor_gated"
    else:
        raise ValueError(f"Expected a converted Inkling or anchor-gated Dory E4B checkpoint at {checkpoint}")
    text = config["text_config"]
    layers = text["num_hidden_layers"]
    shared = text.get("num_kv_shared_layers", 0)
    return architectures[0], layout, text["max_position_embeddings"], layers, shared


def knowledge_panel(archived_protocol, size):
    from evaluate import BUDGET, selected
    from panel import OUT, digest, lines, read_lines
    from panel import SEED as PANEL_SEED

    extended = selected("extended")
    references_path = OUT / "references.jsonl"
    questions_hash = digest(lines(extended))
    references_hash = hashlib.sha256(references_path.read_bytes()).hexdigest()
    if (questions_hash, references_hash) != (archived_protocol["questions"], archived_protocol["references"]):
        raise ValueError("Standalone questions or references differ from the selected development evaluation")
    settings = {key: archived_protocol[key] for key in ("thinking", "temperature", "top_p", "top_k")}
    counts = KNOWLEDGE_COUNTS[size]
    for key in counts:
        if BUDGET[key] != archived_protocol["budgets"][key] or dict(settings, max_new_tokens=BUDGET[key]) != SAMPLING:
            raise ValueError(f"{key} sampling differs from the selected development evaluation")
    if not archived_protocol["seed"] == PANEL_SEED == SEED or archived_protocol["mmlu_pro_extraction"] is not True:
        raise ValueError("Standalone seed or MMLU-Pro extraction differs from the selected evaluation")
    rows = {key: [row for row in extended if row["source"] == key] for key in counts}
    if size == "half":
        rows = {key: half_sample(items) for key, items in rows.items()}
    elif size == "quick":
        rows = {key: [row for row in items if row["quick"]] for key, items in rows.items()}
    if {key: len(items) for key, items in rows.items()} != counts:
        raise ValueError(f"Unexpected AIME or MMLU-Pro task counts in the {size} panel")
    refs = {row["id"]: row["answer"] for row in read_lines(references_path)}
    ids = [row["id"] for items in rows.values() for row in items]
    if len(set(ids)) != len(ids) or not set(ids) <= refs.keys():
        raise ValueError("Missing or duplicate standalone task identities")
    protocol = {
        "panel": size,
        "questions_sha256": questions_hash,
        "references_sha256": references_hash,
        "seed_policy": archived_protocol["seed_policy"],
        "mmlu_pro_extraction": True,
    }
    if size == "half":
        protocol["task_ids"] = ids
    return rows, {key: refs[key] for key in ids}, protocol


def run_knowledge(url, model, folder, knowledge, identity):
    from evaluate import BUDGET, correct, save
    from panel_http import post_item

    rows, refs, protocol = knowledge
    folder.mkdir(parents=True, exist_ok=True)
    plan = {**protocol, **identity, "seed": SEED, "sampling": SAMPLING}
    manifest = folder / "protocol.json"
    if manifest.exists():
        if read(manifest) != plan:
            raise ValueError("Standalone response cache belongs to a different evaluation")
    elif any(folder.iterdir()):
        raise ValueError("Standalone responses require their original protocol")
    else:
        save(manifest, plan)

    def score_item(row):
        key, source = row["id"], row["source"]
        path = folder / (key + ".json")
        cached = path.exists()
        response = read(path) if cached else post_item(url, model, row, BUDGET[source])
        if response["id"] != key:
            raise ValueError(f"Standalone response ID differs from task {key}")
        if not cached:
            save(path, response)
        return source, key, int(correct(source, response["answer"], refs[key], mmlu_pro_extraction=True))

    scores = {key: {} for key in rows}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for source, key, score in pool.map(score_item, (row for items in rows.values() for row in items)):
            scores[source][key] = score
    return scores


def run_depth(checkpoint, weights, depth, folder, *, knowledge=None, half_panel=False):
    scores_path = folder / "scores.json"
    rows = None if knowledge is None else panel(half=half_panel) | knowledge[0]
    identity = None if knowledge is None else {"depth": depth, "weights_sha256": weights}
    if scores_path.exists():
        return read_depth_scores(scores_path, rows, identity)

    from agent_eval import AGENTS, USER_PORT, python_for, server
    from agents import support
    from evaluate import save

    started = time.monotonic()
    folder.mkdir(parents=True, exist_ok=True)
    alias = f"gemma-{weights[:16]}-p{depth}"
    port = 18761 + depth
    gpu = str(depth - 1)
    launcher = HERE / "looped/vllm_serve.sh"
    cmd = ["bash", str(launcher), str(checkpoint), alias, str(port), gpu, str(depth)]
    log = folder / "server.log"
    offset = log.stat().st_size if log.exists() else 0
    _, _, context, layers, shared = model_layout(checkpoint)
    recurrent = 12 if layers == 42 else 24
    slots = layers - shared + recurrent * (depth - 1)
    with server(checkpoint, alias, port, gpu, log, images=False, sequences_per_replica=16, launch_command=cmd) as url:
        if support.model_identity(url, alias) != {"id": alias, "root": str(checkpoint), "max_model_len": context}:
            raise ValueError(f"Unexpected served model at {url}")
        with log.open("rb") as stream:
            stream.seek(offset)
            architecture = f"Looped Gemma: {depth} passes, {layers} physical layers, {slots} independent KV slots."
            if architecture.encode() not in stream.read():
                raise ValueError(f"Serving engine did not confirm depth {depth}")

        def run_trial(key):
            out = folder / f"seed-{SEED}" / key
            out.mkdir(parents=True, exist_ok=True)
            env = {
                **os.environ,
                "PYTHONPATH": os.pathsep.join([str(AGENTS), str(HERE), os.getenv("PYTHONPATH", "")]),
                "HALO_EVAL_CHECKPOINT_SHA256": weights,
                "HALO_TAU2_USER_MODEL": "gemma-base",
                "HALO_TAU2_USER_BASE_URL": f"http://127.0.0.1:{USER_PORT}/v1",
            }
            command = [
                python_for(key),
                __file__,
                "--worker",
                key,
                "--seed",
                str(SEED),
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(out),
                "--model",
                alias,
                "--base-url",
                url,
            ]
            if half_panel:
                command.append("--half-panel")
            with (out / "worker.log").open("ab") as handle:
                subprocess.run(command, env=env, check=True, stdout=handle, stderr=subprocess.STDOUT)
            return read(out / ("pilot-scores.json" if key == "app" and not half_panel else "scores.json"))["scores"]

        with ThreadPoolExecutor(max_workers=len(DOMAINS) + int(knowledge is not None)) as pool:
            agent_scores = {key: pool.submit(run_trial, key) for key in DOMAINS}
            standalone = (
                pool.submit(run_knowledge, url, alias, folder / f"seed-{SEED}/knowledge", knowledge, identity)
                if knowledge is not None
                else None
            )
            scores = {key: result.result() for key, result in agent_scores.items()}
            if standalone is not None:
                scores.update(standalone.result())
    validate_scores(scores, rows)
    save(folder / "timing.json", {"elapsed_seconds_this_invocation": time.monotonic() - started})
    save(scores_path, {"metric": METRIC, "seed": SEED, "scores": scores, **(identity or {})})
    return scores


def validate_scores(scores, rows=None):
    rows = panel() if rows is None else rows
    if scores.keys() != rows.keys():
        raise ValueError("Expected all selected evaluation benchmarks")
    for key, items in rows.items():
        if set(scores[key]) != {r["id"] for r in items} or any(x not in (0, 1) for x in scores[key].values()):
            raise ValueError(f"Invalid or incomplete official rewards for {key}")


def read_depth_scores(path, rows=None, identity=None):
    record = read(path)
    if record.get("metric") != METRIC or record.get("seed") != SEED:
        raise ValueError(f"Expected {METRIC} scores for seed {SEED} at {path}")
    if identity and any(record.get(k) != value for k, value in identity.items()):
        raise ValueError(f"Cached scores use different weights or depth at {path}")
    scores = record["scores"]
    validate_scores(scores, rows)
    return scores


def comparison(before, after, rows=None, labels=("step0", "step20")):
    rows = panel() if rows is None else rows
    validate_scores(before, rows)
    validate_scores(after, rows)
    result = {}
    baseline_label, candidate_label = labels
    for key, items in rows.items():
        task_scores = {}
        for row in items:
            uid = row["id"]
            prior, current = before[key][uid], after[key][uid]
            task_scores[uid] = {baseline_label: prior, candidate_label: current, "delta": current - prior}
        result[key] = {
            "tasks": len(items),
            "trials_per_checkpoint": len(items),
            "pass_at_1": {
                label: sum(pair[label] for pair in task_scores.values()) / len(items) for label in (*labels, "delta")
            },
            "per_task_pass_at_1": task_scores,
        }
    return result


def checkpoint_metrics(scores, rows):
    validate_scores(scores, rows)
    result = {}
    for key, items in rows.items():
        correct = sum(scores[key].values())
        result[key] = {"tasks": len(items), "correct": correct, "pass_at_1": correct / len(items)}
        if key == "support":
            by_domain = {}
            for row in items:
                by_domain.setdefault(row["domain"], []).append(scores[key][row["id"]])
            domain_rates = {name: sum(values) / len(values) for name, values in by_domain.items()}
            result[key].update(
                by_domain=domain_rates, macro_success_at_1=sum(domain_rates.values()) / len(domain_rates)
            )
    return result


def check_output_plan(output, plan):
    manifest = output / "plan.json"
    if manifest.exists():
        if read(manifest) != plan:
            raise ValueError("Output directory belongs to a different experiment")
    elif any(
        (output / name).exists()
        for name in ("step0", "step20", "baseline", "candidate", "p1", "p2", "p3", "summary.json")
    ):
        raise ValueError("Existing evaluation artifacts require their original plan")
    return manifest


def baseline_cache_plan(plan, baseline):
    paired_only = {"scored_episodes", "depths", "baseline_cache"}
    baseline_plan = {key: value for key, value in plan.items() if key not in paired_only}
    for key in ("checkpoints", "configs_sha256", "weights_sha256"):
        baseline_plan[key] = {baseline: plan[key][baseline]}
    payload = json.dumps(baseline_plan, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest(), baseline_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Initial checkpoint for a paired evaluation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depths", nargs="+", type=int, choices=(1, 2, 3), default=[1, 2, 3])
    knowledge_options = parser.add_mutually_exclusive_group()
    knowledge_options.add_argument(
        "--include-knowledge",
        dest="knowledge_panel",
        action="store_const",
        const="extended",
        help="Add the extended AIME 2026 and MMLU-Pro development panel",
    )
    knowledge_options.add_argument("--knowledge-panel", choices=("quick", "extended"), help="Add AIME and MMLU-Pro")
    knowledge_options.add_argument(
        "--half-panel", action="store_true", help="Evaluate just the candidate on fixed halves of five benchmarks"
    )
    parser.add_argument("--baseline-cache", type=Path, help="Share compatible baseline results across checkpoints")
    parser.add_argument(
        "--preflight", action="store_true", help="verify available inputs without starting model servers"
    )
    parser.add_argument("--worker", choices=DOMAINS, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, choices=(SEED,), help=argparse.SUPPRESS)
    parser.add_argument("--model", help=argparse.SUPPRESS)
    parser.add_argument("--base-url", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.resolve()
    args.output = args.output.resolve()
    if args.worker:
        if args.seed is None:
            parser.error("Each evaluation worker requires a trial seed")
        worker(args)
        return
    from agent_eval import USER_PORT, python_for, server
    from evaluate import save, weights_digest
    from fetch import directory
    from run_selected_evals import BASE, BASE_DOMAINS, BASE_WEIGHTS, RUNS, sha

    if len(set(args.depths)) != len(args.depths):
        parser.error("Depths must be unique")
    if args.half_panel and (args.baseline is not None or args.baseline_cache is not None):
        parser.error("--half-panel scores only the candidate checkpoint")
    if args.baseline_cache is not None and args.knowledge_panel is None:
        parser.error("--baseline-cache requires --knowledge-panel or --include-knowledge")
    if args.half_panel:
        paths = {"candidate": args.checkpoint}
    else:
        labels = ("baseline", "candidate") if args.knowledge_panel else ("step0", "step20")
        baseline = args.baseline or PHASE.parent / "models/looped-gemma-4-12B-it-split-qkv"
        paths = {labels[0]: baseline.resolve(), labels[1]: args.checkpoint}
    labels = tuple(paths)
    layouts = set()
    for path in paths.values():
        layouts.add(model_layout(path))
        index = read(path / "model.safetensors.index.json") if (path / "model.safetensors.index.json").exists() else {}
        for name in set(index.get("weight_map", {}).values()) or {"model.safetensors"}:
            if not (path / name).is_file():
                raise FileNotFoundError(path / name)
    if len(layouts) != 1:
        raise ValueError("The paired checkpoints require the same recurrent architecture and layout")
    rows = panel(half=args.half_panel)
    for key in rows:
        python_for(key)
    agent_rows = rows
    knowledge = None
    knowledge_size = "half" if args.half_panel else args.knowledge_panel
    if knowledge_size:
        original_protocol = read(RUNS / f"{BASE}-extended.json")["protocol"]
        knowledge = knowledge_panel(original_protocol, knowledge_size)
        rows = rows | knowledge[0]
    plan = {
        "checkpoints": {k: str(v) for k, v in paths.items()},
        "depths": args.depths,
        "context_tokens": next(iter(layouts))[2],
        "metric": METRIC,
        "seed": SEED,
        "candidate_sampling": SAMPLING,
        "scored_episodes": len(paths) * len(args.depths) * sum(map(len, rows.values())),
        "configs_sha256": {k: sha(v / "config.json") for k, v in paths.items()},
        "implementations_sha256": {
            str(p.relative_to(HERE)): sha(p)
            for p in (
                Path(__file__).resolve(),
                HERE / "looped/vllm_serve.sh",
                HERE / "looped/vllm_plugin/vllm_looped_gemma.py",
                HERE / "looped/vllm_plugin/split_reader_kernels.py",
                HERE / "looped/loop_readers.py",
                HERE / "agents/serving.py",
                HERE / "agents/support.py",
                HERE / "agents/research.py",
                HERE / "agents/run_app_react.py",
                HERE / "agents/app.py",
                HERE / "agents/app_react.py",
            )
        },
        "task_ids": {k: [r["id"] for r in v] for k, v in rows.items()},
    }
    if args.half_panel:
        plan["panel"] = "half"
    else:
        archived = {}
        for key, items in agent_rows.items():
            full = read(BASE_DOMAINS[key] / "scores.json")["scores"]
            archived[key] = {row["id"]: full[row["id"]] for row in items}
        validate_scores(archived)
        model_is_e4b = next(iter(layouts))[0] == "LoopedGemma4E4BForConditionalGeneration"
        plan["archived_stock_12b_it" if model_is_e4b else "archived_stock_it"] = archived
    if knowledge is not None:
        plan["knowledge_protocol"] = knowledge[2]
        plan["agent_protocols_sha256"] = {
            key: sha(BASE_DOMAINS[key] / ("support-protocol.json" if key == "support" else "protocol.json"))
            for key in DOMAINS
        }
        for name in ("panel.py", "evaluate.py", "panel_http.py"):
            plan["implementations_sha256"][name] = sha(HERE / name)
    if args.baseline_cache is not None:
        plan["baseline_cache"] = str(args.baseline_cache.resolve())
    if args.preflight:
        print(json.dumps(plan, indent=2))
        return
    if not args.half_panel and paths[labels[0]] == paths[labels[1]]:
        parser.error("The measured checkpoint must differ from the initialization")
    os.environ["HALO_OPRD_ROLLOUT"] = "0"
    args.output.mkdir(exist_ok=True, parents=True)
    with (RUNS / ".selected-eval-resources.lock").open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if not knowledge_size:
                raise
            print("Waiting for another selected evaluation to release the shared GPU lease.", flush=True)
            fcntl.flock(lease, fcntl.LOCK_EX)
        weights = {key: weights_digest(path) for key, path in paths.items()}
        if weights_digest(directory("model")) != BASE_WEIGHTS:
            raise ValueError("Expected the original frozen customer weights")
        plan.update(weights_sha256=weights, customer_weights_sha256=BASE_WEIGHTS)
        manifest = check_output_plan(args.output, plan)
        save(manifest, plan)
        if (args.output / "summary.json").exists():
            return
        results = {}
        baseline_dir = None
        if args.baseline_cache is not None:
            cache_key, cache_plan = baseline_cache_plan(plan, labels[0])
            baseline_dir = args.baseline_cache.resolve() / cache_key
            baseline_dir.mkdir(exist_ok=True, parents=True)
            save(check_output_plan(baseline_dir, cache_plan), cache_plan)
        with server(directory("model"), "gemma-base", USER_PORT, "3", args.output / "customer.log", images=False):
            for label, checkpoint in paths.items():
                folder = baseline_dir if baseline_dir is not None and label == labels[0] else args.output / label
                with ThreadPoolExecutor(max_workers=len(args.depths)) as pool:
                    futures = {
                        p: pool.submit(
                            run_depth,
                            checkpoint,
                            weights[label],
                            p,
                            folder / f"p{p}",
                            knowledge=knowledge,
                            half_panel=args.half_panel,
                        )
                        for p in args.depths
                    }
                    results[label] = {p: f.result() for p, f in futures.items()}
        if args.half_panel:
            metrics = {
                "panel": "half",
                "by_depth": {f"p{p}": checkpoint_metrics(results["candidate"][p], rows) for p in args.depths},
            }
        else:
            metrics = {
                "paired": {
                    f"p{p}": comparison(results[labels[0]][p], results[labels[1]][p], rows, labels)
                    for p in args.depths
                }
            }
        save(
            args.output / "summary.json",
            {"metric": METRIC, "seed": SEED, "weights_sha256": weights, "scores": results, **metrics},
        )


if __name__ == "__main__":
    main()
