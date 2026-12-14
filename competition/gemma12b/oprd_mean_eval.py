"""Run the five original development benchmarks on stock E4B and a looped checkpoint."""

# ruff: noqa: PLC0415, T201
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from queue import Empty, Queue
from threading import Lock

from agents.support import sha as tau_task_digest
from agents.support import write as save
from oprd_quick_eval import COMPARE_SHA, DOMAINS, HERE, PHASE, SAMPLING, checkpoint_metrics, knowledge_panel

RUNS = PHASE / "runs"
STOCK_RUN = RUNS / "gemma-stock-31b-e4b-dev-7/e4b"
STOCK_STANDALONE = RUNS / "stock-e4b-dev7-extended.json"
STOCK = PHASE.parent / "models/gemma-4-E4B-it"
SEEDS = tuple(range(42, 50))
COUNTS = {"support": 48, "research": 64, "app": 48, "aime": 30, "mmlu": 112}
LAYOUTS = ("p3", "p2", "stock", "p1")
CUSTOMER_PORT = 18979
WORKERS = {"support": 8, "research": 8, "app": 6, "knowledge": 16}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_agent_panel():
    path = PHASE / "agent-panels/compare.json"
    if sha(path) != COMPARE_SHA:
        raise ValueError("The original agent development panel changed")
    domains = read(path)
    return {key: domains[key] for key in DOMAINS}


def load_panel():
    knowledge, refs, _ = knowledge_panel(read(STOCK_STANDALONE)["protocol"], "extended")
    panels = load_agent_panel() | knowledge
    if {key: len(rows) for key, rows in panels.items()} != COUNTS:
        raise ValueError("Unexpected full development panel size")
    return panels, refs


def verify_scores(scores, ids):
    if not scores.keys() <= set(ids) or any(type(x) is not int or x not in (0, 1) for x in scores.values()):
        raise ValueError("Invalid or unexpected evaluation score")
    return scores


def item_seed(seed, item):
    return int(hashlib.sha256(f"{seed}:{item}".encode()).hexdigest()[:16], 16) & ((1 << 63) - 1)


def knowledge_scores(folder, panels, refs, seed):
    from evaluate import correct

    scores = {}
    for key in ("aime", "mmlu"):
        scores[key] = {}
        for row in panels[key]:
            item = row["id"]
            path = folder / f"{item}.json"
            if not path.is_file():
                continue
            response = read(path)
            if (response["id"], response["seed"]) != (item, item_seed(seed, item)):
                raise ValueError(f"Unexpected cached knowledge response at {path}")
            scores[key][item] = int(
                correct(
                    key,
                    response["answer"],
                    refs[item],
                    mmlu_pro_extraction=True,
                    finish_reason=response["finish_reason"],
                )
            )
    return scores


def partial_native_scores(folder, key, rows):
    scores = {}
    for row in rows:
        item = row["id"]
        if key == "support":
            path = folder / "support-trials" / f"{tau_task_digest(item)}.json"
            if path.is_file():
                trial = read(path)
                reward = trial["reward_info"]["reward"]
                if trial["task_id"] != row["task_id"] or reward not in (0, 1):
                    raise ValueError(f"Unexpected τ² result at {path}")
                scores[item] = int(reward)
        elif key == "app":
            path = folder / "tasks" / f"{item}.json"
            if path.is_file():
                trial = read(path)
                if (
                    trial["id"] != item
                    or trial["num_tests"] < 1
                    or trial["score"] != int(trial["passed_tests"] == trial["num_tests"])
                ):
                    raise ValueError(f"Unexpected AppWorld result at {path}")
                scores[item] = trial["score"]
        else:
            path = folder / "trajectories" / f"{item}.json"
            if path.is_file():
                trial = read(path)
                if trial["sample_id"] != item or trial["terminated_by"] not in {
                    "answer",
                    "max_turns",
                    "budget",
                    "token_limit",
                }:
                    raise ValueError(f"Unexpected AgentHop result at {path}")
                scores[item] = int(trial["is_correct"])
    return scores


def native_scores(folder, panels, refs, seed):
    app_protocol = folder / "app/protocol.json"
    if app_protocol.exists() and read(app_protocol).get("appworld_mode", "original") != "original":
        raise ValueError(f"Cannot pool modified AppWorld runs with archived scores at {folder}")
    protocol = folder / "research/protocol.json"
    if protocol.exists() and read(protocol).get("section_mode", "strict") != "strict":
        raise ValueError(f"Cannot pool modified AgentHop runs with archived strict scores at {folder}")
    result = knowledge_scores(folder / "knowledge", panels, refs, seed)
    for key in DOMAINS:
        path = folder / key / "scores.json"
        scores = read(path)["scores"] if path.is_file() else partial_native_scores(folder / key, key, panels[key])
        result[key] = verify_scores(scores, [r["id"] for r in panels[key]])
    return result


def archived_scores(half, panels, refs, weights):
    stock_protocol = read(STOCK_STANDALONE)
    if stock_protocol["weights_sha256"] != weights["stock"]:
        raise ValueError("The archived stock results use different model weights")
    stock = read(STOCK_RUN / "seven-scores.json")["benchmarks"]
    results = {"stock": {}}
    for key, rows in panels.items():
        ids = {r["id"] for r in rows}
        scores = verify_scores(stock[key]["scores"], ids)
        if scores.keys() != ids:
            raise ValueError(f"The archived stock {key} scores are incomplete")
        results["stock"][key] = scores
    for key in DOMAINS:
        filename = "support-protocol.json" if key == "support" else "protocol.json"
        protocol = read(STOCK_RUN / key / filename)
        if key == "app" and protocol.get("appworld_mode", "original") != "original":
            raise ValueError("The archived stock AppWorld run must use the original mode")
        if key == "research" and protocol.get("section_mode", "strict") != "strict":
            raise ValueError("The archived stock AgentHop run must use strict section lookup")
        if protocol["seed"] != 42 or protocol.get("checkpoint_sha256", protocol.get("checkpoint")) != weights["stock"]:
            raise ValueError(f"The archived stock {key} protocol does not match the model and seed")
    standalone = RUNS / "stock-e4b-dev7-extended.responses"
    if knowledge_scores(standalone, panels, refs, 42) != {key: results["stock"][key] for key in ("aime", "mmlu")}:
        raise ValueError("The archived stock standalone scores disagree with the original responses")
    plan = read(half / "plan.json")
    if (
        plan["panel"] != "half"
        or plan.get("appworld_mode", "original") != "original"
        or plan.get("research_section_mode", "strict") != "strict"
        or plan["seed"] != 42
        or plan["depths"] != [1, 2, 3]
        or plan["weights_sha256"]["candidate"] != weights["trained"]
        or plan["candidate_sampling"] != SAMPLING
    ):
        raise ValueError("The archived checkpoint evaluation uses a different protocol")
    for depth in (1, 2, 3):
        label = f"p{depth}"
        folder = half / "candidate" / label
        path = folder / "scores.json"
        if path.is_file():
            record = read(path)
            if (record["weights_sha256"], record["seed"], record["depth"]) != (weights["trained"], 42, depth):
                raise ValueError(f"The archived {label} scores use a different checkpoint or seed")
            scores = record["scores"]
        else:
            scores = native_scores(folder / "seed-42", panels, refs, 42)
        results[label] = {key: verify_scores(scores[key], plan["task_ids"][key]) for key in panels}
    return results


def recover_app_smoke(folder):
    path = folder / "protocol.json"
    if not path.is_file():
        return
    protocol = read(path)
    relative = Path("train-smoke/tasks") / f"{protocol['train_smoke']}.json"
    target = folder / relative
    if not target.is_file():
        return
    failed = read(target)
    if any(step["observation_replayed"] for step in failed["trace"]):
        return
    smoke_settings = {k: v for k, v in protocol.items() if k not in {"seed", "ids", "workers"}}
    for sibling in sorted(folder.parent.parent.glob("seed-*/app")):
        src, src_protocol = sibling / relative, sibling / "protocol.json"
        if not src.is_file() or not src_protocol.is_file():
            continue
        candidate_settings = {k: v for k, v in read(src_protocol).items() if k not in {"seed", "ids", "workers"}}
        if candidate_settings != smoke_settings:
            continue
        result = read(src)
        if not any(step["observation_replayed"] for step in result["trace"]):
            continue
        archive = target.with_suffix(".failed-smoke.json")
        save(archive, failed)
        save(folder / "train-smoke/recovery.json", {"verified_smoke": str(src), "sha256": sha(src)})
        save(target, result)
        return


def run_worker(args):
    panels = load_panel()[0] if args.worker == "knowledge" else load_agent_panel()
    plan = read(args.output / "plan.json")
    checkpoint = Path(plan["checkpoints"][args.label])
    weights = plan["weights_sha256"]["stock" if args.label == "stock" else "trained"]
    os.environ["HALO_EVAL_CHECKPOINT_SHA256"] = weights
    present = plan["reused_seed42"][args.label] if args.seed == 42 else {}
    rows = {key: [r for r in values if r["id"] not in present.get(key, {})] for key, values in panels.items()}
    key = args.worker
    folder = args.output / args.label / f"seed-{args.seed}" / key
    folder.mkdir(parents=True, exist_ok=True)
    native = argparse.Namespace(
        output=folder,
        base_url=args.url,
        model=args.model,
        checkpoint=checkpoint,
        weights=weights,
        workers=WORKERS[key],
        stage="full",
        appworld_mode="original",
    )
    if key == "knowledge":
        import panel_http
        from evaluate import BUDGET

        panel_http.SEED = args.seed

        def score(row):
            path = folder / f"{row['id']}.json"
            if not path.is_file():
                save(path, panel_http.post_item(args.url, args.model, row, BUDGET[row["source"]]))

        with ThreadPoolExecutor(WORKERS[key]) as pool:
            list(pool.map(score, rows["aime"] + rows["mmlu"]))
    elif key == "support":
        from agents import support

        support.run(native, panel=rows[key], seed=args.seed)
    elif key == "research":
        from agents import research

        # This historical comparison reuses strict seed-42 trajectories.
        asyncio.run(
            research.run(
                folder, args.model, args.url, native.workers, panel=rows[key], seed=args.seed, section_mode="strict"
            )
        )
    else:
        from agents import run_app_react

        with (folder / "run.lock").open("a") as app_lock:
            fcntl.flock(app_lock, fcntl.LOCK_EX)
            recover_app_smoke(folder)
            run_app_react.run(native, seed=args.seed, task_ids=[r["id"] for r in rows[key]])


def collect_scores(out, plan, panels, refs):
    all_scores = {}
    for label in LAYOUTS:
        all_scores[label] = {}
        for seed in plan["seeds"]:
            folder = out / label / f"seed-{seed}"
            scores = native_scores(folder, panels, refs, seed)
            archived = plan["reused_seed42"][label] if seed == 42 else {}
            all_scores[label][seed] = {key: archived.get(key, {}) | scores[key] for key in panels}
    return all_scores


def report(out, plan, panels, refs):
    runs = collect_scores(out, plan, panels, refs)
    seeds = plan["seeds"]
    one_seed = seeds == [42]
    score_key = "pass_at_1" if one_seed else "mean_at_8"
    macro_key = "macro_success_at_1" if one_seed else "domain_macro_mean_at_8"
    complete = True
    metrics = {}
    for label, trials in runs.items():
        metrics[label] = {}
        for key, rows in panels.items():
            expected = len(rows) * len(seeds)
            done = sum(len(scores[key]) for scores in trials.values())
            wins = sum(sum(scores[key].values()) for scores in trials.values())
            metrics[label][key] = {"correct": wins, "scored": done, "expected": expected}
            if done == expected:
                metrics[label][key][score_key] = wins / expected
                if key == "support":
                    domains = {r["domain"] for r in rows}
                    metrics[label][key][macro_key] = sum(
                        sum(scores[key][r["id"]] for scores in trials.values() for r in rows if r["domain"] == domain)
                        / (len(seeds) * sum(r["domain"] == domain for r in rows))
                        for domain in domains
                    ) / len(domains)
            else:
                complete = False
    record = {"complete": complete, "metric": "pass@1" if one_seed else "mean@8", "seeds": seeds, "models": metrics}
    save(out / "progress.json", record)
    if complete:
        save(out / "summary.json", {**record, "scores": runs})
    return record


def publish_half_summary(half, panels, reused):
    path = half / "summary.json"
    if path.is_file():
        return
    plan = read(half / "plan.json")
    scores = {int(label[-1]): reused[label] for label in ("p1", "p2", "p3")}
    if any(set(values[key]) != set(ids) for values in scores.values() for key, ids in plan["task_ids"].items()):
        return
    rows = {key: [row for row in items if row["id"] in set(plan["task_ids"][key])] for key, items in panels.items()}
    save(
        path,
        {
            "metric": "pass@1",
            "seed": 42,
            "panel": "half",
            "weights_sha256": plan["weights_sha256"],
            "scores": {"candidate": scores},
            "by_depth": {f"p{depth}": checkpoint_metrics(values, rows) for depth, values in scores.items()},
        },
    )


def launch_model(label, checkpoint, alias, port, gpu, memory_fraction):
    if label != "stock":
        return ["bash", str(HERE / "looped/vllm_serve.sh"), str(checkpoint), alias, str(port), str(gpu), label[-1]]
    command = read(STOCK_RUN / "serving-command.json")
    for flag, value in {
        "--port": str(port),
        "--served-model-name": alias,
        "--data-parallel-size": "1",
        "--gpu-memory-utilization": memory_fraction,
        "--limit-mm-per-prompt": '{"image":0,"audio":0,"video":0}',
    }.items():
        command[command.index(flag) + 1] = value
    site = Path(command[0]).parents[1] / "lib/python3.12/site-packages"
    libs = [str(site / "torch/lib"), *(str(path) for path in sorted(site.glob("nvidia/*/lib")))]
    if previous := os.getenv("LD_LIBRARY_PATH"):
        libs.append(previous)
    return [
        "env",
        f"CUDA_VISIBLE_DEVICES={gpu}",
        "VLLM_HOST_IP=127.0.0.1",
        f"LD_LIBRARY_PATH={':'.join(libs)}",
        *command,
    ]


def evaluate(args, panels, refs):
    from agent_eval import python_for
    from agents.serving import server
    from evaluate import weights_digest
    from fetch import directory

    out = args.output
    seeds = [42] if args.seed_42_only else list(SEEDS)
    checkpoints = {"stock": str(STOCK.resolve()), **{p: str(args.checkpoint) for p in LAYOUTS if p != "stock"}}
    half = args.checkpoint.parent.parent / "eval-20-pass1-half-five"
    weights = {"stock": weights_digest(STOCK), "trained": weights_digest(args.checkpoint)}
    customer = directory("model").resolve()
    customer_weights = weights_digest(customer)
    if customer_weights != read(half / "plan.json")["customer_weights_sha256"]:
        raise ValueError("The frozen customer checkpoint differs from the milestone evaluation")
    plan = {
        "seeds": seeds,
        "task_ids": {key: [r["id"] for r in rows] for key, rows in panels.items()},
        "checkpoints": checkpoints,
        "weights_sha256": weights,
        "customer_sha256": customer_weights,
        "sampling": SAMPLING,
    }
    path = out / "plan.json"
    if path.is_file():
        saved = read(path)
        if any(saved[key] != value for key, value in plan.items()):
            raise ValueError("Cannot resume an evaluation with different task IDs, weights, or sampling")
        plan = saved
    else:
        plan["reused_seed42"] = archived_scores(half, panels, refs, weights)
        save(path, plan)
    publish_half_summary(half, panels, plan["reused_seed42"])
    cached = collect_scores(out, plan, panels, refs)
    print(
        "Reused seed-42 results:",
        {label: sum(map(len, domains.values())) for label, domains in plan["reused_seed42"].items()},
        flush=True,
    )
    report(out, plan, panels, refs)
    blocks = Queue()
    for start in range(0, len(seeds), 2):
        for i, label in enumerate(LAYOUTS):
            jobs = []
            for seed in seeds[start : start + 2]:
                missing = {key for key in panels if len(cached[label][seed][key]) < COUNTS[key]}
                jobs.extend((seed, key) for key in DOMAINS if key in missing)
                if missing & {"aime", "mmlu"}:
                    jobs.append((seed, "knowledge"))
            if jobs:
                blocks.put((label, 18980 + 2 * start + i, jobs))
    if blocks.empty():
        return report(out, plan, panels, refs)
    worker_runtime = {key: python_for(key) for key in DOMAINS} | {"knowledge": sys.executable}
    report_lock = Lock()

    def run_one(label, seed, key, url, alias):
        folder = out / label / f"seed-{seed}" / key
        folder.mkdir(parents=True, exist_ok=True)
        call = [
            worker_runtime[key],
            "-u",
            __file__,
            "--output",
            str(out),
            "--worker",
            key,
            "--label",
            label,
            "--seed",
            str(seed),
            "--url",
            url,
            "--model",
            alias,
        ]
        with (folder / "worker.log").open("ab") as logs:
            for attempt in range(1, 4):
                code = subprocess.call(call, stdout=logs, stderr=subprocess.STDOUT)
                if code == 0:
                    break
                print(f"{label} seed={seed} {key}: exit={code} attempt={attempt}", flush=True)
            else:
                print(f"{label} seed={seed} {key}: still incomplete", flush=True)
                return
        print(f"{label} seed={seed} {key}: complete", flush=True)

    def work(gpu):
        while True:
            try:
                label, port, jobs = blocks.get_nowait()
            except Empty:
                return
            checkpoint = Path(checkpoints[label])
            prefix = "pass1" if args.seed_42_only else "mean8"
            alias = f"{prefix}-{label}-{weights['stock' if label == 'stock' else 'trained'][:12]}"
            command = launch_model(label, checkpoint, alias, port, gpu, args.gpu_fraction)
            log_path = out / f"{label}-port-{port}.log"
            print(f"GPU {gpu} serving {label}, seeds {sorted({seed for seed, _ in jobs})}", flush=True)
            with (
                server(
                    checkpoint,
                    alias,
                    port,
                    str(gpu),
                    log_path,
                    images=False,
                    sequences_per_replica=32,
                    launch_command=command,
                ) as url,
                ThreadPoolExecutor(len(jobs)) as pool,
            ):
                futures = [pool.submit(run_one, label, seed, key, url, alias) for seed, key in jobs]
                for future in as_completed(futures):
                    future.result()
            with report_lock:
                report(out, plan, panels, refs)

    os.environ.update(
        HALO_OPRD_ROLLOUT="0",
        HALO_EVAL_GPU_MEMORY_UTILIZATION=args.gpu_fraction,
        HALO_TAU2_USER_MODEL="gemma-base",
        HALO_TAU2_USER_BASE_URL=f"http://127.0.0.1:{CUSTOMER_PORT}/v1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        TOKENIZERS_PARALLELISM="false",
        VLLM_CACHE_ROOT=str(PHASE.parent / "cache/vllm-agent"),
        TRITON_CACHE_DIR=str(PHASE.parent / "cache/triton-agent"),
        PYTHONPATH=os.pathsep.join([str(HERE / "agents"), str(HERE), os.getenv("PYTHONPATH", "")]),
    )
    *student_gpus, customer_gpu = args.gpus
    with (
        server(customer, "gemma-base", CUSTOMER_PORT, str(customer_gpu), out / "customer.log", images=False),
        ThreadPoolExecutor(len(student_gpus)) as pool,
    ):
        futures = [pool.submit(work, gpu) for gpu in student_gpus]
        for future in as_completed(futures):
            future.result()
    completed = collect_scores(out, plan, panels, refs)
    half_ids = {key: set(ids) for key, ids in read(half / "plan.json")["task_ids"].items()}
    publish_half_summary(
        half,
        panels,
        {
            label: {
                key: {item: score for item, score in completed[label][42][key].items() if item in ids}
                for key, ids in half_ids.items()
            }
            for label in ("p1", "p2", "p3")
        },
    )
    return report(out, plan, panels, refs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--gpu-fraction", default="0.68")
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3], help="GPU IDs, with the customer GPU last")
    parser.add_argument("--seed-42-only", action="store_true", help="Run pass@1 on the full panel with seed 42")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--worker", choices=(*DOMAINS, "knowledge"))
    parser.add_argument("--label", choices=LAYOUTS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--url")
    parser.add_argument("--model")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.worker:
        run_worker(args)
        return
    panels, refs = load_panel()
    if args.report:
        print(json.dumps(report(args.output, read(args.output / "plan.json"), panels, refs), indent=2))
        return
    if args.checkpoint is None or args.checkpoint.name != "update-20":
        parser.error("Specify the saved --checkpoint under update-20")
    if len(set(args.gpus)) != len(args.gpus) or len(args.gpus) < 2 or min(args.gpus) < 0:
        parser.error("Specify at least two distinct nonnegative GPU IDs")
    try:
        fraction = float(args.gpu_fraction)
    except ValueError:
        parser.error("--gpu-fraction must be a number between 0 and 1")
    if not 0 < fraction <= 1:
        parser.error("--gpu-fraction must be greater than 0 and at most 1")
    args.checkpoint = args.checkpoint.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "run.lock").open("a") as run_lock:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = evaluate(args, panels, refs)
    print(json.dumps(result, indent=2))
    if not result["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
