"""Compare two local Inkling checkpoints at matched depths with four paired trials on 14 frozen development tasks."""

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
TRIAL_SEEDS = (42, 43, 44, 45)


def read(path):
    return json.loads(path.read_bytes())


def panel():
    path = PHASE / "agent-panels/compare.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != COMPARE_SHA:
        raise ValueError("Development panel fingerprint changed")
    full = read(path)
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
    rows = panel()[key]
    args.output.mkdir(parents=True, exist_ok=True)
    args.workers = len(rows)
    if key == "support":
        import support

        support.run(args, panel=rows, seed=args.seed)
    elif key == "research":
        import research

        asyncio.run(research.run(args.output, args.model, args.base_url, args.workers, panel=rows, seed=args.seed))
    else:
        import run_app_react

        if run_app_react.pilot_ids(read(PHASE / "agent-panels/compare.json")["app"]) != PILOT:
            raise ValueError("AppWorld pilot changed")
        args.stage = "pilot"
        args.weights = os.environ["HALO_EVAL_CHECKPOINT_SHA256"]
        run_app_react.run(args, seed=args.seed)


def model_layout(checkpoint):
    config = read(checkpoint / "config.json")
    architectures = config.get("architectures")
    if (
        architectures
        not in (
            ["LoopedGemmaForConditionalGeneration"],
            ["LoopedGemma4E4BForConditionalGeneration"],
        )
        or config.get("loop_variant", "inkling") != "inkling"
    ):
        raise ValueError(f"Expected a converted Inkling checkpoint at {checkpoint}")
    text = config["text_config"]
    layers = text["num_hidden_layers"]
    shared = text.get("num_kv_shared_layers", 0)
    reader = config.get("loop_reader_layout", "shared")
    return architectures[0], reader, text["max_position_embeddings"], layers, shared


def run_depth(checkpoint, weights, depth, folder):
    from agent_eval import AGENTS, USER_PORT, python_for, server
    from agents import support
    from evaluate import save

    started = time.monotonic()
    scores_path = folder / "scores.json"
    if scores_path.exists():
        cached = read(scores_path)
        validate_trials(cached)
        return cached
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

        def run_trial(key, seed):
            out = folder / f"seed-{seed}" / key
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
                str(seed),
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(out),
                "--model",
                alias,
                "--base-url",
                url,
            ]
            with (out / "worker.log").open("ab") as handle:
                subprocess.run(command, env=env, check=True, stdout=handle, stderr=subprocess.STDOUT)
            return read(out / ("pilot-scores.json" if key == "app" else "scores.json"))["scores"]

        def run_domain(key):
            return {str(seed): run_trial(key, seed) for seed in TRIAL_SEEDS}

        with ThreadPoolExecutor(max_workers=len(DOMAINS)) as pool:
            domains = dict(zip(DOMAINS, pool.map(run_domain, DOMAINS), strict=True))
    scores = {str(seed): {key: domains[key][str(seed)] for key in DOMAINS} for seed in TRIAL_SEEDS}
    validate_trials(scores)
    save(folder / "timing.json", {"elapsed_seconds_this_invocation": time.monotonic() - started})
    save(scores_path, scores)
    return scores


def validate_scores(scores):
    if set(scores) != set(DOMAINS):
        raise ValueError("Expected all three evaluation domains")
    for key, rows in panel().items():
        if set(scores[key]) != {r["id"] for r in rows} or any(x not in (0, 1) for x in scores[key].values()):
            raise ValueError(f"Invalid or incomplete official rewards for {key}")


def validate_trials(trials):
    if set(trials) != {str(s) for s in TRIAL_SEEDS}:
        raise ValueError("Expected four complete, distinct evaluation seeds")
    for scores in trials.values():
        validate_scores(scores)


def comparison(before, after):
    validate_trials(before)
    validate_trials(after)
    result = {}
    for key, rows in panel().items():
        task_means = {}
        for row in rows:
            uid = row["id"]
            prior = sum(scores[key][uid] for scores in before.values()) / len(TRIAL_SEEDS)
            current = sum(scores[key][uid] for scores in after.values()) / len(TRIAL_SEEDS)
            task_means[uid] = {"step0": prior, "step20": current, "delta": current - prior}
        result[key] = {
            "tasks": len(rows),
            "trials_per_checkpoint": len(rows) * len(TRIAL_SEEDS),
            "mean_at_4": {
                label: sum(pair[label] for pair in task_means.values()) / len(rows)
                for label in ("step0", "step20", "delta")
            },
            "per_task_mean_at_4": task_means,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=PHASE.parent / "models/looped-gemma-4-12B-it-split-qkv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depths", nargs="+", type=int, choices=(1, 2, 3), default=[1, 2, 3])
    parser.add_argument(
        "--preflight", action="store_true", help="verify available inputs without starting model servers"
    )
    parser.add_argument("--worker", choices=DOMAINS, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, choices=TRIAL_SEEDS, help=argparse.SUPPRESS)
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
    from run_selected_evals import BASE_DOMAINS, BASE_WEIGHTS, RUNS, sha

    if len(set(args.depths)) != len(args.depths):
        parser.error("Depths must be unique")
    paths = {"step0": args.baseline.resolve(), "step20": args.checkpoint}
    layouts = set()
    for path in paths.values():
        layouts.add(model_layout(path))
        index = read(path / "model.safetensors.index.json") if (path / "model.safetensors.index.json").exists() else {}
        for name in set(index.get("weight_map", {}).values()) or {"model.safetensors"}:
            if not (path / name).is_file():
                raise FileNotFoundError(path / name)
    if len(layouts) != 1:
        raise ValueError("The paired checkpoints require the same Inkling architecture and reader layout")
    rows = panel()
    model_is_e4b = next(iter(layouts))[0] == "LoopedGemma4E4BForConditionalGeneration"
    archived = {}
    for key, items in rows.items():
        python_for(key)
        full = read(BASE_DOMAINS[key] / "scores.json")["scores"]
        archived[key] = {r["id"]: full[r["id"]] for r in items}
    validate_scores(archived)
    plan = {
        "checkpoints": {k: str(v) for k, v in paths.items()},
        "depths": args.depths,
        "context_tokens": next(iter(layouts))[2],
        "trial_seeds": list(TRIAL_SEEDS),
        "scored_episodes": len(paths) * len(args.depths) * len(TRIAL_SEEDS) * sum(map(len, rows.values())),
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
        ("archived_stock_12b_it" if model_is_e4b else "archived_stock_it"): archived,
    }
    if args.preflight:
        print(json.dumps(plan, indent=2))
        return
    if paths["step0"] == paths["step20"]:
        parser.error("The measured checkpoint must differ from the initialization")
    os.environ["HALO_OPRD_ROLLOUT"] = "0"
    args.output.mkdir(exist_ok=True, parents=True)
    with (RUNS / ".selected-eval-resources.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        weights = {key: weights_digest(path) for key, path in paths.items()}
        if weights_digest(directory("model")) != BASE_WEIGHTS:
            raise ValueError("Expected the original frozen customer weights")
        plan.update(weights_sha256=weights, customer_weights_sha256=BASE_WEIGHTS)
        manifest = args.output / "plan.json"
        if manifest.exists() and read(manifest) != plan:
            raise ValueError("Output directory belongs to a different experiment")
        save(manifest, plan)
        if (args.output / "summary.json").exists():
            return
        results = {}
        with server(directory("model"), "gemma-base", USER_PORT, "3", args.output / "customer.log", images=False):
            for label, checkpoint in paths.items():
                with ThreadPoolExecutor(max_workers=len(args.depths)) as pool:
                    futures = {
                        p: pool.submit(run_depth, checkpoint, weights[label], p, args.output / label / f"p{p}")
                        for p in args.depths
                    }
                    results[label] = {p: f.result() for p, f in futures.items()}
        summary = {f"p{p}": comparison(results["step0"][p], results["step20"][p]) for p in args.depths}
        save(args.output / "summary.json", {"weights_sha256": weights, "paired": summary, "per_seed": results})


if __name__ == "__main__":
    main()
