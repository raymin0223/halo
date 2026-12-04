"""Run the frozen 48-task τ² panel at each loop depth on four local GPUs."""

# ruff: noqa: T201
import argparse
import fcntl
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent_eval import AGENTS, CONTEXT, USER_PORT, python_for, server
from agents import support
from evaluate import save, weights_digest
from fetch import ASSETS, directory
from run_selected_evals import BASE_DOMAINS, BASE_WEIGHTS, RUNS, metric, now, read, sha, verify_protocol

HERE = Path(__file__).resolve().parent
PASSES = (1, 2, 3)
WORKERS = 16
CHECKPOINT = ASSETS / "models/looped-gemma-4-12B-it"
OUTPUT = RUNS / "looped-gemma12b-step0-tau"
CUSTOMER = "gemma-base"


def collect(folder, checkpoint, weights, alias):
    verify_protocol(folder, "support", weights, checkpoint)
    protocol = read(folder / "support-protocol.json")
    if protocol["agent"]["id"] != alias:
        raise ValueError(f"Unexpected agent model in {folder}")
    baseline = read(BASE_DOMAINS["support"] / "scores.json")["scores"]
    report = read(folder / "scores.json")
    scores = report["scores"]
    if len(scores) != 48 or set(scores) != set(baseline):
        raise ValueError("The three runs must cover the same frozen 48 tasks as the original Gemma")
    for task, value in scores.items():
        trial = read(folder / "support-trials" / f"{support.sha(task)}.json")
        if value not in (0, 1) or trial["task_id"] != task.split("/", 2)[2] or trial["reward_info"]["reward"] != value:
            raise ValueError(f"Official task reward mismatch for {task}")
    if report["metrics"]["macro_success_at_1"] != metric("support", scores):
        raise ValueError("The reported domain macro differs from the official task rewards")
    return {
        "tasks": len(scores),
        "correct": sum(scores.values()),
        "metrics": report["metrics"],
        "gained_vs_base": sorted(task for task in scores if scores[task] > baseline[task]),
        "lost_vs_base": sorted(task for task in scores if scores[task] < baseline[task]),
    }


def evaluate(passes, checkpoint, weights, output, customer_url):
    folder = output / f"loop{passes}"
    alias = f"gemma-loop{passes}"
    port = 18761 + passes
    gpu = str(passes - 1)
    folder.mkdir(exist_ok=True)
    if not (folder / "scores.json").exists():
        command = ["bash", str(HERE / "vllm_serve.sh"), str(checkpoint), alias, str(port), gpu, str(passes)]
        env = {
            **os.environ,
            "HALO_EVAL_CHECKPOINT_SHA256": weights,
            "HALO_TAU2_USER_MODEL": CUSTOMER,
            "HALO_TAU2_USER_BASE_URL": customer_url,
        }
        server_log = folder / "server.log"
        offset = server_log.stat().st_size if server_log.exists() else 0
        with server(
            checkpoint,
            alias,
            port,
            gpu,
            server_log,
            images=False,
            sequences_per_replica=WORKERS,
            launch_command=command,
        ) as url:
            expected = {"id": alias, "root": str(checkpoint), "max_model_len": CONTEXT}
            if support.model_identity(url, alias) != expected:
                raise ValueError(f"Loop {passes} endpoint identity differs from the requested checkpoint")
            slots = 48 + 24 * (passes - 1)
            architecture = f"Looped Gemma: {passes} passes, 48 physical layers, {slots} independent KV slots."
            with server_log.open("rb") as handle:
                handle.seek(offset)
                if architecture.encode() not in handle.read():
                    raise ValueError(f"Loop {passes} server did not confirm the requested architecture")
            runner = [
                python_for("support"),
                str(AGENTS / "support.py"),
                "run",
                "--workers",
                str(WORKERS),
                "--base-url",
                url,
                "--model",
                alias,
                "--output",
                str(folder),
            ]
            resumed = any(folder.glob("trial-*.log"))
            for attempt in range(3):
                log = folder / f"trial-{now().replace(':', '-')}.log"
                if resumed or attempt:
                    env["REQUEST_TIMEOUT"] = "3600"
                    print(f"{now()} Loop {passes} resuming unscored tasks with a 3600 s HTTP deadline", flush=True)
                print(f"{now()} Starting loop {passes}. Progress: {log}", flush=True)
                with log.open("xb") as handle:
                    rc = subprocess.run(
                        runner, env=env, stdout=handle, stderr=subprocess.STDOUT, check=False
                    ).returncode
                if rc == 0:
                    break
                tail = log.read_bytes()[-8192:]
                recoverable = (b"Got UserMessage", b"Simulator failure on ", b"APITimeoutError", b"litellm.Timeout")
                if attempt == 2 or not any(marker in tail for marker in recoverable):
                    raise RuntimeError(f"Loop {passes} exited with status {rc}. See {log}")
                print(
                    f"{now()} Loop {passes} had an unscored simulator or transport failure. Details: {log}", flush=True
                )
    result = collect(folder, checkpoint, weights, alias)
    print(
        f"{now()} Loop {passes}: {result['correct']}/48, macro={result['metrics']['macro_success_at_1']:.4f}",
        flush=True,
    )
    return passes, result


def run(checkpoint, output):
    checkpoint = checkpoint.resolve(strict=True)
    output.mkdir(parents=True, exist_ok=True)
    with (RUNS / ".selected-eval-resources.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=2) as pool:
            base, weights = pool.map(weights_digest, (directory("model"), checkpoint))
        if base != BASE_WEIGHTS:
            raise ValueError("The customer checkpoint differs from the original 12B IT release")
        portable = ("modeling_looped_gemma.py", "loop_readers.py")
        code = [
            HERE / "vllm_serve.sh",
            *(HERE / name for name in portable),
            *sorted(HERE.glob("vllm*.py")),
            *sorted((HERE / "vllm_plugin").rglob("*.py")),
            *sorted((HERE / "vllm_plugin").glob("*.toml")),
        ]
        serving_hashes = {str(p.relative_to(HERE)): sha(p) for p in code}
        portable_hashes = {name: sha(checkpoint / name) for name in portable}
        if any(portable_hashes[name] != serving_hashes[name] for name in portable):
            raise ValueError("The portable checkpoint modeling code differs from the source used for evaluation")
        manifest = {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": weights,
            "config_sha256": sha(checkpoint / "config.json"),
            "customer_sha256": base,
            "portable_files_sha256": portable_hashes,
            "serving_files_sha256": serving_hashes,
            "candidate_passes": list(PASSES),
        }
        identity = output / "loop-protocol.json"
        if identity.exists() and read(identity) != manifest:
            raise ValueError("The checkpoint, configuration or serving code changed. Use a fresh output directory.")
        save(identity, manifest)
        if all((output / f"loop{p}/scores.json").is_file() for p in PASSES):
            results = {p: collect(output / f"loop{p}", checkpoint, weights, f"gemma-loop{p}") for p in PASSES}
        else:
            with (
                server(
                    directory("model"),
                    CUSTOMER,
                    USER_PORT,
                    "3",
                    output / "customer-server.log",
                    images=False,
                    sequences_per_replica=len(PASSES) * WORKERS,
                ) as customer_url,
                ThreadPoolExecutor(max_workers=len(PASSES)) as pool,
            ):
                jobs = [pool.submit(evaluate, p, checkpoint, weights, output, customer_url) for p in PASSES]
                results = dict(job.result() for job in jobs)
        save(output / "paired-scores.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.checkpoint, args.output.resolve())
