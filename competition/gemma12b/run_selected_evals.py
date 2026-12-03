"""Evaluate the final checkpoint against all 414 selected development tasks; resume using the same run name."""

# ruff: noqa: T201
import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from contextlib import ExitStack, suppress
from datetime import UTC, datetime
from pathlib import Path

from agent_eval import AGENTS, MODEL_PORT, OPENHANDS, USER_PORT, python_for, server
from evaluate import correct, save, selected, weights_digest
from fetch import ASSETS, HERE, directory
from panel import OUT, digest, lines, read_lines
from swe_grading import WORKERS_ENV, add_grade_workers, grade_workers

RUNS = OUT / "runs"
BASE = "base-5shot-b200-32k-confirmation"
BASE_AGENTS = RUNS / f"{BASE}-extended.agents"
BASE_WEIGHTS = "ba5d5862a8b94ce4fffd162ef9e378f1a1ee1692ea1a3bec58f73b834d93d475"
COUNTS = {"aime": 30, "mmlu": 112, "screenspot": 64, "support": 48, "research": 64, "swe": 48, "app": 48}
BASE_DOMAINS = {
    "support": BASE_AGENTS / "support",
    "research": BASE_AGENTS / "research",
    "swe": RUNS / "base-openhands50-extended.agents/swe",
    "app": RUNS / "base-appworld-react50",
}
SWE_EXPORTER = "c86e75eb8afc57b38e9bb78f50421a5248279fbd4d507729483e187262234ab4"


class IncompleteStages(RuntimeError):
    """A native worker exited before its evaluation artifacts were complete."""


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def now():
    return datetime.now(UTC).isoformat()


def domain_protocol(folder, key):
    return read(folder / ("support-protocol.json" if key == "support" else "protocol.json"))


def panel_scores(name, weights):
    path = RUNS / f"{name}-extended.json"
    record = read(path)
    rows = selected("extended")
    ref = OUT / "references.jsonl"
    protocol = record["protocol"]
    baseline = read(RUNS / f"{BASE}-extended.json")["protocol"]
    require(
        record["weights_sha256"] == weights and protocol == baseline, f"Different panel weights or settings in {path}"
    )
    require(
        protocol["questions"] == digest(lines(rows)) and protocol["references"] == sha(ref),
        "Frozen panel or references changed",
    )
    require(
        protocol["agent_suite"] and protocol["budgets"] == dict.fromkeys(("aime", "mmlu", "screenspot"), 32768),
        "Selected panel decoding budget changed",
    )
    require(
        set(record["predictions"]) == {r["id"] for r in rows} == set(record["token_usage"]),
        "Incomplete standalone panel",
    )
    answers = {r["id"]: r["answer"] for r in read_lines(ref)}
    scores = {s: {} for s in ("aime", "mmlu", "screenspot")}
    for row in rows:
        key = row["id"]
        scores[row["source"]][key] = int(
            correct(row["source"], record["predictions"][key], answers[key], mmlu_pro_extraction=True)
        )
    return scores


def verify_protocol(folder, key, weights, checkpoint):
    baseline = domain_protocol(BASE_DOMAINS[key], key)
    active = domain_protocol(folder, key)
    ident = {
        "app": "checkpoint_sha256",
        "swe": "weights_sha256",
        "research": "checkpoint",
        "support": "checkpoint_sha256",
    }[key]
    require(active[ident] == weights and baseline[ident] == BASE_WEIGHTS, f"Wrong {key} weights")
    if key == "support":
        require(
            active["agent"]["root"] == str(checkpoint) and active["agent"]["max_model_len"] == 262144,
            "Unexpected customer-support candidate",
        )
        require(active["simulator"] == baseline["simulator"], "Customer simulator weights or context changed")
        for who in ("agent", "simulator"):
            active["llm_args"][who].pop("api_base")
            baseline["llm_args"][who].pop("api_base")
        active.pop("agent")
        baseline.pop("agent")
    else:
        active.pop("model")
        baseline.pop("model")
    if key == "swe":
        for item in (active, baseline):
            item.pop("predictions_sha256")
        old = baseline["implementations"]["swe_workspace.py"]
        require(
            active["implementations"]["swe_workspace.py"] in {old, SWE_EXPORTER},
            "Unexpected OpenHands workspace implementation",
        )
        baseline["implementations"]["swe_workspace.py"] = active["implementations"]["swe_workspace.py"]
    if key == "research" and active["adapter"] != baseline["adapter"]:
        approval = read(BASE_DOMAINS[key] / "recovery/compatible-adapters.json")
        require(
            (baseline["adapter"], active["adapter"]) == (approval["recorded_sha256"], approval["resumed_sha256"]),
            "Unexpected AgentHop adapter",
        )
        baseline["adapter"] = active["adapter"]
    active.pop(ident)
    baseline.pop(ident)
    require(active == baseline, f"Model-facing {key} protocol differs from the selected baseline")


def load_scores(name, paths, weights, checkpoint):
    domain_rows = read(OUT / "agent-panels/compare.json")
    result = panel_scores(name, weights)
    evidence = {"panel": RUNS / f"{name}-extended.json"}
    for key, folder in paths.items():
        verify_protocol(folder, key, weights, checkpoint)
        path = folder / ("adjudicated-scores.json" if key == "swe" else "scores.json")
        scores = read(path)["scores"]
        require(
            set(scores) == {r["id"] for r in domain_rows[key]}
            and all(type(v) in (int, bool) and v in (0, 1) for v in scores.values()),
            f"Invalid or incomplete {key} native scores",
        )
        if key == "swe":
            raw = read(folder / "scores.json")["scores"]
            require(
                raw.keys() == scores.keys()
                and all(raw[i] == v for i, v in scores.items() if i != "sphinx-doc__sphinx-9711"),
                "SWE adjudication changed unrelated outcomes",
            )
        if key == "app":
            independent = read(folder / "full-independent-grades.json")
            require(set(independent) == set(scores), "AppWorld independent verification is incomplete")
            for task, value in scores.items():
                r = read(folder / "tasks" / f"{task}.json")
                require(
                    r["id"] == task
                    and independent[task]["score"] == value
                    and (independent[task]["passed_checks"], independent[task]["total_checks"])
                    == (r["passed_tests"], r["num_tests"])
                    and r["score"] == value == int(r["passed_tests"] == r["num_tests"])
                    and r["num_tests"] > 0,
                    f"AppWorld official test counts disagree for {task}",
                )
        result[key] = scores
        evidence[key] = path
    require({k: len(v) for k, v in result.items()} == COUNTS, "Evaluation lacks one or more of the 414 tasks")
    return result, evidence


def metric(key, scores):
    if key == "support":
        parts = {}
        for row in read(OUT / "agent-panels/compare.json")[key]:
            parts.setdefault(row["domain"], []).append(scores[row["id"]])
        require(
            {k: len(v) for k, v in parts.items()} == {"airline": 10, "retail": 19, "telecom": 19},
            "Invalid support domain allocation",
        )
        return sum(sum(v) / len(v) for v in parts.values()) / len(parts)
    return sum(scores.values()) / len(scores)


def preflight():
    # Only local file and schema checks. No weights loaded, model/VM started or blind tasks evaluated.
    for key in ("app", "research", "support", "swe"):
        require(Path(python_for(key)).is_file(), f"Missing {key} environment")
    paths = [OPENHANDS, ASSETS / ".venv-agent-serve/bin/vllm", AGENTS / "swe_images.txt"]
    vm = OUT / "swe-vm"
    if not Path("/var/run/docker.sock").is_socket() and not os.environ.get("DOCKER_HOST"):
        paths += [
            vm / n
            for n in (
                "start-guest.sh",
                "guest-knownhosts",
                "vm-access-ed25519",
                "grading-overlay.qcow2",
                "qemu-root/usr/bin/qemu-system-x86_64",
            )
        ]
    require(all(p.is_file() for p in paths), "Missing prepared serving or sealed CPU guest resources")
    require(
        sha(AGENTS / "swe_images.txt") == "47285b8dd366ec82d741b17fcf20b935c8a143a86550ac496b6a053764344b83",
        "Official SWE fixture identities changed",
    )
    scores, _ = load_scores(BASE, BASE_DOMAINS, BASE_WEIGHTS, directory("model").resolve())
    expected = {"aime": 24, "mmlu": 88, "screenspot": 57, "swe": 16, "support": 25, "research": 34, "app": 28}
    require({k: sum(v.values()) for k, v in scores.items()} == expected, "Selected pre-SFT score anchor drifted")
    return scores


def stage_commands(model, alias, weights, name, folders):
    url = f"http://127.0.0.1:{MODEL_PORT}/v1"
    common = ["--model", alias, "--base-url", url]
    commands = {
        "panel": [
            sys.executable,
            HERE / "panel_http.py",
            *common,
            "--checkpoint",
            model,
            "--name",
            name,
            "--agent-suite",
            "--workers",
            "48",
        ]
    }
    for key in ("research", "support", "swe"):
        py, script = (
            (OPENHANDS, AGENTS / "swe_openhands.py") if key == "swe" else (python_for(key), AGENTS / f"{key}.py")
        )
        commands[key] = [py, script, "run", *common, "--output", folders[key], "--workers", "16"]
    commands["app"] = [
        python_for("app"),
        AGENTS / "run_app_react.py",
        *common,
        "--weights",
        weights,
        "--checkpoint",
        model,
        "--output",
        folders["app"],
        "--stage",
        "full",
        "--workers",
        "16",
    ]
    return commands


def ready_predictions(folder, weights):
    f = folder / "predictions.jsonl"
    if not f.exists() or not (folder / "protocol.json").exists():
        return False
    p = read(folder / "protocol.json")
    return (
        p.get("method") == "openhands-50"
        and p.get("weights_sha256") == weights
        and p.get("predictions_sha256") == sha(f)
    )


def run_jobs(commands, dest, env, state):
    failures = []
    jobs = {}
    with ExitStack() as stack:
        try:
            for key, cmd in commands.items():
                log = stack.enter_context((dest / f"{key}.log").open("ab"))
                jobs[key] = subprocess.Popen(
                    list(map(str, cmd)), env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
                state.setdefault(key, []).append({"started_at": now(), "pid": jobs[key].pid, "log": f"{key}.log"})
            save(dest / "stages.json", state)
            while jobs:
                for key, proc in list(jobs.items()):
                    rc = proc.poll()
                    if rc is None:
                        continue
                    state[key][-1].update(finished_at=now(), exit_code=rc)
                    print(f"{key} exited with {rc}", flush=True)
                    save(dest / "stages.json", state)
                    if rc:
                        failures.append(key)
                    del jobs[key]
                if jobs:
                    time.sleep(2)
        finally:
            for proc in jobs.values():
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
            for proc in jobs.values():
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
    return failures


def run(args):
    model = args.checkpoint.resolve(strict=True)
    state = read(model / "trainer_state.json")
    final_step = state["global_step"]
    require(
        model.name == f"checkpoint-{final_step}" and final_step > 0 and final_step == state["max_steps"],
        "The selected evaluation requires a completed final training checkpoint",
    )
    require(
        re.fullmatch(r"[A-Za-z0-9_-]+", args.name) and not args.name.startswith("base"),
        "Choose a new candidate run name.",
    )
    base_scores = preflight()
    weights = weights_digest(model)
    require(weights != BASE_WEIGHTS, "The candidate contains the unchanged base weights.")
    dest = RUNS / (args.name + ".selected")
    dest.mkdir(parents=True, exist_ok=True)
    folders = {k: dest / k for k in BASE_DOMAINS}
    for path in folders.values():
        path.mkdir(exist_ok=True)
    with (dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = {
            "name": args.name,
            "checkpoint": str(model),
            "global_step": final_step,
            "weights_sha256": weights,
            "baseline_weights_sha256": BASE_WEIGHTS,
            "compare_panel_sha256": sha(OUT / "agent-panels/compare.json"),
            "standalone_panel_sha256": sha(OUT / "panel.jsonl"),
            "reference_sha256": sha(OUT / "references.jsonl"),
            "runners": {
                p.name: sha(p)
                for p in [
                    AGENTS / f
                    for f in (
                        "serve.sh",
                        "swe_openhands.py",
                        "swe_openhands_sdk.py",
                        "swe_workspace.py",
                        "swe_selected_grade.py",
                        "app_selected_grade.py",
                        "research.py",
                        "support.py",
                        "app_react.py",
                        "run_app_react.py",
                    )
                ]
                + [HERE / "panel_http.py", HERE / "evaluate.py"]
            },
        }
        if (dest / "protocol.json").exists():
            require(
                read(dest / "protocol.json") == identity, "Checkpoint, frozen inputs or adapters differ from this run"
            )
        save(dest / "protocol.json", identity)
        alias = "gemma-" + weights[:16]
        state = read(dest / "stages.json") if (dest / "stages.json").exists() else {}
        commands = stage_commands(model, alias, weights, args.name, folders)
        for key, folder in folders.items():
            if (folder / "scores.json").exists() or (key == "swe" and ready_predictions(folder, weights)):
                del commands[key]
        main_panel = RUNS / f"{args.name}-extended.json"
        if main_panel.exists() and len(read(main_panel)["predictions"]) == 206:
            panel_scores(args.name, weights)
            del commands["panel"]
        env = {
            **os.environ,
            WORKERS_ENV: str(grade_workers(args.swe_grade_workers)),
            "HALO_EVAL_CHECKPOINT_SHA256": weights,
            "HALO_TAU2_USER_MODEL": "gemma-base",
            "HALO_TAU2_USER_BASE_URL": f"http://127.0.0.1:{USER_PORT}/v1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        }
        errors = []
        if commands:
            # One shared lock for these fixed-port, four-GPU evaluations across run names.
            with (RUNS / ".selected-eval-resources.lock").open("a") as lease, ExitStack() as servers:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                devices = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], text=True
                ).splitlines()
                require(len(devices) == 4 and all("B200" in d for d in devices), "Expected the four B200 node")
                processes = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
                ).strip()
                require(not processes, "GPU compute processes are active; retry after they finish.")
                need_customer = "support" in commands
                servers.enter_context(
                    server(
                        model,
                        alias,
                        MODEL_PORT,
                        "0,1,2" if need_customer else "0,1,2,3",
                        dest / "model-server.log",
                        images=True,
                    )
                )
                if need_customer:
                    require(weights_digest(directory("model")) == BASE_WEIGHTS, "Frozen customer weights changed.")
                    servers.enter_context(
                        server(
                            directory("model"),
                            "gemma-base",
                            USER_PORT,
                            "3",
                            dest / "customer-server.log",
                            images=False,
                        )
                    )
                errors = run_jobs(commands, dest, env, state)
        swe = folders["swe"]
        if not (swe / "scores.json").exists() and ready_predictions(swe, weights):
            errors += run_jobs(
                {"swe-grade": [OPENHANDS, AGENTS / "swe_openhands.py", "grade", "--output", swe]}, dest, env, state
            )
        if (folders["app"] / "scores.json").exists():
            errors += run_jobs(
                {"app-verify": [python_for("app"), AGENTS / "app_selected_grade.py", "--run", folders["app"]]},
                dest,
                env,
                state,
            )
        if (swe / "scores.json").exists():
            errors += run_jobs(
                {"swe-named": [python_for("swe"), AGENTS / "swe_selected_grade.py", "--output", swe]}, dest, env, state
            )
        if errors:
            raise IncompleteStages(
                f"Unfinished evaluation stages {errors}. See {dest}/stages.json and component logs."
            )
        scores, artifacts = load_scores(args.name, folders, weights, model)
        result = {}
        for key, after in scores.items():
            before = base_scores[key]
            require(before.keys() == after.keys(), f"Different {key} paired tasks")
            b, a = metric(key, before), metric(key, after)
            result[key] = {
                "n": len(after),
                "base_correct": sum(before.values()),
                "checkpoint_correct": sum(after.values()),
                "metric": "macro_success_at_1"
                if key == "support"
                else {"swe": "resolved_rate", "app": "tgc"}.get(key, "accuracy"),
                "base": b,
                "checkpoint": a,
                "delta_percentage_points": 100 * (a - b),
                "gained": [i for i in after if after[i] > before[i]],
                "lost": [i for i in after if after[i] < before[i]],
            }
        report = {
            "completed_at": now(),
            "weights_sha256": weights,
            "baseline_weights_sha256": BASE_WEIGHTS,
            "tasks": 414,
            "benchmarks": result,
            "source_artifacts": {
                k: {"path": str(p.relative_to(ASSETS)), "sha256": sha(p)} for k, p in artifacts.items()
            },
        }
        save(dest / "seven-scores.json", report)
        print(f"Verified 414 paired development results: {dest / 'seven-scores.json'}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, default=OUT / "checkpoints-6400-3ep/checkpoint-600")
    cli.add_argument("--name", default="sft-6400-3ep-step600")
    cli.add_argument(
        "--preflight", action="store_true", help="check all baseline scores and local dependencies before training"
    )
    add_grade_workers(cli)
    params = cli.parse_args()
    if params.preflight:
        preflight()
        print("Selected baseline, 414 task IDs and local worker resources verified.")
    else:

        def stop(_signum, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, stop)
        try:
            run(params)
        except IncompleteStages as exc:
            # The native runners retain completed trials and resume missing artifacts with the same seed.
            print(f"{exc} Resuming once from the saved progress.", flush=True)
            run(params)
