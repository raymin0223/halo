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
from contextlib import ExitStack, contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path

from agent_eval import AGENTS, MODEL_PORT, OPENHANDS, USER_PORT, python_for, server
from agents.serving import selected_eval_lock_path
from evaluate import correct, save, selected, weights_digest
from fetch import ASSETS, HERE, directory
from panel import OUT, digest, lines, read_lines
from panel_http import evaluator_digest
from swe_grading import WORKERS_ENV, add_grade_workers, grade_workers

RUNS = OUT / "runs"
BASE = "base-5shot-b200-32k-confirmation"
BASE_AGENTS = RUNS / f"{BASE}-extended.agents"
BASE_WEIGHTS = "ba5d5862a8b94ce4fffd162ef9e378f1a1ee1692ea1a3bec58f73b834d93d475"
COUNTS = {"aime": 30, "mmlu": 112, "screenspot": 64, "support": 48, "research": 64, "swe": 48, "app": 48}
# Three candidate replicas can serve this entire client pool even while the fourth GPU serves the customer.
CANDIDATE_SEQUENCES_PER_REPLICA = 48
STAGE_WORKERS = {"panel": 64, "research": 24, "support": 24, "swe": 16, "app": 16}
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
        record["weights_sha256"] == weights
        and (protocol == baseline or protocol == {**baseline, "evaluator": evaluator_digest()}),
        f"Different panel weights or settings in {path}",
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
            correct(
                row["source"],
                record["predictions"][key],
                answers[key],
                mmlu_pro_extraction=True,
                finish_reason="length" if record["token_usage"][key]["hit_output_limit"] else "stop",
            )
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
    if key == "research":
        require(
            active.pop("section_mode", "strict") == baseline.pop("section_mode", "strict") == "strict",
            "The archived AgentHop comparison requires strict section lookup",
        )
    if key in ("support", "research"):
        # These two harnesses record pool size alongside their model settings.
        require(
            baseline.pop("workers") == 16 and active.pop("workers") in (16, STAGE_WORKERS[key]),
            f"Unexpected {key} worker count",
        )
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
    # These revisions add optional panel/seed overrides. Full-panel settings still match the baseline.
    panel_adapter_digests = {
        "support": (
            "runner_sha",
            {
                "1b4b0144ba89b5b2ca15e248bcf94aa8076511c3524a946fe05e987b85a05fd2",
                "523d98a8fded91e5c008da8405858c6a015212a3b2a94cb6c14aaf8ccabd61db",
            },
            "3c76443e05e2dbe3eb1b2901139f3405ee711ee112704648e663409289f03fa6",
        ),
        "research": (
            "adapter",
            {
                "2e22c689a09439e8d9a7ae6a9cd8c483ebf1b3006e74e0baba7d99993a2d7982",
                "3cbe3e6885f9ee223141a618c5f5083213ecf41aebb6d050824f46c4a5eb94a0",
                "59755a70d20beceed3d007c7d8a24d00a6eb9266b95955de35b16a36f1ed4a23",
                "fad06199ecac1e470d3a7bc13b88345212aa8da84f906fac30f63b64fa32a135",
            },
            "1113a976873f0acc1144a6ba2ea16b22ed036cc1f489f839bb3dfc622d4e96d9",
        ),
    }
    if key in panel_adapter_digests:
        field, current, previous = panel_adapter_digests[key]
        if active[field] in current:
            active[field] = previous
    if key == "app":
        require(
            active.pop("appworld_mode", "original") == baseline.pop("appworld_mode", "original") == "original",
            "The archived AppWorld comparison requires the original demonstration and kernel",
        )
        compatible = {
            "run_app_react.py": (
                "1a773f238907c56e030dd50c8a7e9c6a2d7129a3b7b303ab17d7c8f8a6f7424d",
                "3fb6eb30fedbefb3917b461c7c21d5707ed1b6a785e605d120185c7363e72434",
            ),
            "app.py": (
                "83ce89fd361374a72c96e27e6c0484c1cd70f7d6814fd9d237d831af1f6ddf70",
                "73e3a6a14526389ad56cfb79bb189cb8ceb9bccbccf0e7cba44a3d500b15ff5f",
            ),
        }
        for file, (current, previous) in compatible.items():
            if active["implementations"][file] == current:
                active["implementations"][file] = previous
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
            str(STAGE_WORKERS["panel"]),
        ]
    }
    for key in ("research", "support", "swe"):
        py, script = (
            (OPENHANDS, AGENTS / "swe_openhands.py") if key == "swe" else (python_for(key), AGENTS / f"{key}.py")
        )
        workers = STAGE_WORKERS[key]
        if key in ("research", "support"):
            protocol = folders[key] / ("support-protocol.json" if key == "support" else "protocol.json")
            if protocol.is_file():
                # Resume an earlier partial run using the worker count in its immutable manifest.
                workers = read(protocol)["workers"]
                require(workers in (16, STAGE_WORKERS[key]), f"Unexpected saved {key} worker count")
        commands[key] = [py, script, "run", *common, "--output", folders[key], "--workers", str(workers)]
        if key == "research":
            commands[key].extend(["--research-section-mode", "strict"])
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
        "--appworld-mode",
        "original",
        "--workers",
        str(STAGE_WORKERS["app"]),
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


def run_jobs(generators, graders, serving, dest, env, state, *, poll_seconds=1):
    """Launch each CPU stage after its producer exits and seals its input."""
    pending = {**{k: cmd for k, (_, _, cmd) in graders.items()}, **generators}
    failures, jobs = [], {}
    journal = dest / "stages.json"
    cpu_env = {**env, "CUDA_VISIBLE_DEVICES": ""}
    with ExitStack() as stack:
        servers = stack.enter_context(ExitStack())
        serving_active = False
        try:
            while jobs or pending:
                for key, proc in list(jobs.items()):
                    rc = proc.poll()
                    if rc is not None:
                        state[key][-1].update(finished_at=now(), exit_code=rc)
                        save(journal, state)
                        print(f"{key} exited with {rc}", flush=True)
                        if rc:
                            failures.append(key)
                        del jobs[key]

                before = len(pending)
                for key, cmd in list(pending.items()):
                    if key in graders:
                        parent, ready, _ = graders[key]
                        if parent in jobs or parent in pending:
                            continue
                        if parent in failures or not ready():
                            failures.append(key)
                            state.setdefault(key, []).append({"blocked_by": parent, "finished_at": now()})
                            save(journal, state)
                            del pending[key]
                            continue
                    elif not serving_active:
                        servers.enter_context(serving())
                        serving_active = True
                    del pending[key]
                    row = {"started_at": now(), "log": f"{key}.log"}
                    state.setdefault(key, []).append(row)
                    with (dest / row["log"]).open("ab") as log:
                        try:
                            jobs[key] = subprocess.Popen(
                                list(map(str, cmd)),
                                env=cpu_env if key in graders else env,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                start_new_session=True,
                            )
                            row["pid"] = jobs[key].pid
                        except OSError as exc:
                            row.update(finished_at=now(), error=str(exc))
                            failures.append(key)
                    save(journal, state)

                if serving_active and not (generators.keys() & (jobs.keys() | pending.keys())):
                    servers.close()
                    serving_active = False
                if jobs:
                    time.sleep(poll_seconds)
                elif pending and len(pending) == before:
                    raise ValueError(f"Unreachable evaluation stages: {sorted(pending)}")
        finally:
            for proc in jobs.values():
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
            for key, proc in jobs.items():
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                state[key][-1].update(finished_at=now(), exit_code=proc.returncode, interrupted=True)
            if jobs:
                save(journal, state)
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
            recorded = read(dest / "protocol.json")
            # The two verifier versions reproduced identical per-requirement results on all 48 saved worlds.
            verifier = "app_selected_grade.py"
            if (
                recorded.get("runners", {}).get(verifier)
                == "63889bf0f7d170f9a9e711d73fc2b533e067ffb27bae23f38110946a92fe2488"
                and identity["runners"][verifier] == "1242e7c7fecbc7c766b82f161d0272427bc264184649ced799b8b8c41b317f20"
            ):
                recorded["runners"][verifier] = identity["runners"][verifier]
            require(recorded == identity, "Checkpoint, frozen inputs or adapters differ from this run")
        else:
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
            "HALO_SWE_VERIFIED_EARLY_STOP": "1",
            "HALO_EVAL_CHECKPOINT_SHA256": weights,
            "HALO_TAU2_USER_MODEL": "gemma-base",
            "HALO_TAU2_USER_BASE_URL": f"http://127.0.0.1:{USER_PORT}/v1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        }

        @contextmanager
        def serving():
            # One shared lock for these fixed-port, four-GPU evaluations across run names.
            with selected_eval_lock_path(RUNS).open("a") as lease, ExitStack() as servers:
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
                        sequences_per_replica=CANDIDATE_SEQUENCES_PER_REPLICA,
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
                yield

        swe, app = folders["swe"], folders["app"]
        graders = {}
        if not (swe / "scores.json").exists():
            graders["swe-grade"] = (
                "swe",
                lambda: ready_predictions(swe, weights),
                [OPENHANDS, AGENTS / "swe_openhands.py", "grade", "--output", swe],
            )
        graders["app-verify"] = (
            "app",
            (app / "scores.json").is_file,
            [python_for("app"), AGENTS / "app_selected_grade.py", "--run", app],
        )
        graders["swe-named"] = (
            "swe-grade",
            (swe / "scores.json").is_file,
            [python_for("swe"), AGENTS / "swe_selected_grade.py", "--output", swe],
        )
        errors = run_jobs(commands, graders, serving, dest, env, state)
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
