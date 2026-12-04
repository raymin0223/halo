"""Run the extended Gemma evaluation, including four environment-scored development panels."""

# ruff: noqa: T201
import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from pathlib import Path

import requests
from agents import app, research, support, swe
from evaluate import save, selected, weights_digest
from fetch import ASSETS, HERE, directory
from panel import OUT, digest, lines
from swe_grading import WORKERS_ENV, add_grade_workers, grade_workers, preserve_grader

AGENTS = HERE / "agents"
OPENHANDS = ASSETS / ".venv-openhands/bin/python"
DOMAINS = {
    "swe": (swe.prepare, ".venv-swe", 48, 48),
    "support": (support.prepare, "phase1/agent-envs/tau2-venv", 48, 48),
    "research": (research.prepare, "phase1/agent-envs/research", 64, 64),
    "app": (app.prepare, ".venv-appworld", 48, 168),
}
MODEL_PORT = 18760
USER_PORT = 18761
CONTEXT = 262144


def prepare():
    location = OUT / "agent-panels"
    location.mkdir(parents=True, exist_ok=True)
    compare, blind = {}, {}
    for key, (selection, _, n, m) in DOMAINS.items():
        a, b = selection()
        if len(a) != n or len(b) != m or len({r["id"] for r in a + b}) != n + m:
            raise ValueError(f"Invalid {key} task counts or duplicate task IDs")
        if {r["group"] for r in a} & {r["group"] for r in b}:
            raise ValueError(f"Development and final {key} groups overlap")
        compare[key], blind[key] = a, b
    for role, rows in (("compare", compare), ("blind_final", blind)):
        save(location / f"{role}.json", rows)
    return compare, blind


def python_for(key):
    path = ASSETS / DOMAINS[key][1] / "bin/python"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run agents/setup_agents.sh first.")
    return str(path)


def protocol(compare, blind, base_hash):
    files = [AGENTS / f"{k}.py" for k in DOMAINS] + [AGENTS / "serve.sh"]
    files.extend(AGENTS / name for name in ("swe_openhands.py", "swe_openhands_sdk.py", "swe_workspace.py"))
    serving = subprocess.check_output(
        [
            str(ASSETS / ".venv-agent-serve/bin/python"),
            "-c",
            "import json; from importlib.metadata import version; "
            "print(json.dumps({p:version(p) for p in ('vllm','torch','transformers')}))",
        ],
        text=True,
    )
    hardware = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True
    ).splitlines()
    return {
        "compare": {k: digest(lines(v)) for k, v in compare.items()},
        "blind_final": {k: digest(lines(v)) for k, v in blind.items()},
        "implementations": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "swe_method": "openhands-50",
        "sampling": {
            "thinking": True,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "max_new_tokens_per_call": 32768,
            "server_context": CONTEXT,
            "trials_per_task": 1,
            "seed": 42,
        },
        "user_simulator": {
            "model": "google/gemma-4-12B-it",
            "weights_sha256": base_hash,
            "temperature": 0.0,
            "customer_guidelines_addition": support.CUSTOMER_GUIDELINES_ADDITION,
        },
        "serving_versions": json.loads(serving),
        "gpus_and_drivers": hardware[:4],
    }


@contextmanager
def server(checkpoint, model, port, devices, logfile, *, images, sequences_per_replica=32, launch_command=None):
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is already in use. Stop the conflicting server before resuming.")
    url = f"http://127.0.0.1:{port}/v1"
    with logfile.open("ab") as log, requests.Session() as session:
        session.trust_env = False
        proc = subprocess.Popen(
            launch_command or ["bash", str(AGENTS / "serve.sh"), str(checkpoint), model, str(port), devices],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={
                **os.environ,
                "HALO_EVAL_REPLICAS": str(len(devices.split(","))),
                "HALO_EVAL_BATCH": str(sequences_per_replica),
                "HALO_EVAL_IMAGES": str(int(images)),
                "HALO_EVAL_CONTEXT": str(CONTEXT),
            },
        )
        try:
            deadline = time.monotonic() + 1200
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Local model server exited with {proc.returncode}. See {logfile}")
                try:
                    reply = session.get(url + "/models", timeout=3)
                    if reply.ok and any(
                        m["id"] == model and m.get("max_model_len") == CONTEXT for m in reply.json()["data"]
                    ):
                        break
                except (requests.ConnectionError, requests.Timeout):
                    pass
                time.sleep(2)
            else:
                raise TimeoutError(f"Model server readiness timed out. See {logfile}")
            yield url
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def complete(out, key, rows, metadata):
    path = out / key / "scores.json"
    if not path.exists():
        return None
    provenance_path = path.parent / ("support-protocol.json" if key == "support" else "protocol.json")
    provenance = json.loads(provenance_path.read_text())
    field = {"swe": "weights_sha256", "research": "checkpoint"}.get(key, "checkpoint_sha256")
    if provenance[field] != metadata["checkpoint_sha256"]:
        raise ValueError(f"Domain results in {path} came from different weights")
    if key == "swe" and provenance.get("method") != metadata["protocol"].get("swe_method"):
        raise ValueError(f"SWE scores in {path} use a different repository-access protocol")
    if key == "support":
        protocol = metadata["protocol"]
        expected_instructions = protocol["user_simulator"].get("customer_guidelines_addition")
        if (
            provenance["runner_sha"] != protocol["implementations"]["support.py"]
            or provenance["panel_digest"] != support.sha(rows)
            or provenance.get("customer_guidelines_addition") != expected_instructions
        ):
            raise ValueError(f"Support scores in {path} used different tasks, runner, or customer instructions")
    result = json.loads(path.read_text())
    if set(result["scores"]) != {r["id"] for r in rows} or any(v not in (0, 1) for v in result["scores"].values()):
        raise ValueError(f"Incomplete or invalid task scores in {path}")
    return result


def progress(name):
    runs = OUT / "runs"
    standalone = runs / f"{name}-extended.json"
    agents_dir = runs / f"{name}-extended.agents"
    if not standalone.exists() and not agents_dir.exists():
        raise FileNotFoundError(f"No extended evaluation named {name}")
    predictions = json.loads(standalone.read_text())["predictions"] if standalone.exists() else {}
    rows = selected("extended")
    coverage = {}
    for source in sorted({r["source"] for r in rows}):
        ids = {r["id"] for r in rows if r["source"] == source}
        coverage[source] = {"completed": len(ids.intersection(predictions)), "total": len(ids)}
    paths = {"app": "tasks", "research": "trajectories", "swe": "patches", "support": "support-trials"}
    domains = json.loads((OUT / "agent-panels/compare.json").read_text())
    for key, folder in paths.items():
        ids = [r["id"] for r in domains[key]]
        filenames = [support.sha(k) for k in ids] if key == "support" else ids
        count = sum((agents_dir / key / folder / f"{item}.json").is_file() for item in filenames)
        coverage[key] = {"completed": count, "total": len(ids)}
    grades = agents_dir / "swe/scores.json"
    coverage["swe"]["officially_graded"] = len(json.loads(grades.read_text())["scores"]) if grades.exists() else 0
    return coverage


def collect(out, compare, metadata, errors):
    results = {key: result for key in DOMAINS if (result := complete(out, key, compare[key], metadata)) is not None}
    status = {"completed": list(results), "pending": sorted(DOMAINS.keys() - results.keys()), "errors": errors}
    save(out / "status.json", status)
    if results.keys() == DOMAINS.keys():
        save(out / "summary.json", {**metadata, "domains": results})
    return status


def batched(args, *, with_panel=False):
    out = OUT / "runs" / f"{args.name}-extended.agents"
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        compare, blind = prepare()
        checkpoint_hash = weights_digest(args.model)
        base = directory("model").resolve()
        identity = out / "protocol.json"
        if args.action == "collect" and identity.exists():
            # Reporting an existing run must use the model-facing protocol that produced it.
            metadata = json.loads(identity.read_text())
            if metadata["checkpoint_sha256"] != checkpoint_hash:
                raise ValueError(f"Checkpoint differs from the recorded run in {out}")
            for role, panels in (("compare", compare), ("blind_final", blind)):
                if metadata["protocol"][role] != {k: digest(lines(v)) for k, v in panels.items()}:
                    raise ValueError(f"The {role} tasks differ from the recorded run in {out}")
        else:
            base_hash = checkpoint_hash if args.model == base else weights_digest(base)
            metadata = {"checkpoint_sha256": checkpoint_hash, "protocol": protocol(compare, blind, base_hash)}
            if identity.exists():
                prior = json.loads(identity.read_text())
                # Older manifests included the reporting CLI alongside the model-facing adapters.
                recorded = prior["protocol"]["implementations"].pop(Path(__file__).name, None)
                preserve_grader(
                    metadata["protocol"]["implementations"], prior["protocol"]["implementations"], "swe.py"
                )
                if prior != metadata:
                    raise ValueError(f"Checkpoint or protocol changed. Choose a new run name for {out}.")
                if recorded:
                    save(out / "initial-collector.json", {"sha256": recorded})
            save(identity, metadata)
        previous = out / "status.json"
        errors = json.loads(previous.read_text())["errors"] if previous.exists() else {}
        status = collect(out, compare, metadata, errors)
        if args.action == "collect":
            print(json.dumps(status, indent=2))
            return
        pending = set(args.domains) & set(status["pending"])
        name = "gemma-base" if checkpoint_hash == base_hash else "gemma-" + checkpoint_hash[:16]
        swe_predictions = out / "swe/predictions.jsonl"
        swe_identity = out / "swe/protocol.json"
        swe_ready = (
            swe_predictions.is_file()
            and swe_identity.is_file()
            and json.loads(swe_identity.read_text()).get("predictions_sha256")
            == hashlib.sha256(swe_predictions.read_bytes()).hexdigest()
        )
        needs_server = with_panel or bool(pending - {"swe"}) or ("swe" in pending and not swe_ready)
        needs_user = "support" in pending and checkpoint_hash != base_hash
        commands = {}
        with ExitStack() as stack:
            url = f"http://127.0.0.1:{MODEL_PORT}/v1"
            if needs_server:
                devices = "0,1,2" if needs_user else "0,1,2,3"
                stack.enter_context(
                    server(args.model, name, MODEL_PORT, devices, out / "model-server.log", images=True)
                )
            user_url = (
                stack.enter_context(server(base, "gemma-base", USER_PORT, "3", out / "user-server.log", images=False))
                if needs_user
                else url
            )
            env = {
                **os.environ,
                WORKERS_ENV: str(grade_workers(args.swe_grade_workers)),
                "HALO_EVAL_CHECKPOINT_SHA256": checkpoint_hash,
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "HALO_TAU2_USER_MODEL": "gemma-base",
                "HALO_TAU2_USER_BASE_URL": user_url,
            }
            for key in pending:
                folder = out / key
                folder.mkdir(exist_ok=True)
                cli = [python_for(key), "-u", str(AGENTS / f"{key}.py")]
                if key == "swe":
                    cli = [str(OPENHANDS), "-u", str(AGENTS / "swe_openhands.py")]
                generate = [
                    *cli,
                    "run",
                    "--model",
                    name,
                    "--base-url",
                    url,
                    "--output",
                    str(folder),
                    "--workers",
                    str(args.swe_workers) if key == "swe" else "16",
                ]
                if key == "swe":
                    if not swe_ready:
                        commands[key] = generate
                else:
                    commands[key] = generate
            if with_panel:
                cmd = [
                    sys.executable,
                    "-u",
                    str(HERE / "panel_http.py"),
                    "--base-url",
                    url,
                    "--model",
                    name,
                    "--checkpoint",
                    str(args.model),
                    "--name",
                    args.name,
                    "--workers",
                    "48",
                ]
                commands["panel"] = [*cmd, "--agent-suite"] if args.domains else cmd

            def execute(key, cmd):
                with (out / f"{key}.log").open("ab") as log:
                    subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

            with ThreadPoolExecutor(max_workers=len(DOMAINS) + 1) as pool:
                jobs = {pool.submit(execute, k, cmd): k for k, cmd in commands.items()}
                for job in as_completed(jobs):
                    key = jobs[job]
                    try:
                        job.result()
                        errors.pop(key, None)
                    except (OSError, subprocess.CalledProcessError) as exc:
                        errors[key] = str(exc)
                    collect(out, compare, metadata, errors)
        if "swe" in pending and (swe_ready or "swe" not in errors):
            folder = out / "swe"
            grade = [str(OPENHANDS), str(AGENTS / "swe_openhands.py"), "grade", "--output", str(folder)]
            try:
                execute("swe", grade)
                errors.pop("swe", None)
            except (OSError, subprocess.CalledProcessError) as exc:
                errors["swe"] = str(exc)
        status = collect(out, compare, metadata, errors)
        missing = set(args.domains) & set(status["pending"])
        if missing or (with_panel and "panel" in errors):
            raise SystemExit(f"Evaluation incomplete. See {out}/status.json and the component logs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    sub.add_parser("progress").add_argument("--name", required=True)
    for label in ("eval", "agents", "collect"):
        cmd = sub.add_parser(label)
        cmd.add_argument("--name", required=True)
        cmd.add_argument("--model", type=Path, default=directory("model"))
        add_grade_workers(cmd)
        cmd.add_argument("--swe-workers", type=int, choices=range(1, 17), default=16, help="concurrent SWE workspaces")
        if label == "eval":
            cmd.add_argument("--panel", choices=("extended", "quick", "smoke"), default="extended")
            cmd.add_argument("--include-nll", action="store_true", help="also score the 16 held-out demonstrations")
            cmd.add_argument("--generation-only", action="store_true", help="run the standalone generation panel")
        else:
            cmd.add_argument("--domains", nargs="+", choices=tuple(DOMAINS), default=list(DOMAINS))
    args = parser.parse_args()
    if args.action == "prepare":
        compare, blind = prepare()
        print(json.dumps({k: {"compare": len(compare[k]), "blind_final": len(blind[k])} for k in DOMAINS}, indent=2))
        return
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        parser.error("Use a simple run name")
    if args.action == "progress":
        print(json.dumps(progress(args.name), indent=2))
        return
    args.model = args.model.resolve(strict=True)
    if args.action == "eval":
        full = args.panel == "extended" and not args.generation_only
        args.domains = list(DOMAINS) if full else []
        if args.panel == "extended" and not args.include_nll:
            batched(args, with_panel=True)
            return
        command = [
            sys.executable,
            str(HERE / "evaluate.py"),
            "run",
            "--model",
            str(args.model),
            "--name",
            args.name,
            "--panel",
            args.panel,
        ]
        if args.include_nll:
            command.append("--include-nll")
        if full:
            command.append("--agent-suite")
        subprocess.run(command, check=True)
        if not full:
            return
    batched(args)


if __name__ == "__main__":
    main()
