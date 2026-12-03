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
from contextlib import contextmanager, nullcontext
from pathlib import Path

import requests
from agents import app, research, support, swe
from evaluate import save, weights_digest
from fetch import ASSETS, HERE, directory
from panel import OUT, digest, lines

AGENTS = HERE / "agents"
DOMAINS = {
    "swe": (swe.prepare, ".venv-swe", 48, 48),
    "support": (support.prepare, "phase1/agent-envs/tau2-venv", 48, 48),
    "research": (research.prepare, "phase1/agent-envs/research", 64, 64),
    "app": (app.prepare, ".venv-appworld", 48, 168),
}
MODEL_PORT = 8000
USER_PORT = 8001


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


def protocol(compare, blind):
    files = [AGENTS / f"{k}.py" for k in DOMAINS] + [AGENTS / "serve.sh", Path(__file__)]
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
        "sampling": {
            "thinking": True,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "max_new_tokens_per_call": 32768,
            "server_context": 131072,
            "trials_per_task": 1,
            "seed": 42,
        },
        "user_simulator": {
            "model": "google/gemma-4-12B-it",
            "weights_sha256": weights_digest(directory("model")),
            "temperature": 0.0,
        },
        "serving_versions": json.loads(serving),
        "gpus_and_drivers": hardware[:4],
    }


@contextmanager
def server(checkpoint, model, port, devices, logfile):
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is already in use. Stop the conflicting server before resuming.")
    url = f"http://127.0.0.1:{port}/v1"
    with logfile.open("ab") as log, requests.Session() as session:
        session.trust_env = False
        proc = subprocess.Popen(
            ["bash", str(AGENTS / "serve.sh"), str(checkpoint), model, str(port), devices],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 1200
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Local model server exited with {proc.returncode}. See {logfile}")
                try:
                    reply = session.get(url + "/models", timeout=3)
                    if reply.ok and any(
                        m["id"] == model and m.get("max_model_len") == 131072 for m in reply.json()["data"]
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


def complete(out, key, rows, model_hash):
    path = out / key / "scores.json"
    if not path.exists():
        return None
    provenance_path = path.parent / ("support-protocol.json" if key == "support" else "protocol.json")
    provenance = json.loads(provenance_path.read_text())
    field = {"swe": "weights_sha256", "research": "checkpoint"}.get(key, "checkpoint_sha256")
    if provenance[field] != model_hash:
        raise ValueError(f"Domain results in {path} came from different weights")
    result = json.loads(path.read_text())
    if set(result["scores"]) != {r["id"] for r in rows} or any(v not in (0, 1) for v in result["scores"].values()):
        raise ValueError(f"Incomplete or invalid task scores in {path}")
    return result


def agents(args, model_hash):
    out = OUT / "runs" / f"{args.name}-extended.agents"
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        compare, blind = prepare()
        metadata = {"checkpoint_sha256": model_hash, "protocol": protocol(compare, blind)}
        identity = out / "protocol.json"
        if identity.exists() and json.loads(identity.read_text()) != metadata:
            raise ValueError(f"Checkpoint or protocol changed. Choose a new run name for {out}.")
        save(identity, metadata)
        name = "gemma-" + model_hash[:16]
        env = {
            **os.environ,
            "HALO_EVAL_CHECKPOINT_SHA256": model_hash,
            "HALO_TAU2_USER_MODEL": "gemma-base",
            "HALO_TAU2_USER_BASE_URL": f"http://127.0.0.1:{USER_PORT}/v1",
        }
        pending = [k for k in args.domains if complete(out, k, compare[k], model_hash) is None]
        swe_patches_ready = all((out / "swe/patches" / f"{r['id']}.json").is_file() for r in compare["swe"])
        needs_agent = any(k != "swe" or not swe_patches_ready for k in pending)
        errors = {}
        endpoint = (
            server(args.model, name, MODEL_PORT, "0,1", out / "model-server.log") if needs_agent else nullcontext(None)
        )
        with endpoint as base_url:
            for key in pending:
                folder = out / key
                folder.mkdir(exist_ok=True)
                try:
                    command = [python_for(key), str(AGENTS / f"{key}.py")]
                    if key == "swe" and swe_patches_ready:
                        subprocess.run([*command, "grade", "--output", str(folder)], env=env, check=True)
                        continue
                    user = (
                        server(directory("model"), "gemma-base", USER_PORT, "2,3", out / "user-server.log")
                        if key == "support"
                        else nullcontext()
                    )
                    with user:
                        generate = [*command, "run", "--model", name, "--base-url", base_url, "--output", str(folder)]
                        if key == "swe":
                            # Patches remain available for independent grading even on a node without Docker.
                            subprocess.run([*generate, "--generate-only"], env=env, check=True)
                            subprocess.run([*command, "grade", "--output", str(folder)], env=env, check=True)
                        else:
                            subprocess.run(generate, env=env, check=True)
                except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                    errors[key] = str(exc)
                    print(f"{key}: {exc}", file=sys.stderr, flush=True)
        results = {k: result for k in DOMAINS if (result := complete(out, k, compare[k], model_hash)) is not None}
        save(
            out / "status.json",
            {"completed": list(results), "pending": sorted(DOMAINS.keys() - results.keys()), "errors": errors},
        )
        if results.keys() == DOMAINS.keys():
            save(out / "summary.json", {**metadata, "domains": results})
        if missing := set(args.domains) - results.keys():
            raise SystemExit(f"Pending domain results: {sorted(missing)}. See {out}/status.json and domain logs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    for label in ("eval", "agents"):
        cmd = sub.add_parser(label)
        cmd.add_argument("--name", required=True)
        cmd.add_argument("--model", type=Path, default=directory("model"))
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
    args.model = args.model.resolve(strict=True)
    if args.action == "eval":
        full = args.panel == "extended" and not args.generation_only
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
        args.domains = list(DOMAINS)
        raw = json.loads((OUT / "runs" / f"{args.name}-extended.json").read_text())
        model_hash = raw["weights_sha256"]
    else:
        model_hash = weights_digest(args.model)
    agents(args, model_hash)


if __name__ == "__main__":
    main()
