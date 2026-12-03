"""Launch a paired AppWorld development run on the local Gemma replicas."""

import argparse
import os
import re
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

from agent_eval import AGENTS, OUT, python_for, server
from evaluate import weights_digest
from fetch import directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", type=Path, default=directory("model"))
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--stage", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--base-url", help="reuse an already running local endpoint for the same checkpoint")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        parser.error("Use a simple run name.")
    model = args.model.resolve(strict=True)
    weights = weights_digest(model)
    alias = "gemma-base" if model == directory("model").resolve() else "gemma-" + weights[:16]
    out = OUT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    port = 18762
    endpoint = args.base_url or f"http://127.0.0.1:{port}/v1"
    serving = (
        nullcontext()
        if args.base_url
        else server(model, alias, port, "0,1,2,3", out / "model-server.log", images=False)
    )
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with serving:
        subprocess.run(
            [
                python_for("app"),
                "-u",
                AGENTS / "run_app_react.py",
                "--output",
                out,
                "--model",
                alias,
                "--checkpoint",
                model,
                "--weights",
                weights,
                "--base-url",
                endpoint,
                "--workers",
                str(args.workers),
                "--stage",
                args.stage,
            ],
            env=env,
            check=True,
        )
    if args.stage == "full":
        subprocess.run([sys.executable, AGENTS / "app_react_report.py", "--run", out], check=True)


if __name__ == "__main__":
    main()
