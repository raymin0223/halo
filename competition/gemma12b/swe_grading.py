"""Execution settings for the official SWE-bench grader, independent of model sampling."""

import json
import os
import sys
from pathlib import Path

WORKERS_ENV = "HALO_SWE_GRADE_WORKERS"
DEFAULT_WORKERS = 2
# Exact historical-source migrations. Resuming with any other implementation still fails.
NATIVE_BEFORE = "9c9fea215bdfcb4d75de61ba126499e879513c23838d21ebd1b46acbc2df0967"
NATIVE_AFTER = "43562bda817b6fbd3b26e50ef32f84ad42e17072d52efd4eb6e474fb2149c648"
VERIFIED_GATE_GRADER = "819d4e6ad841c5a1c2cf979d51a5c80da6ed9db7d83aed97d8f2d8332c1e5260"
CAPPED_BEFORE = "1238f2dd81fe302ef70d4f5e5574678ad8041ec29f6617e7cba5ca1b69cbed3a"
CAPPED_AFTER = "50bea205e68cc7958540b29786ffd1fc73c36e6e05dc1ccdf9cd6eb0c838de55"
BM25_VERBATIM = "37ecb2f4087de5383396ae6a6c0ed6d34d399541533d65319db17174ad442871"


def add_grade_workers(parser):
    parser.add_argument(
        "--swe-grade-workers",
        "--grade-workers",
        type=int,
        metavar="N",
        choices=range(1, 49),
        help=f"concurrent official SWE test containers, 1–48 (default ${WORKERS_ENV} or {DEFAULT_WORKERS})",
    )


def grade_workers(value=None):
    raw = os.environ.get(WORKERS_ENV, str(DEFAULT_WORKERS)) if value is None else value
    try:
        n = int(raw)
    except (ValueError, TypeError):
        raise ValueError(f"{WORKERS_ENV} must be an integer from 1 to 48") from None
    if n not in range(1, 49):
        raise ValueError(f"{WORKERS_ENV} must be an integer from 1 to 48")
    return n


def preserve_grader(identity, recorded, key):
    """Keep the original source evidence only for a specifically verified compatible revision."""
    compatible = {
        NATIVE_AFTER: {NATIVE_BEFORE, BM25_VERBATIM},
        CAPPED_AFTER: {CAPPED_BEFORE},
        VERIFIED_GATE_GRADER: {NATIVE_AFTER, NATIVE_BEFORE, BM25_VERBATIM},
    }
    if recorded.get(key) in compatible.get(identity[key], ()):
        identity[key] = recorded[key]


if __name__ == "__main__":
    # Run in the native SWE environment and its output directory. The caller owns the guest.
    from swebench.harness.reporting import make_run_report

    import docker

    preds, dataset, run_id = sys.argv[1:]
    predictions = [json.loads(line) for line in Path(preds).read_bytes().splitlines()]
    instances = [json.loads(line) for line in Path(dataset).read_bytes().splitlines()]
    client = docker.from_env()
    try:
        make_run_report({r["instance_id"]: r for r in predictions}, instances, run_id, client, namespace="swebench")
    finally:
        client.close()
