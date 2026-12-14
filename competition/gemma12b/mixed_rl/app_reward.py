"""Per-episode native application tools and terminal rewards for Halo."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from competition.gemma12b.mixed_rl import appworld_native

ROOT = Path(__file__).resolve().parents[3]
POOL = ROOT / "private_record/phase1/mixed-rl/app"
SOURCES = ROOT / "private_record/sources/mixed-rl-app"
WORKER = Path(__file__).with_name("app_worker.py")
FROZEN_WORKSPACE_DELIVERABLES = {
    "brand_reputation_alert_queue": ("alert_queue.csv", "brand_risk_summary.json"),
    "deicing_invoice_reconciliation": ("approved_payments.csv", "discrepancy_report.csv"),
    "fraud_screening_order_queue": ("fraud_review_queue.csv",),
}


def worker(op, work, fixture, code=None, **data):
    """Run a fresh offline worker. Exceptions are infrastructure failures."""
    python = os.environ.get("HALO_APP_RL_PYTHON", str(POOL / "venv/bin/python"))
    work, fixture = Path(work).resolve(), Path(fixture).resolve()
    with tempfile.TemporaryDirectory(prefix="halo-app-native-") as scratch:
        payload = dict(op=op, work=str(work), fixture=str(fixture), scratch=scratch, **data)
        if code:
            payload["code"] = str(code)
        with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
            proc = subprocess.run(
                [python, "-I", "-B", str(WORKER)],
                input=json.dumps(payload).encode(),
                stdout=output,
                stderr=errors,
                timeout=60,
                cwd=scratch,
                env={
                    "PATH": "/usr/bin:/bin",
                    "LANG": "C.UTF-8",
                    "TZ": "UTC",
                    "TMPDIR": str(work),
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                },
            )
            if proc.returncode:
                errors.seek(max(0, errors.tell() - 1400))
                detail = errors.read(1400).decode(errors="replace")
                raise RuntimeError(f"{op} failed ({proc.returncode}): {detail}")
            if output.tell() > 4 * 1024**2:
                raise RuntimeError(f"{op} exceeded output limit")
            output.seek(0)
            return json.load(output)


def fixture(row):
    return POOL / "fixtures" / row["source"] / row["fixture"]


def start_app(row, episode_dir):
    """Create a new dedicated episode directory for one rollout."""
    base, dest = fixture(row), Path(episode_dir)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    shutil.copyfile(base / "initial.db", dest / "state.db")
    if row["source"] == "tasksync":
        shutil.copytree(base / "workspace", dest / "workspace")
    return dest


def app_tools(row, episode_dir):
    base = fixture(row)
    if row["source"] == "awm":
        return json.loads((base / "tools.json").read_text())
    tools = worker("sync_tools", episode_dir, base, base / "env.py")
    tools["workspace_python"] = {
        "description": "Run Python over the current workspace files. Print any desired output.",
        "parameters": {"type": "object", "properties": {"python": {"type": "string"}}, "required": ["python"]},
    }
    return tools


def app_action(row, episode_dir, **action):
    """AWM takes method, path, params and body; TaskSync takes name and arguments."""
    base = fixture(row)
    if row["source"] == "awm":
        method = action["method"].upper()
        path = action["path"]
        if (
            method not in {"GET", "POST", "PUT", "DELETE", "PATCH"}
            or not path.startswith("/")
            or path.startswith("//")
        ):
            raise ValueError("invalid local API action")
        return worker(
            "http_action",
            episode_dir,
            base,
            base / "env.py",
            method=method,
            path=path,
            params=action.get("params"),
            body=action.get("body"),
        )
    if action["name"] == "workspace_python":
        return worker("workspace_python", episode_dir, base, python=action["arguments"]["python"])
    return worker(
        "sync_tool", episode_dir, base, base / "env.py", name=action["name"], arguments=action.get("arguments", {})
    )


def grade_app(row, evidence):
    if row["source"] == appworld_native.SOURCE:
        return appworld_native.grade(row, evidence)
    base = fixture(row)
    work, answer = Path(evidence["episode_dir"]), evidence.get("final_answer", "")
    if row["source"] == "awm":
        return worker("awm_grade", work, base, base / row["verifier"], answer=answer)
    # Grade against an isolated copy; a native grader may write auxiliary files.
    with tempfile.TemporaryDirectory() as temp:
        clone = Path(temp) / "episode"
        deliverables = FROZEN_WORKSPACE_DELIVERABLES.get(row["fixture"])
        if deliverables is not None:
            # These native scorers read their reference inputs from the same workspace as the submission.
            workspace = clone / "workspace"
            shutil.copytree(base / "workspace", workspace)
            shutil.copyfile(work / "state.db", clone / "state.db")
            for name in deliverables:
                submitted = work / "workspace" / name
                if submitted.is_file():
                    shutil.copyfile(submitted, workspace / name)
        else:
            shutil.copytree(work, clone)
        reward = worker("sync_grade", clone, base, base / "env.py", answer=answer)
    if not math.isfinite(reward) or not 0 <= reward <= 1:
        raise ValueError("TaskSync reward outside [0,1]")
    return reward
