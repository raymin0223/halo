"""Run one official AppWorld train task in its pinned runtime with RL sampling."""

# ruff: noqa: PLC0415

import hashlib
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from competition.gemma12b.agents.app import APPWORLD, STORE
from competition.gemma12b.mixed_rl.length_reward import MAX_OUTPUT_TOKENS
from competition.gemma12b.mixed_rl.pool import ROOT, digest

SOURCE = "appworld"
MODULE = "competition.gemma12b.mixed_rl.appworld_native"


@lru_cache(maxsize=1)
def train_ids():
    splits = STORE / "data/datasets"
    ids = {
        name: {line.partition(":")[0] for line in (splits / f"{name}.txt").read_text().splitlines() if line.strip()}
        for name in ("train", "dev", "test_normal", "test_challenge")
    }
    allowed = ids.pop("train")
    held = {uid.split("_")[0] for group in ids.values() for uid in group}
    if len(allowed) != 90 or any(uid.split("_")[0] in held for uid in allowed):
        raise ValueError("Unexpected AppWorld train split or held-out scenario overlap")
    return allowed


def task_spec(uid):
    if uid not in train_ids():
        raise ValueError("AppWorld RL requires an official train task")
    return (STORE / "data/tasks" / uid / "specs.json").read_bytes()


def verify_task(row):
    if row["revision"] != APPWORLD or row["private"]["task_sha256"] != digest(task_spec(row["source_id"])):
        raise ValueError("AppWorld task differs from its prepared fixture")


def grade(row, evidence):
    verify_task(row)
    record = evidence["official_app_grade"]
    if (record["task_id"], record["task_sha256"]) != (row["source_id"], row["private"]["task_sha256"]):
        raise ValueError("AppWorld grade belongs to another task")
    passed, total = record["passed_tests"], record["num_tests"]
    if type(passed) is not int or type(total) is not int or not 0 <= passed <= total or total < 1:
        raise ValueError("Invalid official AppWorld test counts")
    return int(passed == total)


def run(row, student, seed, episode_dir, *, capture=True, max_episode_output_tokens=None):
    verify_task(row)
    episode_dir = Path(episode_dir).resolve()
    episode_dir.mkdir(parents=True, exist_ok=False)
    python = ROOT / "private_record/.venv-appworld/bin/python"
    payload = {
        "row": row,
        "student": student,
        "seed": seed,
        "work": str(episode_dir),
        "capture": capture,
        "max_episode_output_tokens": max_episode_output_tokens,
    }
    with (episode_dir / "worker.log").open("w+b") as errors:
        proc = subprocess.run(
            [str(python), "-B", "-m", MODULE],
            cwd=ROOT,
            input=json.dumps(payload).encode(),
            stdout=errors,
            stderr=subprocess.STDOUT,
            timeout=7200,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
        if proc.returncode:
            errors.seek(max(0, errors.tell() - 1600))
            raise RuntimeError(f"AppWorld worker failed ({proc.returncode}): {errors.read().decode(errors='replace')}")
    evidence = json.loads((episode_dir / "result.json").read_bytes())
    (episode_dir / "result.json").unlink()
    return evidence


def worker(row, student, seed, work, capture, max_episode_output_tokens=None):
    # These dependencies belong to the AppWorld subprocess, not the controller.
    import httpx

    from competition.gemma12b.agents.app_react import run_episode
    from competition.gemma12b.agents.appworld_world import begin
    from competition.gemma12b.mixed_rl.tool_rollout import student_chat

    verify_task(row)
    uid = row["source_id"]
    turns, lengths = [], []

    def generate(client, args, messages, task_id, step, *, max_tokens=MAX_OUTPUT_TOKENS):
        turn_seed = int.from_bytes(hashlib.sha256(f"{seed}/{task_id}/{step}".encode()).digest()[:4], "big")
        result = student_chat(client, student, messages, None, turn_seed, max_tokens=max_tokens)
        if result is None:
            return None
        message, finish, tokens = result
        generated = len(tokens["token_ids"])
        lengths.append(generated)
        if capture:
            turns.append(tokens)
        return message.get("content", ""), finish, {"completion_tokens": generated}

    with httpx.Client(timeout=1800, trust_env=False) as client, begin(uid, Path(work) / "world") as world:
        result = run_episode(
            world,
            SimpleNamespace(base_url=student[1]),
            client,
            uid,
            max_episode_output_tokens=max_episode_output_tokens,
            generate_fn=generate,
        )
    evidence = {
        "appworld_mode": result["appworld_mode"],
        "prompt_sha256": result["prompt_sha256"],
        "official_app_grade": {
            "task_id": uid,
            "task_sha256": row["private"]["task_sha256"],
            "num_tests": result["num_tests"],
            "passed_tests": result["passed_tests"],
        },
        "assistant_output_tokens": lengths,
        "student_turns": turns,
        "stop_reason": result["stop_reason"],
    }
    if max_episode_output_tokens is not None:
        evidence["max_episode_output_tokens"] = max_episode_output_tokens
    return evidence


if __name__ == "__main__":
    request = json.load(sys.stdin)
    result = worker(**request)
    (Path(request["work"]) / "result.json").write_text(json.dumps(result))
