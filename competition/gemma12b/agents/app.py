"""Prepare the AppWorld panel and score a local model with the official task tests."""

# ruff: noqa: PLC0415, T201
import argparse
import fcntl
import hashlib
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[3]
STORE = ROOT / "private_record" / "sources" / "appworld"
APPWORLD = "0.1.3.post1"
BUNDLE = "fd9f9608c2ec71ed0ac25c3633a738b9129a318a129e31230425b9188e508250"
AWM_REVISION = "dde80a0283fe781bdc51656bce57063dc5650213"
AWM_TASKS = "0537871c8824cd56d23cc51118294ae3c3070d990cb9a3f766f9dc690f91bf45"
SPLIT_HASHES = {
    "dev": "9fa976589300ea8905708257144d801d1604b06d85fb0181e381df8a3ba85001",
    "test_normal": "c3af41497b6f2f0860a2ff8c09b335dca527e2cf48e59b4aabdb301b6b68db8f",
    "test_challenge": "3c32b481042ac97f7d3477d53f5d196245c885c438d652944edc8a9a28e0f028",
}
OUTPUT = 32_768
MAX_STEPS = 100
SYSTEM = (
    "You are the user's assistant in the AppWorld simulation. Complete the task with the documented app APIs. "
    'On each turn, send one JSON object with "app", "api", and "arguments" (an object of named parameters). '
    'For example, {"app":"api_docs","api":"show_api_descriptions","arguments":{"app_name":"spotify"}}. '
    "Use api_docs.show_app_descriptions, show_api_descriptions and show_api_doc to discover APIs and parameters. "
    "The supervisor app provides the user's simulation profile and account information. Call "
    "supervisor.complete_task with the requested answer when the task is finished."
)


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def split_ids(split):
    path = STORE / "data/datasets" / f"{split}.txt"
    if checksum(path) != SPLIT_HASHES[split]:
        raise ValueError(f"Unexpected AppWorld {split} dataset revision.")
    return [line.partition(":")[0] for line in path.read_text().splitlines() if line.strip()]


def prepare():
    """Reserve whole scenario triplets using only the two upstream lists of identifiers."""
    panels = []
    for split, expected_groups in (("dev", 19), ("test_normal", 56)):
        ids = split_ids(split)
        groups = Counter(task.split("_")[0] for task in ids)
        if len(groups) != expected_groups or set(groups.values()) != {3} or len(ids) != len(set(ids)):
            raise ValueError(f"Invalid scenario triplets in {split}.")
        chosen = sorted(groups, key=lambda g: hashlib.sha256(f"42/{g}".encode()).digest())
        if split == "dev":
            chosen = chosen[:16]
        panels.append(
            [
                {"id": task, "group": task.split("_")[0], "benchmark": "appworld", "upstream_split": split}
                for task in ids
                if task.split("_")[0] in chosen
            ]
        )
    if {r["group"] for r in panels[0]} & {r["group"] for r in panels[1]}:
        raise ValueError("AppWorld dev and blind tasks share scenarios.")
    return tuple(panels)


def words(instruction):
    return tuple(re.findall(r"\w+", instruction.casefold()))


def audit(panels):
    path = STORE / "gen_tasks.jsonl"
    if checksum(path) != AWM_TASKS:
        raise ValueError("AgentWorldModel candidate pool checksum differs.")
    source = [json.loads(line) for line in path.read_text().splitlines()]
    original = [words(t) for scenario in source for t in scenario["tasks"]]
    candidates = set(original)
    grams = [set(zip(t, t[1:], t[2:], strict=False)) for t in candidates]
    exact = near = 0
    for row in [*panels[0], *panels[1]]:
        spec = STORE / "data" / "tasks" / row["id"] / "specs.json"
        t = words(json.loads(spec.read_text())["instruction"])
        exact += t in candidates
        q = set(zip(t, t[1:], t[2:], strict=False))
        near += any(min(len(q), len(c)) >= 0.8 * max(len(q), len(c)) and len(q & c) >= 0.8 * len(q | c) for c in grams)
    return {
        "awm_revision": AWM_REVISION,
        "awm_file_sha256": AWM_TASKS,
        "appworld_data_sha256": BUNDLE,
        "awm_scenarios": len(source),
        "awm_tasks": len(original),
        "reserved_eval_tasks": sum(map(len, panels)),
        "tasks_with_exact_normalized_matches": exact,
        "tasks_with_word_trigram_jaccard_at_least_0_8": near,
    }


def save(path, data):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")
        temp = Path(file.name)
    temp.replace(path)


def world_runtime(path):
    os.environ["APPWORLD_ROOT"] = str(path)
    os.environ["APPWORLD_CACHE"] = str(ROOT / "private_record/cache/appworld")
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    data = path / "data"
    if not data.exists():
        data.symlink_to(STORE / "data", target_is_directory=True)
    if data.resolve() != (STORE / "data").resolve():
        raise ValueError(f"AppWorld data directory mismatch at {data}.")
    from appworld import AppWorld, update_root

    if version("appworld") != APPWORLD:
        raise RuntimeError(f"Install AppWorld {APPWORLD} using setup_appworld.sh.")
    update_root(str(path))
    return AppWorld


def action_code(content, api_docs):
    """Translate a documented simulated API action into an AppWorld interaction."""
    text = content.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    action = json.loads(fence.group(1) if fence else text)
    if not isinstance(action, dict):
        raise ValueError("Return one JSON action object.")
    app, api, args = action.get("app"), action.get("api"), action.get("arguments", {})
    if not isinstance(app, str) or not isinstance(api, str) or not isinstance(args, dict):
        raise ValueError("Use string app and api names and an arguments object.")
    if app not in api_docs or api not in api_docs[app]:
        raise ValueError("Unknown public app API. Consult api_docs.")
    return f"print(apis.{app}.{api}(**{args!r}))"


def generate(session, args, messages, task_id, step, *, max_tokens=OUTPUT):
    trial_seed = getattr(args, "generation_seed", 42)
    seed = int.from_bytes(hashlib.sha256(f"{trial_seed}/{task_id}/{step}".encode()).digest()[:4], "big")
    response = session.post(
        args.base_url.rstrip("/") + "/chat/completions",
        json={
            "model": args.model,
            "messages": messages,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "seed": seed,
            "max_tokens": max_tokens,
            "n": 1,
            "chat_template_kwargs": {"enable_thinking": True},
        },
        timeout=(10, 3600),
        allow_redirects=False,
    )
    if response.status_code == 400:
        error = response.json().get("error", {})
        message = str(error.get("message", "")).lower()
        if error.get("code") == "context_length_exceeded" or any(
            s in message for s in ("maximum context length", "exceeds the model's context", "context_length_exceeded")
        ):
            return None
    response.raise_for_status()
    data = response.json()
    choice = data["choices"][0]
    if choice["finish_reason"] not in ("stop", "length"):
        raise RuntimeError(f"Unexpected completion state: {choice['finish_reason']}")
    return choice["message"].get("content") or "", choice["finish_reason"], data.get("usage")


def episode(world, args, session, row):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": world.task.instruction}]
    trace = []
    reason = "turn_limit"
    for step in range(MAX_STEPS):
        completion = generate(session, args, messages, row["id"], step)
        if completion is None:
            reason = "context_limit"
            break
        answer, finish, usage = completion
        try:
            code = action_code(answer, world.task.api_docs)
        except ValueError as e:
            observation = f"Action format error: {e}"
        else:
            observation = world.execute(code)
        trace.append({"answer": answer, "finish_reason": finish, "usage": usage, "observation": observation})
        if world.task_completed():
            reason = "task_completed"
            break
        messages.extend([{"role": "assistant", "content": answer}, {"role": "user", "content": observation}])
    tracker = world.evaluate()
    if not tracker.num_tests or tracker.total_count != tracker.num_tests:
        raise RuntimeError(f"Incomplete AppWorld evaluator result for {row['id']}")
    return {
        "id": row["id"],
        "stop_reason": reason,
        "score": int(tracker.success),
        "num_tests": tracker.num_tests,
        "passed_tests": tracker.pass_count,
        "trace": trace,
    }


def run_one(args, row):
    import requests

    output = args.output.resolve()
    key = row["id"]
    dest = output / "tasks" / f"{key}.json"
    if not dest.exists():
        root = output / "worlds" / key
        root.mkdir(parents=True, exist_ok=True)
        factory = world_runtime(root)
        with requests.Session() as session, factory(key, experiment_name="halo") as world:
            session.trust_env = False
            result = episode(world, args, session, row)
        save(dest, result)
    result = json.loads(dest.read_text())
    if result["id"] != key or result["score"] not in (0, 1):
        raise ValueError(f"Invalid saved AppWorld result: {dest}")
    return key, result["score"]


def run(args):
    import requests

    url = urlparse(args.base_url)
    if url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Use the local model server's loopback /v1 endpoint.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = prepare()[0 if args.split == "compare" else 1]
    with requests.Session() as session:
        session.trust_env = False
        response = session.get(args.base_url.rstrip("/") + "/models", timeout=(10, 30), allow_redirects=False)
        response.raise_for_status()
        info = next((entry for entry in response.json()["data"] if entry["id"] == args.model), None)
        if info is None:
            raise ValueError(f"Endpoint does not serve {args.model}")
    config = {
        "protocol_sha256": checksum(Path(__file__)),
        "checkpoint_sha256": os.environ.get("HALO_EVAL_CHECKPOINT_SHA256"),
        "model": args.model,
        "appworld": APPWORLD,
        "data_sha256": BUNDLE,
        "context": info.get("max_model_len"),
        "workers": args.workers,
        "max_new_tokens": OUTPUT,
        "max_turns": MAX_STEPS,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "seed": 42,
        "thinking": True,
        "split": args.split,
        "ids": [r["id"] for r in rows],
    }
    evidence = output / "tasks"
    evidence.mkdir(exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = output / "protocol.json"
        if protocol.exists() and json.loads(protocol.read_text()) != config:
            raise ValueError("AppWorld protocol or checkpoint changed. Select a new output directory.")
        save(protocol, config)
        scores = {}
        # AppWorld keeps process-global app/database state. Each worker owns one world at a time.
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
            jobs = [pool.submit(run_one, args, row) for row in rows]
            for job in as_completed(jobs):
                key, score = job.result()
                scores[key] = score
                print(f"AppWorld {len(scores)}/{len(rows)} {key} score={score}", flush=True)
        accuracy = sum(scores.values()) / len(scores)
        save(output / "scores.json", {"scores": scores, "metrics": {"tgc": accuracy}})


def verify():
    panels = prepare()
    overlap = audit(panels)
    report_dir = ROOT / "private_record/phase1"
    report_dir.mkdir(parents=True, exist_ok=True)
    save(report_dir / "appworld-overlap.json", overlap)
    print(json.dumps(overlap, indent=2))
    with TemporaryDirectory(dir=STORE) as temp:
        factory = world_runtime(Path(temp))
        from appworld import load_task_ids

        for split, rows in zip(("dev", "test_normal"), panels, strict=True):
            if not {r["id"] for r in rows}.issubset(load_task_ids(split)):
                raise ValueError(f"Official loader disagrees with manifest: {split}")
        with factory(panels[0][0]["id"]) as world:
            call = '{"app":"api_docs","api":"show_app_descriptions","arguments":{}}'
            observation = world.execute(action_code(call, world.task.api_docs))
            assert "spotify" in observation
            tracker = world.evaluate()
            assert tracker.num_tests > 0 and tracker.total_count == tracker.num_tests
            print("AppWorld official dev environment, API execution, and task grading verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify")
    gen = sub.add_parser("run")
    gen.add_argument("--model", required=True)
    gen.add_argument("--workers", type=int, choices=range(1, 49), default=16, metavar="1..48")
    gen.add_argument("--base-url", required=True)
    gen.add_argument("--output", type=Path, required=True)
    gen.add_argument("--split", choices=("compare", "blind_final"), default="compare")
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        verify()
