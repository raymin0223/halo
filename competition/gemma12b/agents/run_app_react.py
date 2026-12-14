"""Run the train wiring check and one Python ReAct trajectory per reserved AppWorld dev ID."""

# ruff: noqa: T201
import argparse
import fcntl
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path
from tempfile import mkdtemp
from urllib.parse import urlparse

import requests
from app import APPWORLD, BUNDLE, OUTPUT, STORE, checksum, prepare, save, split_ids
from app_react import APPWORLD_PROMPTS, DEFAULT_APPWORLD_MODE, MAX_STEPS, REVISION, episode_prompt, run_episode
from serving import checkpoint_context

HERE = Path(__file__).resolve().parent
MAX_WORKERS = 16


def now():
    # The official AppWorld task freezes datetime.now() to its simulated calendar.
    return datetime.fromtimestamp(time.clock_gettime(time.CLOCK_REALTIME), UTC).isoformat()


def pilot_ids(rows):
    """Select four distinct scenarios by task ID alone before looking at scores."""
    ordered = sorted(rows, key=lambda row: hashlib.sha256(f"42/appworld-pilot/{row['id']}".encode()).digest())
    scenario_tasks = {}
    for row in ordered:
        scenario_tasks.setdefault(row["group"], row["id"])
    return list(scenario_tasks.values())[:4]


class RecordedSession(requests.Session):
    """Replay acknowledged model responses by exact request so recovery preserves one trajectory."""

    def __init__(self, folder):
        super().__init__()
        self.trust_env = False
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.step = 0

    def post(self, url, **kwargs):
        body = kwargs["json"]
        identity = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
        name = self.folder / f"{self.step:02d}"
        self.step += 1
        saved = name.with_suffix(".json")
        pending = name.with_suffix(".pending")
        if saved.exists():
            entry = json.loads(saved.read_bytes())
            if entry["request_sha256"] != identity:
                raise ValueError(f"Recorded model request diverged at {name}")
            reply = requests.Response()
            reply.status_code = entry["status"]
            reply._content = json.dumps(entry["response"]).encode()
            return reply
        # A stale pending marker means the model may already have sampled. Do not sample again.
        with pending.open("x") as handle:
            handle.write(identity)
        reply = super().post(url, **kwargs)
        if reply.ok or reply.status_code == 400:
            data = reply.json()
            for choice in data.get("choices", []):
                message = choice.get("message", {})
                # Only visible actions and token counts are needed to replay the trajectory.
                message.pop("reasoning", None)
                message.pop("reasoning_content", None)
            save(saved, {"request_sha256": identity, "response": data, "status": reply.status_code})
            pending.unlink()
        return reply


def evaluate_task(args, key, smoke=False):
    from appworld_world import begin  # noqa: PLC0415 - only the task worker needs the sandbox

    mode = args.appworld_mode
    out = args.output / "train-smoke" if smoke else args.output
    dest = out / "tasks" / f"{key}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        result = json.loads(dest.read_bytes())
    else:
        work = out / "worlds" / key
        work.mkdir(parents=True, exist_ok=True)
        root = Path(mkdtemp(prefix="attempt-", dir=work))
        progress = out / "progress"
        progress.mkdir(exist_ok=True)
        count = 0

        def on_step(step):
            nonlocal count
            count += 1
            save(progress / f"{key}.json", {"id": key, "steps": count, "last_update": now()})

        with (
            RecordedSession(out / "responses" / key) as session,
            begin(key, root, preload_strptime=mode == "fixed") as world,
        ):
            result = run_episode(
                world,
                args,
                session,
                key,
                max_steps=8 if smoke else MAX_STEPS,
                max_episode_output_tokens=None if smoke else getattr(args, "max_episode_output_tokens", None),
                on_step=on_step,
                stop_after_feedback=smoke,
                appworld_mode=mode,
            )
        save(dest, result)
    if (
        result["id"] != key
        or result.get("appworld_mode", "original") != mode
        or result.get("prompt_sha256", APPWORLD_PROMPTS["original"]) != APPWORLD_PROMPTS[mode]
        or result["score"] not in (0, 1)
        or result["num_tests"] < 1
        or result["score"] != int(result["passed_tests"] == result["num_tests"])
    ):
        raise ValueError(f"Incomplete official result for {key}")
    if smoke and not any(step["observation_replayed"] for step in result["trace"]):
        raise RuntimeError(f"Train smoke did not return a successful action observation to Gemma; see {dest}")
    return key, result["score"]


def evaluate_worker_task(args, key):
    try:
        return evaluate_task(args, key)
    except Exception as exc:
        # Upstream exceptions can contain dynamically defined model classes.
        # Send a serializable exception while retaining the worker traceback.
        raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc


def run(args, *, seed=42, task_ids=None, split="compare"):
    url = urlparse(args.base_url)
    if url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"} or url.path.rstrip("/") != "/v1":
        raise ValueError("Expected a local /v1 model endpoint")
    with requests.Session() as session:
        session.trust_env = False
        reply = session.get(args.base_url + "/models", timeout=15, allow_redirects=False)
        reply.raise_for_status()
        card = next(x for x in reply.json()["data"] if x["id"] == args.model)
        version = session.get(args.base_url.removesuffix("/v1") + "/version", timeout=15)
        version.raise_for_status()
    if Path(card["root"]).resolve() != args.checkpoint.resolve() or card["max_model_len"] != checkpoint_context(
        args.checkpoint
    ):
        raise ValueError("Unexpected model checkpoint or context length")
    dev, blind = prepare()
    ids = [r["id"] for r in dev]
    if split == "test" and task_ids is not None:
        ids = split_ids("test_normal") + split_ids("test_challenge")
    elif split != "compare":
        raise ValueError(f"Unsupported AppWorld panel: {split}")
    pilot = pilot_ids(dev)
    pilot_mode = task_ids is None and args.stage == "pilot"
    if task_ids is None:
        selected = pilot if pilot_mode else ids
        workers = min(args.workers, len(selected))
    else:
        if isinstance(task_ids, (str, bytes)):
            raise ValueError("Expected a sequence of AppWorld dev task IDs")
        selected = list(task_ids)
        if not selected or any(not isinstance(key, str) for key in selected) or len(set(selected)) != len(selected):
            raise ValueError("Expected nonempty, distinct AppWorld dev task IDs")
        unknown = sorted(set(selected) - set(ids))
        if unknown:
            raise ValueError(f"AppWorld task IDs outside the {split} panel: {unknown}")
        workers = min(args.workers, len(selected), MAX_WORKERS)
    train = (STORE / "data/datasets/train.txt").read_text().splitlines()[0].partition(":")[0]
    if train.partition("_")[0] in {x["group"] for x in dev + blind}:
        raise ValueError("Train smoke overlaps a reserved scenario")
    args.appworld_mode = getattr(args, "appworld_mode", DEFAULT_APPWORLD_MODE)
    prompt = episode_prompt(args.appworld_mode)
    files = [
        Path(__file__),
        HERE / "app.py",
        HERE / "app_react.py",
        HERE / "serve.sh",
        *sorted(HERE.glob("appworld_world*.py")),
    ]
    protocol = {
        "method": "python-react-50",
        "split": split,
        "ids": ids if task_ids is None else selected,
        "seed": seed,
        "attempts_per_task": 1,
        "max_turns": MAX_STEPS,
        "max_new_tokens": OUTPUT,
        "context": card["max_model_len"],
        "workers": args.workers if task_ids is None else workers,
        "model": args.model,
        "checkpoint_sha256": args.weights,
        "appworld": APPWORLD,
        "data_sha256": BUNDLE,
        "thinking": True,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "vllm": version.json()["version"],
        "upstream_revision": REVISION,
        "appworld_mode": args.appworld_mode,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "implementations": {p.name: checksum(p) for p in files},
        "train_smoke": train,
        "pilot_ids": pilot,
    }
    max_episode_output_tokens = getattr(args, "max_episode_output_tokens", None)
    if max_episode_output_tokens is not None:
        protocol["max_episode_output_tokens"] = max_episode_output_tokens
    out = args.output
    proto = out / "protocol.json"
    if proto.exists() and json.loads(proto.read_bytes()) != protocol:
        raise ValueError("Protocol changed. Choose a new run name.")
    save(proto, protocol)
    timing = out / "timing.json"
    times = (
        json.loads(timing.read_bytes()) if timing.exists() else {"run_started_at": now(), "smoke_started_at": now()}
    )
    save(timing, times)
    print(f"Train preflight {train}", flush=True)
    args.generation_seed = 42
    evaluate_task(args, train, smoke=True)
    times.setdefault("smoke_finished_at", now())
    times.setdefault("dev_started_at", now())
    save(timing, times)
    args.generation_seed = seed
    scores = {}
    errors = {}
    print(f"Verified train feedback; evaluating {len(selected)} dev episodes with {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        futures = {pool.submit(evaluate_worker_task, args, key): key for key in selected}
        for future in as_completed(futures):
            key = futures[future]
            try:
                _, scores[key] = future.result()
            except Exception as exc:
                errors[key] = f"{type(exc).__name__}: {exc}"
                save(out / "errors.json", errors)
                print(f"AppWorld infrastructure failure {key}: {errors[key]}", flush=True)
                continue
            print(f"AppWorld {len(scores)}/{len(selected)} {key} score={scores[key]}", flush=True)
    if errors or set(scores) != set(selected):
        raise RuntimeError(f"Missing AppWorld results for {sorted(set(selected) - set(scores))}")
    result = {
        "scores": scores,
        "metrics": {"tgc": sum(scores.values()) / len(selected)},
        "appworld_mode": args.appworld_mode,
        "prompt_sha256": protocol["prompt_sha256"],
    }
    if pilot_mode:
        save(out / "pilot-scores.json", result)
        times.setdefault("pilot_finished_at", now())
        save(timing, times)
        (out / "errors.json").unlink(missing_ok=True)
        return
    save(out / "scores.json", result)
    times.setdefault("dev_finished_at", now())
    times["dev_elapsed_seconds"] = (
        datetime.fromisoformat(times["dev_finished_at"]) - datetime.fromisoformat(times["dev_started_at"])
    ).total_seconds()
    save(timing, times)
    (out / "errors.json").unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--workers", type=int, choices=range(1, MAX_WORKERS + 1), default=MAX_WORKERS)
    parser.add_argument("--stage", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--appworld-mode", choices=APPWORLD_PROMPTS, default=DEFAULT_APPWORLD_MODE)
    parser.add_argument("--max-episode-output-tokens", type=int, help="Total generated tokens allowed per scored task")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
