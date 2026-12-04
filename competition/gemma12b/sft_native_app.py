"""Select CLEAR's train-only AppWorld actions and replay them with the evaluation ReAct adapter."""

# ruff: noqa: T201
import argparse
import fcntl
import hashlib
import json
import multiprocessing
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent / "agents"))
import app  # noqa: E402
import app_react  # noqa: E402
from appworld_world import begin  # noqa: E402

REVISION = "27babb5d1de72c8a679f5d9bb938b16fa4665e17"
REPLAY_TREE = "ef35ba4280a92dbf4372b1a8413f609ac2627dd2"
SOURCE = ROOT / "private_record/sources/native-app/clear"
PARTS = ROOT / "private_record/phase1/sft-native-parts"
SPLITS = {
    **app.SPLIT_HASHES,
    "train": "93d9fe71e7a2e3b7529803d4a20b604f4ebf5ae806f321081140238068189d37",
    "test_challenge": "3c32b481042ac97f7d3477d53f5d196245c885c438d652944edc8a9a28e0f028",
}
PRIVILEGED = re.compile(
    r"\b(?:ground[_ ]truth|stop_at_exception|privileged|grader|rubric|evaluation_result|"
    r"task_completed\s*\(|apis\.admin|world\.task|appworld\.task|from\s+appworld|"
    r"import\s+appworld|reference solution|gold answer|unit tests?)\b",
    re.I,
)


def file_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def git_blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def reserve():
    splits = {}
    for name, checksum in SPLITS.items():
        path = app.STORE / "data/datasets" / f"{name}.txt"
        if app.checksum(path) != checksum:
            raise ValueError(f"AppWorld split has changed: {name}")
        splits[name] = {s.partition(":")[0] for s in path.read_text().splitlines()}
    train = splits.pop("train")
    reserved = set.union(*splits.values())
    if {s.partition("_")[0] for s in train} & {s.partition("_")[0] for s in reserved}:
        raise ValueError("Official train and held-out scenarios overlap.")
    rl = app.STORE / "gen_tasks.jsonl"
    if app.checksum(rl) != app.AWM_TASKS:
        raise ValueError("Reserved AgentWorldModel instructions changed.")
    instructions = [q for line in rl.read_text().splitlines() for q in json.loads(line)["tasks"]]

    def instruction(task_id):
        return json.loads((app.STORE / "data/tasks" / task_id / "specs.json").read_bytes())["instruction"]

    prompts = [instruction(i) for i in sorted(reserved)] + instructions
    exact = {app.words(q) for q in prompts}
    postings = defaultdict(list)
    sizes = []
    for i, q in enumerate(prompts):
        tokens = app.words(q)
        grams = set(zip(tokens, tokens[1:], tokens[2:], strict=False))
        sizes.append(len(grams))
        for gram in grams:
            postings[gram].append(i)
    eligible = {}
    for task_id in sorted(train):
        q = instruction(task_id)
        tokens = app.words(q)
        grams = set(zip(tokens, tokens[1:], tokens[2:], strict=False))
        hits = Counter(i for g in grams for i in postings[g])
        if tokens not in exact and not any(5 * v >= 4 * (len(grams) + sizes[i] - v) for i, v in hits.items()):
            eligible[task_id] = q
    return eligible, {
        "official_splits_sha256": SPLITS,
        "train": len(train),
        "held_out": {k: len(v) for k, v in splits.items()},
        "rl_reservation_sha256": app.AWM_TASKS,
        "rl_instructions": len(instructions),
        "train_screened_out": sorted(train - set(eligible)),
        "rule": "No shared held-out scenario; no normalized exact or >=0.8 word-trigram Jaccard match to held-out/RL instructions.",
    }


def replay_files(eligible):
    path = SOURCE / "tree.json"
    if not path.exists():
        SOURCE.mkdir(parents=True, exist_ok=True)
        with urlopen(f"https://api.github.com/repos/awslabs/CLEAR/git/trees/{REVISION}?recursive=1", timeout=90) as r:
            path.write_bytes(r.read())
    tree = json.loads(path.read_bytes())
    entries = {v["path"]: v for v in tree["tree"]}
    top = "training_data/appworld/replay"
    if tree["sha"] != REVISION or tree["truncated"] or entries[top]["sha"] != REPLAY_TREE:
        raise ValueError("CLEAR replay source tree changed.")
    # Bind each repository path to the pinned replay tree, including offline cached tree metadata.
    for directory in [x for x in entries if x.startswith(top + "/") and entries[x]["type"] == "tree"] + [top]:
        children = sorted((n.rpartition("/")[2], v) for n, v in entries.items() if n.rpartition("/")[0] == directory)
        buf = b"".join(
            v["mode"].lstrip("0").encode() + b" " + n.encode() + b"\0" + bytes.fromhex(v["sha"]) for n, v in children
        )
        if hashlib.sha1(b"tree " + str(len(buf)).encode() + b"\0" + buf).hexdigest() != entries[directory]["sha"]:
            raise ValueError("Unverified CLEAR replay path in cached tree.")
    files = [
        v for n, v in entries.items() if n.startswith(top + "/") and n.endswith(".json") and Path(n).stem in eligible
    ]

    def fetch(entry):
        file = SOURCE / entry["path"]
        if not file.exists():
            with urlopen(
                f"https://raw.githubusercontent.com/awslabs/CLEAR/{REVISION}/{entry['path']}", timeout=90
            ) as r:
                data = r.read()
            if git_blob(data) != entry["sha"]:
                raise ValueError("CLEAR download SHA mismatch.")
            file.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=file.parent) as temp:
                staging = Path(temp) / "source"
                staging.write_bytes(data)
                staging.replace(file)
        raw = file.read_bytes()
        if git_blob(raw) != entry["sha"] or len(raw) != entry["size"]:
            raise ValueError(f"CLEAR source corruption: {file.name}")
        return file

    with ThreadPoolExecutor(8) as workers:
        return list(workers.map(fetch, files))


def actions(path, task_id, instruction):
    source = json.loads(path.read_bytes())
    d = source["data"]
    if source["rollout_id"] != task_id or source["error"] or d["reward"] != 1:
        return []
    metrics = d["metrics"]
    if not metrics["num_tests"] or len(metrics["passes"]) != metrics["num_tests"]:
        return []
    history = d["messages"]
    first_user = history[0]
    if first_user["role"] != "user" or len(first_user["content"]) != 1:
        raise ValueError("CLEAR supplied unexpected initial context.")
    public = re.fullmatch(r"\s*Task: (.*?)\nSupervisor: (.*?)\nApps: (.*?)\s*", first_user["content"][0]["text"], re.S)
    specs = json.loads((app.STORE / "data/tasks" / task_id / "specs.json").read_bytes())
    if (
        not public
        or public[1] != instruction
        or json.loads(public[2]) != specs["supervisor"]
        or not isinstance(json.loads(public[3]), dict)
    ):
        raise ValueError("CLEAR trace initial context differs from the train task's public metadata.")
    selected = []
    for i, m in enumerate(history[1:], start=1):
        if m["role"] != "assistant":
            continue
        parts = m["content"]
        calls = [part["toolUse"] for part in parts if "toolUse" in part]
        if not calls:
            if i != len(history) - 1:
                return []
            break
        if len(calls) != 1 or calls[0]["name"] != "execute" or set(calls[0]["input"]) != {"code"}:
            return []
        following = history[i + 1] if i + 1 < len(history) else {}
        if following.get("role") != "user" or len(following["content"]) != 1:
            return []
        result = following["content"][0].get("toolResult", {})
        if result.get("toolUseId") != calls[0]["toolUseId"]:
            return []
        text = "\n".join(part["text"] for part in parts if "text" in part).strip()
        thoughts = [
            part["reasoningContent"]["reasoningText"]["text"].strip() for part in parts if "reasoningContent" in part
        ]
        code = calls[0]["input"]["code"].strip()
        if not selected and (len(thoughts) != 1 or not thoughts[0]):
            return []
        if len(thoughts) > 1 or not code or PRIVILEGED.search("\n".join([text, code, *thoughts])):
            return []
        answer = (text + "\n\n" if text else "") + "```python\n" + code + "\n```"
        parsed, archived = app_react.extract_action(answer)
        if parsed != code or archived != answer:
            return []
        selected.append((thoughts[0] if thoughts else "", answer, code))
    return selected if 1 <= len(selected) <= app_react.MAX_STEPS else []


def replay_group(work):
    task_id, instruction, files, replay_root = work
    viable = []
    for path in files:
        source = actions(path, task_id, instruction)
        if source:
            viable.append((len(source), sum(len(a) + len(r) for r, a, c in source), path, source))
    failures = Counter()
    for _, _, path, source in sorted(viable):
        with begin(task_id, Path(mkdtemp(dir=replay_root))) as world:
            if world.prompt_data["instruction"] != instruction:
                raise ValueError("The evaluation adapter opened a different task.")
            prefix = app_react.initial_messages(app_react.prepare_prompt().read_text(), world.prompt_data)
            first = sum(m["role"] == "assistant" for m in prefix)
            messages = list(prefix)
            completed = False
            for reasoning, answer, code in source:
                observed = world.execute(code)
                m = {"role": "assistant", "content": answer + "\n\n"}
                if reasoning:
                    m["reasoning"] = reasoning
                messages.append(m)
                if world.task_completed():
                    completed = True
                    break
                messages.append({"role": "user", "content": app_react.feedback(observed)})
            if not completed:
                failures["not_completed_in_local_replay"] += 1
                continue
            tracker = world.evaluate()
            if not tracker.num_tests or tracker.total_count != tracker.num_tests or not tracker.success:
                failures["official_tgc_zero"] += 1
                continue
            data = path.read_bytes()
            return {
                "domain": "app",
                "source": "clear_appworld",
                "id": task_id,
                "group": "appworld/" + task_id.partition("_")[0],
                "revision": REVISION,
                "messages": messages,
                "supervised_assistant_turns": [first],
                "provenance": {
                    "upstream_path": str(path.relative_to(SOURCE)),
                    "source_sha256": hashlib.sha256(data).hexdigest(),
                    "source_git_blob": git_blob(data),
                    "official_split": "train",
                    "source_reward": 1,
                    "local_official_tgc": 1,
                    "local_official_tests": tracker.num_tests,
                    "executed_actions": sum(m["role"] == "assistant" for m in messages) - first,
                    "first_demonstration_excluded": True,
                    "prompt_sha256": app_react.PROMPT_SHA256,
                    "appworld": app.APPWORLD,
                    "bundle_sha256": app.BUNDLE,
                },
            }, dict(failures)
    return None, dict(failures)


def training_view(row):
    """Preserve the causal training sequence and verify order-insensitive post-target observation content."""
    [target] = row["supervised_assistant_turns"]
    assistants = [i for i, msg in enumerate(row["messages"]) if msg["role"] == "assistant"]
    last_target = assistants[target]
    history = [
        {**msg, "content": sorted(Counter(msg["content"]).items())}
        if i > last_target and msg["role"] == "user"
        else msg
        for i, msg in enumerate(row["messages"])
    ]
    return {**row, "messages": history}


def publish(out, rows, audit):
    ordered = sorted(rows, key=lambda r: r["id"])
    records = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered)
    dest = out / "app.jsonl"
    manifest = out / "app-audit.json"
    with (out / ".app-publish.lock").open("a") as lock, TemporaryDirectory(dir=out) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists():
            original = dest.read_text()
            if manifest.exists() and json.loads(manifest.read_bytes())["artifact_sha256"] != file_hash(original):
                raise ValueError("The frozen AppWorld shard no longer matches its manifest.")
            frozen = [json.loads(line) for line in original.splitlines()]
            if len(frozen) != len(ordered) or any(
                training_view(a) != training_view(b) for a, b in zip(frozen, ordered, strict=True)
            ):
                raise ValueError("Fresh AppWorld replay changed the frozen trajectory; use a new output directory.")
            records = original
        else:
            staging = Path(tmp) / dest.name
            staging.write_text(records)
            staging.replace(dest)
        audit["artifact_sha256"] = file_hash(records)
        staging = Path(tmp) / manifest.name
        staging.write_text(json.dumps(audit, indent=2) + "\n")
        staging.replace(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output-dir", type=Path, default=PARTS)
    args = parser.parse_args()
    eligible, audit = reserve()
    app_react.prepare_prompt()
    if app.checksum(app.STORE / "data-0.1.0.bundle") != app.BUNDLE:
        raise ValueError("Incorrect AppWorld data bundle.")
    groups = defaultdict(list)
    for path in replay_files(eligible):
        groups[path.stem].append(path)
    if any(len(paths) != 6 for paths in groups.values()) or set(groups) != set(eligible):
        raise ValueError("The six CLEAR replays per eligible train task are incomplete.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    failures = Counter()
    with (
        TemporaryDirectory(prefix="halo-native-app-") as replay_root,
        ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as workers,
    ):
        jobs = {
            workers.submit(replay_group, (k, eligible[k], paths, replay_root)): k
            for k, paths in sorted(groups.items())
        }
        for job in as_completed(jobs):
            row, rejected = job.result()
            failures.update(rejected)
            if row is not None:
                rows.append(row)
            print(f"{jobs[job]}: {'verified' if row else 'no admitted trajectory'}", flush=True)
    if not rows or len(rows) != len({r["id"] for r in rows}):
        raise ValueError("No verified unique AppWorld training examples.")
    audit.update(
        {
            "rows": len(rows),
            "scenarios": len({r["group"] for r in rows}),
            "failed_replay_candidates": dict(failures),
            "selected_tasks": sorted(r["id"] for r in rows),
            "clear_revision": REVISION,
            "prompt_sha256": app_react.PROMPT_SHA256,
        }
    )
    publish(args.output_dir, rows, audit)
    print(json.dumps({k: audit[k] for k in ("rows", "scenarios", "artifact_sha256")}), flush=True)


if __name__ == "__main__":
    main()
