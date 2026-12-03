"""Select the four application SFT sources from pinned training releases. Run with private_record/.venv."""

# ruff: noqa: T201
import ast
import csv
import gzip
import hashlib
import io
import json
import re
import struct
from collections import Counter, defaultdict, deque
from itertools import chain
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq
from fetch import SOURCES, directory
from panel import OUT, normalized, rank, read_lines
from PIL import Image
from tfrecord import example_pb2

CACHE = directory("app_sft")
DEST = OUT / "sft-main-parts"
CODEACT = "afba34367a8609a1d0044eded531548ab71a58cf"
ENV = "0279d9ac792a12bfd28f8659de07948b4698df63"
SCENARIO = "bf3bf8656541dfc82eae8672b9fcf76f32d4ab05"
WIKI = "7d455a5a707b96341ef72aff9428749d443d8aa9"
DATA = {
    "codeact.parquet": (
        f"https://huggingface.co/datasets/xingyaoww/code-act/resolve/{CODEACT}/data/codeact-00000-of-00001-41e65239aebc832c.parquet",
        "52ed32e5c7f02102873e8a93b8faddcb08bee7e71222a2994921fedd5fe02181",
    ),
    "env-trajectories.json": (
        f"https://huggingface.co/datasets/XXHStudyHard/EnvScaler-SFT-Traj-9K/resolve/{ENV}/envscaler_sft_traj_9k_metadata.json",
        "e920e8ecd43e50abe4308e37fcea8f18b6c338e9526778da92d7349cf2414198",
    ),
    "env-scenarios.json": (
        f"https://huggingface.co/datasets/XXHStudyHard/EnvScaler-SFT-Scenario/resolve/{SCENARIO}/envscaler_sft_scenario_metadata.json",
        "5295a5c0e79c4c412f022952f6aace2f6e33f0a6d89fe453dfc5f58aa903e13f",
    ),
    "wikitq-training.tsv": (
        f"https://raw.githubusercontent.com/ppasupat/WikiTableQuestions/{WIKI}/data/training.tsv",
        "38ed908ab897d1df37852d2c96a2c6c9e0a0c4fa9306cbef912965ef7670b9d0",
    ),
}

READ = re.compile(r"^(get|list|find|view|retrieve|search|check|fetch|show|query|lookup|read|describe)_")
WRITE = re.compile(
    r"^(create|update|set|add|assign|schedule|post|send|book|reserve|publish|register|"
    r"reschedule|rename|move|change|edit|complete|submit|approve|confirm|mark|record|save|place)_"
)
# Select everyday application workflows from the synthetic environment classes.
APPS = re.compile(
    r"Task|Schedul|Note|Document|Ecommerce|Email|Messaging|Collaboration|Calendar|Event|Catalog|"
    r"Inventory|Promotion|Product|Reservation|Workflow|CRM|Fitness|Library|Reimbursement|"
    r"Course|Restaurant|Book|Music|Movie|SocialMedia|InformationSystem|WebContent|Mentorship|Advertising"
)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_sources():
    CACHE.mkdir(parents=True, exist_ok=True)
    for filename, (url, checksum) in DATA.items():
        path = CACHE / filename
        if not path.exists():
            tmp = path.with_suffix(".partial")
            with urlopen(url, timeout=120) as src, tmp.open("wb") as dst:
                while chunk := src.read(4 << 20):
                    dst.write(chunk)
            if sha(tmp) != checksum:
                raise ValueError(f"Download digest mismatch for {filename}")
            tmp.replace(path)
        elif sha(path) != checksum:
            raise ValueError(f"Source digest mismatch for {filename}")


def hash_text(value):
    return hashlib.sha256(value.encode()).hexdigest()


def grams(text):
    words = re.findall(r"\w+", text.casefold())
    return set(zip(words, words[1:], words[2:], strict=False))


class Reservations:
    """Compare task text to AppWorld/AWM and the frozen evaluation panel without copying reference text."""

    def __init__(self):
        root = directory("appworld")
        rl = root / "gen_tasks.jsonl"
        audit = json.loads((OUT / "app-sft-source-overlap.json").read_bytes())
        if sha(rl) != audit["sha256"]["AgentWorldModel candidate tasks"]:
            raise ValueError("The reserved AgentWorldModel snapshot changed.")
        app = []
        for split in ("compare", "blind_final"):
            panel = json.loads((OUT / "agent-panels" / f"{split}.json").read_bytes())
            for row in panel["app"]:
                app.append(
                    json.loads((root / "data" / "tasks" / row["id"] / "specs.json").read_bytes())["instruction"]
                )
        self.screens = [r for r in read_lines(OUT / "panel.jsonl") if r["source"] == "screenspot"]
        refs = app + [value for task in read_lines(rl) for value in task["tasks"]]
        refs.extend(r["prompt"] for r in read_lines(OUT / "panel.jsonl"))
        refs.extend(
            r["instruction"] for r in json.loads((directory("screenspot") / "screenspot_mobile_v2.json").read_bytes())
        )
        self.exact = {normalized(s) for s in refs}
        self.sizes = []
        self.index = defaultdict(list)
        for i, s in enumerate(refs):
            g = grams(s)
            self.sizes.append(len(g))
            for key in g:
                self.index[key].append(i)
        self.seen = set()
        self.cache = {}
        self.pilot_dev = {
            r["group"]
            for r in read_lines(OUT / "sft-provenance.jsonl")
            if r["split"] == "test" and r["source"] == "android"
        }

    def blocked(self, text):
        key = normalized(text)
        if not key or key in self.exact or key in self.seen:
            return True
        if key not in self.cache:
            g = grams(text)
            counts = Counter(i for k in g for i in self.index.get(k, ()))
            self.cache[key] = any(5 * n >= 4 * (len(g) + self.sizes[i] - n) for i, n in counts.items())
        return self.cache[key]


def choose(groups, quota, reservations):
    """Round-robin across domains/operation types after stable length-aware ranking within each stratum."""
    buckets = {}
    for tag, options in groups.items():
        buckets[tag] = deque(sorted(options, key=lambda x: x[0]))
    tags = sorted(buckets, key=rank)
    selected = []
    parents = set()
    while tags and len(selected) < quota:
        remaining = []
        for tag in tags:
            queue = buckets[tag]
            while queue:
                _, question, item = queue.popleft()
                if item["group"] in parents or reservations.blocked(question):
                    continue
                selected.append(item)
                parents.add(item["group"])
                reservations.seen.add(normalized(question))
                break
            if queue:
                remaining.append(tag)
            if len(selected) == quota:
                break
        tags = remaining
    if len(selected) != quota:
        raise ValueError(f"Only {len(selected)} eligible parent tasks for a {quota}-row quota.")
    return selected


def codeact(reservations):
    with (CACHE / "wikitq-training.tsv").open() as f:
        answers = {r["id"]: r for r in csv.DictReader(f, delimiter="\t")}
    groups = {"codeact_alfworld": defaultdict(list), "codeact_wikitq": defaultdict(list)}
    for row in pq.read_table(CACHE / "codeact.parquet").to_pylist():
        parts = row["id"].split("/")
        history = row["conversations"]
        if parts[2] not in {"alfworld", "wiki_table_questions"} or history[-1]["role"] != "assistant":
            continue
        codes = [i for i, m in enumerate(history) if m["role"] == "assistant" and "<execute>" in m["content"]]
        feedback = sum(i + 1 < len(history) and history[i + 1]["content"].startswith("Observation:") for i in codes)
        if feedback == 0:
            continue
        evidence = {"upstream": "CodeActInstruct successful MINT training trajectory", "code_feedback_pairs": feedback}
        if parts[2] == "alfworld":
            source = "codeact_alfworld"
            prompt = re.search(r"Your task is to:\s*(.+)$", history[1]["content"], re.I | re.S)
            if not prompt or len(codes) < 2 or "<execute>" not in history[-1]["content"]:
                continue
            question = prompt[1].strip()
            parent = "/".join(parts[2:5])
            tag = parts[3].split("-")[0]
        else:
            source = "codeact_wikitq"
            parent = parts[3]
            ref = answers.get(parent)
            solution = re.findall(r"<solution>(.*?)</solution>", history[-1]["content"], re.S | re.I)
            if not ref or len(solution) != 1 or normalized(solution[0]) != normalized(ref["targetValue"]):
                continue
            question = ref["utterance"]
            # Table previews/SQL/Pandas context are retained in the original prompt.
            if normalized(question).rstrip() not in normalized(history[1]["content"]):
                continue
            tag = "sqlite" if "SQLite3" in history[1]["content"] else "pandas"
            evidence["original_training_answer_match"] = WIKI
        length = sum(len(m["content"]) for m in history)
        errors = sum(
            "Your answer is wrong" in m["content"] or "Traceback (" in m["content"]
            for m in history
            if m["role"] == "user"
        )
        priority = (errors, length // 4000, rank(row["id"]))
        item = {
            "source": source,
            "id": row["id"],
            "group": source + "/" + parent,
            "messages": history,
            "revision": CODEACT,
            "instruction_sha256": hash_text(normalized(question)),
            "evidence": evidence,
        }
        groups[source][tag].append((priority, question, item))
    return [item for group in groups.values() for item in choose(group, 200, reservations)]


def response_dict(text):
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        try:
            value = ast.literal_eval(text)
        except (ValueError, TypeError, SyntaxError, RecursionError):
            return None
    return value if isinstance(value, dict) else None


def env_candidate(row, scenario, index):
    if row["traj_type"] != "non_conversation" or not APPS.search(scenario["env_class_name"]):
        return None
    messages = json.loads(row["messages"])
    if [m["content"] for m in messages[-2:]] != ["Task Completed", "Task finished"]:
        return None
    messages.pop()  # Simulator termination acknowledgement follows the final assistant target.
    tools = json.loads(row["tools"])
    names = {t["function"]["name"] for t in tools}
    writes, reads = [], []
    steps = []
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        if "reasoning_content" in msg:
            msg["reasoning"] = msg.pop("reasoning_content")
        calls = msg.get("tool_calls")
        if not calls:
            continue
        if len(calls) != 1 or msg.get("content") or i + 1 >= len(messages) or messages[i + 1]["role"] != "tool":
            return None
        call = calls[0]["function"]
        name = call["name"]
        args = json.loads(call["arguments"])
        if name not in names or not isinstance(args, dict):
            return None
        obs = messages[i + 1]
        result = response_dict(obs["content"])
        if not result or result.get("success") is not True or result.get("error"):
            return None
        msg["content"] = ""
        call["arguments"] = args
        call_id = f"call_{len(steps)}"
        calls[0].update(type="function", id=call_id)
        obs.update(name=name, tool_call_id=call_id)
        if WRITE.match(name):
            writes.append((i, name, args))
        if READ.match(name):
            reads.append((i, name, args, result.get("data")))
        steps.append(name)
    if len(steps) < 2 or not writes:
        return None
    # Favor a later, successful read returning a value explicitly passed to the earlier mutation.
    # Casefolded text equality is insufficient: require a named scalar field and an entity identifier.
    readback = None
    for wi, wn, wa in writes:
        ids = {str(v) for k, v in wa.items() if k == "id" or k.endswith("_id")}
        fields = {
            k: v
            for k, v in wa.items()
            if k != "id" and not k.endswith("_id") and isinstance(v, (int, float, str, bool))
        }
        for ri, rn, _, data in reads:
            if ri <= wi:
                continue
            objects = data if isinstance(data, list) else [data]
            for obj in objects:
                if not isinstance(obj, dict) or not ids.intersection(
                    str(v) for k, v in obj.items() if k == "id" or k.endswith("_id")
                ):
                    continue
                matches = sorted(k for k, v in fields.items() if obj.get(k) == v)
                if matches:
                    readback = {"mutation": wn, "read": rn, "matching_fields": matches}
                    break
            if readback:
                break
        if readback:
            break
    question = row["task_info"]["task"]
    uid = row["task_info"]["task_id"]
    item = {
        "source": "envscaler",
        "id": f"{uid}/{row['traj_type']}/{index}",
        "group": "envscaler/" + uid,
        "revision": ENV,
        "instruction_sha256": hash_text(normalized(question)),
        "messages": messages,
        "tools": tools,
        "evidence": {
            "scenario_revision": SCENARIO,
            "environment": scenario["env_class_name"],
            "successful_tool_results": len(steps),
            "successful_mutations": len(writes),
            "observed_readback": readback,
            "terminal_signal": "Task Completed",
        },
    }
    length = sum(len(m.get("reasoning") or "") + len(m.get("content") or "") for m in messages) + len(row["tools"])
    return ((0 if readback else 1, length // 12000, rank(uid)), question, item)


def envscaler(reservations):
    catalog = {s["task_id"]: s for s in json.loads((CACHE / "env-scenarios.json").read_bytes())}
    groups = defaultdict(list)
    for i, row in enumerate(json.loads((CACHE / "env-trajectories.json").read_bytes())):
        info = row["task_info"]
        scenario = catalog[info["task_id"]]
        if info["task"] != scenario["task"] or info["env_id"] != scenario["env_id"]:
            raise ValueError("EnvScaler trajectory and source catalog disagree")
        candidate = env_candidate(row, scenario, i)
        if candidate:
            groups[scenario["env_class_name"]].append(candidate)
    return choose(groups, 400, reservations)


def pixels(img):
    rgb = img.convert("RGB")
    return hashlib.sha256(f"{rgb.width}x{rgb.height}/".encode() + rgb.tobytes()).hexdigest()


def android(reservations):
    src = directory("android")
    for name, spec in SOURCES["android"]["files"].items():
        if sha(src / name) != spec["sha256"]:
            raise ValueError(f"Android digest mismatch: {name}")
    official = json.loads((src / "splits.json").read_bytes())
    train = set(official["train"]) - set(
        chain.from_iterable(v for k, v in official.items() if k != "train" and isinstance(v, list))
    )
    excluded_pixels = set()
    for row in reservations.screens:
        with Image.open(OUT / row["image"]) as image:
            excluded_pixels.add(pixels(image))
    seen_images = set()
    groups = defaultdict(list)
    images = {}
    image_dir = DEST / "android-images"
    image_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(src / "android_control-00000-of-00020", "rb") as stream:
        while header := stream.read(12):
            size = struct.unpack("<QI", header)[0]
            fields = example_pb2.Example.FromString(stream.read(size)).features.feature
            if len(stream.read(4)) != 4:
                raise ValueError("Incomplete Android TFRecord")
            episode = fields["episode_id"].int64_list.value[0]
            if episode not in train:
                continue
            goal = fields["goal"].bytes_list.value[0].decode()
            if hash_text(normalized(goal)) in reservations.pilot_dev or reservations.blocked(goal):
                continue
            actions = [json.loads(a) for a in fields["actions"].bytes_list.value]
            eligible = [
                i for i, a in enumerate(actions) if i and a["action_type"] in {"click", "long_press", "scroll"}
            ]
            for step in sorted(eligible, key=lambda i: rank(f"{episode}/{i}")):
                raw = fields["screenshots"].bytes_list.value[step]
                with Image.open(io.BytesIO(raw)) as img:
                    w, h = img.size
                    image_hash = pixels(img)
                    if img.format != "PNG":
                        raise ValueError("Unexpected Android image format")
                act = actions[step]
                if (
                    image_hash in excluded_pixels
                    or image_hash in seen_images
                    or ("x" in act and not (0 <= act["x"] < w and 0 <= act["y"] < h))
                ):
                    continue
                seen_images.add(image_hash)
                file = image_dir / f"{episode}-{step}.png"
                images[str(file)] = raw
                prompt = (
                    f"Goal: {goal}\nPrevious actions: {json.dumps(actions[:step], ensure_ascii=False)}\n"
                    f"Choose the next Android action as JSON. Coordinates are pixels on a {w} by {h} screen."
                )
                uid = f"{episode}/{step}"
                item = {
                    "source": "android",
                    "id": uid,
                    "group": f"android/{episode}",
                    "revision": SOURCES["android"]["revision"],
                    "instruction_sha256": hash_text(normalized(goal)),
                    "image_path": str(file),
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": json.dumps(act, sort_keys=True)},
                    ],
                    "evidence": {
                        "source": "official human demonstration",
                        "episode": episode,
                        "step_zero_based": step,
                        "split": "train",
                        "action": act["action_type"],
                        "image_sha256": hashlib.sha256(raw).hexdigest(),
                        "rgb_sha256": image_hash,
                    },
                }
                groups[act["action_type"]].append(((len(prompt) // 1500, rank(uid)), goal, item))
                break
    selected = choose(groups, 400, reservations)
    for r in selected:
        path = Path(r["image_path"])
        if not path.exists() or sha(path) != r["evidence"]["image_sha256"]:
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(images[str(path)])
            tmp.replace(path)
    return selected


def main():
    load_sources()
    reservations = Reservations()
    rows = codeact(reservations) + envscaler(reservations) + android(reservations)
    if (
        len(rows) != 1200
        or len({r["group"] for r in rows}) != 1200
        or len({r["instruction_sha256"] for r in rows}) != 1200
    ):
        raise ValueError("App SFT shard has duplicate scenarios or the wrong size")
    path = DEST / "app.jsonl"
    temp = path.with_suffix(".partial")
    with temp.open("w") as f:
        for row in sorted(rows, key=lambda r: rank(r["group"])):
            print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=f)
    temp.replace(path)
    print(f"{path}: {dict(Counter(r['source'] for r in rows))}, SHA-256 {sha(path)}")


if __name__ == "__main__":
    main()
