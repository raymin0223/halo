"""Prepare isolated, offline AWM and TaskSync app RL fixtures from pinned snapshots."""

# ruff: noqa: T201

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

try:
    from .app_reward import POOL, ROOT, SOURCES, worker
except ImportError:
    from app_reward import POOL, ROOT, SOURCES, worker

AWM_REV = "dde80a0283fe781bdc51656bce57063dc5650213"
SYNC_REV = "12dcff7fc16494b35142e16e790ac535b8f0de30"
APP_TOPICS = re.compile(
    r"^(?:e_?commerce|booking|marketplace|task_management|crm|inventory_management|event_management|subscription_management|project_management|learning_management|document_management|form_builder|customer_support|wishlist|order_management|bookmark|recipe|content_library|logistics|ticketing|team_messaging|fundraising|hotel|restaurant|library|education|grocery|productivity|shopping|flight_booking|course|music|media_streaming|rental|calendar|travel)"
)
EXCLUDE = re.compile(
    r"\b(?:exfiltrat\w*|cyber\w*|exploit\w*|weapon\w*|gun|guns|ammunition|firearm\w*|malware|ransomware|credential theft|hacking|pentest\w*|vulnerabilit\w*|phishing|pathogen\w*|toxin\w*|outbreak|drug interaction|clinical trial|controlled substance|catalyst|chemical synthesis|bioweapon\w*|privilege review|security scan|security audit)\b",
    re.I,
)


def words(t):
    return re.findall(r"[a-z0-9]+", t.lower())


def grams(t):
    w = words(t)
    return set(zip(w, w[1:], w[2:], strict=False))


def reserved():
    root = ROOT / "private_record/phase1"
    refs = {}
    for f in (root / "agent-panels").glob("*.json"):
        items = json.loads(f.read_text())
        if not isinstance(items, dict):
            continue
        for item in items.get("app", []):
            slug = item["id"]
            file = ROOT / "private_record/sources/appworld/data/tasks" / slug / "specs.json"
            refs[slug] = json.loads(file.read_text())["instruction"]
    for panel in [root / "panel.jsonl", *(root / "panels").glob("*.jsonl")]:
        for row in map(json.loads, panel.open()):
            if row["source"] == "screenspot":
                refs[row["id"]] = row["prompt"].split("screenshot: ")[-1].split("\n")[0]
    if not refs or not any(k.startswith("screen-") for k in refs):
        raise RuntimeError("missing evaluation panels")
    return {k: (" ".join(words(t)), grams(t)) for k, t in refs.items()}


def overlaps(t, refs):
    norm, g = " ".join(words(t)), grams(t)
    return any(norm == n or (g and h and len(g & h) >= 0.8 * len(g | h)) for n, h in refs.values())


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def choose_sync(inputs):
    d, refs = inputs
    ident = "tasksync:" + d.name + ":v0"
    v = d / "v0"
    prompt = (v / "prompt.md").read_text().strip()
    if EXCLUDE.search(d.name.replace("_", " ") + " " + prompt):
        return [], [("excluded_topic", ident)]
    if overlaps(prompt, refs):
        return [], [("evaluation_overlap", ident)]
    base = POOL / "fixtures/tasksync" / d.name
    base.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(v / "env.py", base / "env.py")
    try:
        if not (base / "initial.db").is_file():
            with tempfile.TemporaryDirectory(dir=base) as tmp:
                tmp = Path(tmp)
                worker("sync_build", tmp, base, v / "data.py")
                (tmp / "workspace").replace(base / "workspace")
                (tmp / "state.db").replace(base / "initial.db")
        with tempfile.TemporaryDirectory() as tmp:
            ep = Path(tmp)
            shutil.copyfile(base / "initial.db", ep / "state.db")
            shutil.copytree(base / "workspace", ep / "workspace")
            baseline = worker("sync_grade", ep, base, base / "env.py", answer="")
            tools = worker("sync_tools", ep, base, base / "env.py")
            if baseline != 0 or not tools:
                return [], [("nonzero_empty_or_no_tools", ident)]
            control = worker("sync_positive_control", ep, base, base / "env.py")
            if not 0 < control <= 1:
                return [], [("positive_control_failed", ident)]
        row = {
            "domain": "app",
            "source": "tasksync",
            "id": ident,
            "fixture": d.name,
            "revision": SYNC_REV,
            "prompt": prompt,
            "tool_count": len(tools),
            "native_oracle_reward": control,
            "upstream_difficulty": None,
        }
        return [row], []
    except Exception as e:
        return [], [("native_failure", f"{ident} {e}"[-1500:])]


def choose_awm(args):
    name, assets, refs = args
    errors, rows = [], []
    base = POOL / "fixtures/awm" / name
    base.mkdir(parents=True, exist_ok=True)
    (base / "env.py").write_text(assets["env"]["full_code"])
    try:
        if not (base / "initial.db").is_file():
            stmts = [stmt for t in assets["db"]["db_schema"]["tables"] for stmt in [t["ddl"], *t["indexes"]]]
            stmts += [s for t in assets["sample"]["sample_data"]["tables"] for s in t["insert_statements"]]
            with tempfile.TemporaryDirectory(dir=base) as tmp:
                worker("awm_build", tmp, base, statements=stmts)
                (Path(tmp) / "state.db").replace(base / "initial.db")
        # Import the actual environment, redirect it to this episode's DB and
        # require a valid service schema before admitting any task from it.
        with tempfile.TemporaryDirectory() as tmp:
            ep = Path(tmp)
            shutil.copyfile(base / "initial.db", ep / "state.db")
            schema = worker("http_tools", ep, base, base / "env.py")
            paths = schema["paths"]
            if not paths:
                raise ValueError("empty OpenAPI schema")
            dump(base / "tools.json", schema)
            for i, task in enumerate(assets["tasks"]["tasks"]):
                ident = f"awm:{name}:{i}"
                if name == "e_commerce_33" and i == 0:
                    # The verifier first picks a $299.99 item despite the $200 task budget.
                    errors.append(("verified_unsatisfiable", ident))
                    continue
                if EXCLUDE.search(task) or overlaps(task, refs):
                    errors.append(("topic_or_overlap", ident))
                    continue
                grade = assets["verifiers"].get(i)
                if not grade or grade["task"] != task:
                    errors.append(("missing_verifier", ident))
                    continue
                code = grade["verification"]["code"]
                file = base / f"verify-{i}.py"
                file.write_text(code)
                try:
                    baseline = worker("awm_grade", ep, base, file, answer="")
                    if baseline:
                        errors.append(("nonzero_empty", ident))
                        continue
                    rows.append(
                        {
                            "id": ident,
                            "source": "awm",
                            "domain": "app",
                            "prompt": task,
                            "fixture": name,
                            "verifier": file.name,
                            "revision": AWM_REV,
                            "tool_count": sum(len(v) for v in paths.values()),
                            "upstream_difficulty": None,
                        }
                    )
                except Exception as e:
                    errors.append(("native_failure", f"{ident} {e}"[-1500:]))
        return rows, errors
    except Exception as e:
        return [], [("native_fixture_failure", f"{name} {e}"[-1500:])]


def prepare(mode, workers):
    refs = reserved()
    if mode == "tasksync":
        items = [(d, refs) for d in sorted((SOURCES / "tasksync").iterdir()) if d.is_dir()]
        fn = choose_sync
    else:
        awm = SOURCES / "awm"

        def load(stem):
            return map(json.loads, (awm / f"gen_{stem}.jsonl").open())

        assets = {
            r["scenario"]: {"tasks": r, "verifiers": {}} for r in load("tasks") if APP_TOPICS.match(r["scenario"])
        }
        for key, stem in (("env", "envs"), ("db", "db"), ("sample", "sample")):
            for r in load(stem):
                if r["scenario"] in assets:
                    assets[r["scenario"]][key] = r
        for r in load("verifier.pure_code"):
            if r["scenario"] in assets:
                assets[r["scenario"]]["verifiers"][r["task_idx"]] = r
        items = [(k, v, refs) for k, v in sorted(assets.items())]
        fn = choose_awm
    rows, rejected = [], []
    print(mode, "source groups", len(items), flush=True)
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        for i, (good, bad) in enumerate(ex.map(fn, items)):
            rows.extend(good)
            rejected.extend(bad)
            if i % 20 == 0:
                print(mode, i, len(rows), len(rejected), flush=True)
    # Preserve the full pool in stable order.
    rows.sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    seen, selected = set(), []
    for row in rows:
        key = " ".join(words(row["prompt"]))
        if key in seen:
            rejected.append(("duplicate_prompt", row["id"]))
        else:
            seen.add(key)
            selected.append(row)
    with (POOL / f"{mode}.jsonl").open("w") as out:
        for row in selected:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    dump(
        POOL / f"{mode}-audit.json",
        {
            "source": mode,
            "groups": len(items),
            "rows": len(selected),
            "eligible_before_budget": len(seen),
            "upstream_difficulty_labels": 0,
            "safe_scope_rejections": dict(Counter(k for k, v in rejected)),
            "rejected": rejected,
            "reserved_appworld": sum(not k.startswith("screen-") for k in refs),
            "reserved_screenspot": sum(k.startswith("screen-") for k in refs),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", choices=("awm", "tasksync", "merge"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    POOL.mkdir(parents=True, exist_ok=True)
    if a.source == "merge":
        files = ["awm", "tasksync"]
        with (POOL / "tasks.jsonl").open("w") as out:
            for f in files:
                out.write((POOL / f"{f}.jsonl").read_text())
        dump(POOL / "audit.json", {f: json.loads((POOL / f"{f}-audit.json").read_text()) for f in files})
    else:
        prepare(a.source, a.workers)
