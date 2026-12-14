"""Build the frozen Dev v2.0 dataset and load its agent-only Dev v3.0 panel."""

# ruff: noqa: PLC0415, T201
# Only the builder needs data preparation dependencies.
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

NAME = "dev-v2.0"
V3_NAME = "dev-v3.0"
PANEL_NAMES = (NAME, V3_NAME)
SEED = 42
SAMPLE_SEED = 43
COUNTS = {"support": 55, "research": 101, "app": 58, "aime": 30, "mmlu": 120}
V3_COUNTS = {key: COUNTS[key] for key in ("support", "research", "app")}
# Part of the frozen dataset fingerprint. Each evaluation records its actual prompt separately.
V3_SUPPORT_PROMPT_VERSION = "v5"
V3_RESEARCH_TOOL_BUDGET = 30
APPWORLD_MAX_EPISODE_OUTPUT_TOKENS = 80_000
SUPPORT_CUSTOMER_MAX_OUTPUT_TOKENS = 8_192
PHASE = Path(__file__).resolve().parents[2] / "private_record/phase1"
MANIFEST = PHASE / "dev-dataset-v2.0.json"
MANIFEST_SHA256 = "a9819301bafda333b7ef8967dde505718a54e527d1b24ee01cae992881d0bd63"
V3_MANIFEST = PHASE / "dev-dataset-v3.0.json"
V3_SHA256 = "25bbf415990895a0bf8d54188e12ee0937db834ef4750b1639b0e7387303df2f"
TRAIN_RELEASE = "2c72ecdd900444f0112664cc11196b79d0addba0bc832c61281bce1bef82f0e3"


def load(panel=NAME):
    if panel not in PANEL_NAMES:
        raise ValueError(f"Unknown development panel {panel!r}")
    # The standalone release contains exactly the canonical agent projection of v2.
    if panel == V3_NAME and V3_MANIFEST.is_file():
        raw = V3_MANIFEST.read_bytes()
        if hashlib.sha256(raw).hexdigest() != V3_SHA256:
            raise ValueError("Dev v3.0 dataset fingerprint changed")
        return json.loads(raw), V3_SHA256
    raw = MANIFEST.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    if checksum != MANIFEST_SHA256:
        raise ValueError("Dev v2.0 dataset fingerprint changed")
    dataset = json.loads(raw)
    if dataset["panel"] != NAME or dataset["seed"] != SEED or dataset["sample_seed"] != SAMPLE_SEED:
        raise ValueError("Unexpected dev v2.0 manifest")
    rows = dataset["rows"]
    ids = [row["id"] for items in rows.values() for row in items]
    if {key: len(items) for key, items in rows.items()} != COUNTS or len(ids) != len(set(ids)):
        raise ValueError("Invalid dev v2.0 task counts or IDs")
    if set(dataset["references"]) != {r["id"] for key in ("aime", "mmlu") for r in rows[key]}:
        raise ValueError("Missing or unexpected dev v2.0 reference answers")
    if panel == NAME:
        return dataset, checksum
    agent_dataset = {
        **dataset,
        "panel": V3_NAME,
        "rows": {key: rows[key] for key in V3_COUNTS},
        "references": {},
        "source_manifest_sha256": checksum,
        "support_prompt_version": V3_SUPPORT_PROMPT_VERSION,
        "support_customer_max_output_tokens": SUPPORT_CUSTOMER_MAX_OUTPUT_TOKENS,
        "research_tool_budget": V3_RESEARCH_TOOL_BUDGET,
        "appworld_max_episode_output_tokens": APPWORLD_MAX_EPISODE_OUTPUT_TOKENS,
    }
    payload = json.dumps(agent_dataset, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return agent_dataset, hashlib.sha256(payload).hexdigest()


def select(rows, n, key):
    if len(rows) < n:
        raise ValueError(f"Expected at least {n} eligible dev v2.0 items, found {len(rows)}")
    return sorted(rows, key=lambda row: hashlib.sha256(f"{SAMPLE_SEED}/{NAME}/{key(row)}".encode()).digest())[:n]


def support_rows(training, blind):
    from agents import support

    source = (support.AREAL / "tau2_rl_train.jsonl").read_bytes()
    if hashlib.sha256(source).hexdigest() != support.RL_SHA:
        raise ValueError("AReaL source digest changed")
    areal = {row["id"]: row for row in map(json.loads, source.splitlines())}
    sft_sources = {
        row["source_id"]: row["stratum"]
        for row in map(json.loads, (PHASE / "sft-provenance.jsonl").read_text().splitlines())
        if row["source"] == "tau_sft"
    }
    sft = defaultdict(list)
    with (support.AREAL / "tau2_sft_train.jsonl").open() as stream:
        for row in map(json.loads, stream):
            meta = row["metadata"]
            domain = sft_sources.pop(f"{meta['source_dialog_id']}/{meta['turn_index']}", None)
            if domain:
                parent = (meta.get("task_id") or "").partition("[PERSONA:")[0]
                sft[domain].append((parent, support.normalized(meta.get("reason_for_call"))))
    if sft_sources:
        raise ValueError("Missing AReaL SFT provenance")
    for domain, n in (("airline", 10), ("retail", 23), ("telecom", 22)):
        folder = support.UPSTREAM / "data/tau2/domains" / domain
        upstream = {row["id"]: row for row in support.read(folder / "tasks.json")}
        splits = support.read(folder / "split_tasks.json")
        reserved = [upstream[row["task_id"]] for row in blind if row["domain"] == domain]
        reserved.extend(
            upstream[row["source_id"]] if row["source"] == "sierra-tau2" else areal[row["source_id"]]
            for row in training
            if row["subdomain"] == domain
        )
        signatures = [support.keys(domain, row) for row in reserved]
        fields = set().union(*(fields for fields, _ in signatures))
        phrases = [phrase for _, phrase in signatures]
        parents = {row["id"].partition("[PERSONA:")[0] for row in reserved}
        candidates = []
        for task_id in splits["base"]:
            parent = task_id.partition("[PERSONA:")[0]
            task_fields, phrase = support.keys(domain, upstream[task_id])
            if parent in parents or task_fields & fields or any(support.same_request(phrase, p) for p in phrases):
                continue
            if any(
                parent == task
                or ("reason", reason) in task_fields
                or support.same_request(phrase, support.phrases(reason))
                for task, reason in sft[domain]
            ):
                continue
            candidates.append(
                {
                    "benchmark": "support",
                    "domain": domain,
                    "id": f"support/{domain}/{task_id}",
                    "task_id": task_id,
                    "group": support.sha(["tau2", domain, parent]),
                    "official_split": "base",
                    "revision": support.REV,
                }
            )
        yield from select(candidates, n, lambda row: row["id"])


def research_rows(blind):
    from agents import research

    path = research.DATA / "qa/full.jsonl"
    labels = research.DATA / "audit/recall_labels.jsonl"
    if research.sha(path) != research.QA_HASH or research.sha(labels) != research.LABEL_HASH:
        raise ValueError("AgentHop release changed")
    samples = list(map(json.loads, path.read_text().splitlines()))
    annotated = {row["sample_id"] for row in map(json.loads, labels.read_text().splitlines())}
    held_out = {row["id"] for row in blind}
    evidence = set().union(
        *(
            {row["seed_paper_id"], *row["gold_paper_ids"], *row["bridge_paper_ids"]}
            for row in samples
            if row["id"] in held_out
        )
    )
    for kind, n in (("single-target", 57), ("multi-target", 44)):
        eligible = [
            row
            for row in samples
            if row["question_type"] == kind
            and row["id"] in annotated
            and evidence.isdisjoint({row["seed_paper_id"], *row["gold_paper_ids"], *row["bridge_paper_ids"]})
        ]
        for row in select(eligible, n, lambda row: row["id"]):
            yield {
                "id": row["id"],
                "group": row["seed_paper_id"],
                "question_type": kind,
                "revision": research.DATA_REV,
            }


def app_rows(training):
    from agents import app

    train_groups = {row["source_id"].partition("_")[0] for row in training if row["source"] == "appworld"}
    prompts = {app.words(row["prompt"]) for row in training}
    shingles = defaultdict(set)
    for words in prompts:
        grams = frozenset(zip(words, words[1:], words[2:], strict=False))
        for gram in grams:
            shingles[gram].add(grams)
    selected, held_out = [], {}
    for split, n in (("test_normal", 17), ("test_challenge", 41)):
        groups = defaultdict(list)
        for uid in app.split_ids(split):
            groups[uid.partition("_")[0]].append(uid)
        if any(len(ids) != 3 for ids in groups.values()):
            raise ValueError(f"Unexpected AppWorld scenario size in {split}")
        excluded = train_groups.copy()
        for group, ids in groups.items():
            for uid in ids:
                spec = json.loads((app.STORE / "data/tasks" / uid / "specs.json").read_bytes())
                words = app.words(spec["instruction"])
                grams = frozenset(zip(words, words[1:], words[2:], strict=False))
                near = {match for gram in grams for match in shingles.get(gram, ())}
                if words in prompts or any(5 * len(grams & match) >= 4 * len(grams | match) for match in near):
                    excluded.add(group)
        group_count = (n + 2) // 3
        picked = select(groups.keys() - excluded, group_count, lambda group, split=split: f"{split}/{group}")
        split_rows = [
            {"id": uid, "group": group, "benchmark": "appworld", "upstream_split": split}
            for group in picked
            for uid in select(groups[group], len(groups[group]), str)
        ]
        selected.extend(split_rows[:n])
        held_out[split] = [
            uid for group, ids in groups.items() if group not in excluded and group not in picked for uid in ids
        ]
    return selected, held_out


def knowledge_rows():
    from panel import SOURCES, digest, mmlu_groups, mmlu_prompt, normalized, parquet, read_lines

    aime = [row for row in read_lines(PHASE / "panel.jsonl") if row["source"] == "aime"]
    refs = {r["id"]: r["answer"] for r in read_lines(PHASE / "references.jsonl") if r["id"].startswith("aime-")}
    test = parquet("mmlu", "test")
    groups, demos = mmlu_groups(test)
    population = Counter(row["category"] for row in test)
    sizes = {subject: population[subject] * COUNTS["mmlu"] for subject in groups}
    total = len(test)
    quotas = {subject: size // total for subject, size in sizes.items()}
    remainders = sorted(groups, key=lambda subject: (-(sizes[subject] % total), subject))
    for subject in remainders[: COUNTS["mmlu"] - sum(quotas.values())]:
        quotas[subject] += 1
    mmlu = []
    for subject, rows in sorted(groups.items()):
        for row in select(rows, quotas[subject], lambda row: row["question_id"]):
            uid = f"mmlu-{row['question_id']}"
            mmlu.append(
                {
                    "id": uid,
                    "source": "mmlu",
                    "subject": subject,
                    "revision": SOURCES["mmlu"]["revision"],
                    "group": digest(normalized(row["question"])),
                    "prompt": mmlu_prompt(subject, demos[subject], row),
                }
            )
            refs[uid] = row["answer"]
    return aime, mmlu, refs


def build():
    path = PHASE / "mixed-rl/releases" / f"{TRAIN_RELEASE}.jsonl"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRAIN_RELEASE:
        raise ValueError("Audited v2.0 training catalog changed")
    training = defaultdict(list)
    for row in map(json.loads, raw.splitlines()):
        training[row["domain"]].append(row)
    blind = json.loads((PHASE / "agent-panels/blind_final.json").read_bytes())
    app, held_out = app_rows(training["app"])
    aime, mmlu, references = knowledge_rows()
    rows = {
        "support": list(support_rows(training["support"], blind["support"])),
        "research": list(research_rows(blind["research"])),
        "app": app,
        "aime": aime,
        "mmlu": mmlu,
    }
    return {
        "panel": NAME,
        "seed": SEED,
        "sample_seed": SAMPLE_SEED,
        "audited_training_release": TRAIN_RELEASE,
        "rows": rows,
        "references": references,
        "appworld_test_holdout": held_out,
    }


def main():
    payload = json.dumps(build(), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if hashlib.sha256(payload.encode()).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Dev v2.0 sources do not reproduce the published dataset")
    with NamedTemporaryFile("w", dir=MANIFEST.parent) as tmp:
        tmp.write(payload)
        tmp.flush()
        try:
            MANIFEST.hardlink_to(tmp.name)
        except FileExistsError:
            if MANIFEST.read_text() != payload:
                raise ValueError("Cannot replace a published dev v2.0 dataset") from None
    _, checksum = load()
    print(f"{MANIFEST} {checksum} ({sum(COUNTS.values())} tasks)")


if __name__ == "__main__":
    main()
