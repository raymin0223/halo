"""Build the local catalog, audit the frozen panels and draw balanced on-policy groups."""

# ruff: noqa: PLC0415, T201

import argparse
import fcntl
import hashlib
import json
import random
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "private_record/phase1/mixed-rl"
DOMAINS = ("software", "support", "research", "app")
MATH_SCIENCE_DOMAIN = "math_science"
AGENT_DOMAINS = DOMAINS[1:]
NON_SWE_DOMAINS = (*AGENT_DOMAINS, MATH_SCIENCE_DOMAIN)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def lines(path):
    with path.open() as stream:
        yield from (json.loads(line) for line in stream)


def atomic(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def normalize(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


def grams(text):
    words = text.split()
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


class Panel:
    def __init__(self, references):
        self.postings = defaultdict(set)
        self.texts = {}
        self.ids = set()
        for _, _, key, text in references:
            self.ids.add(key)
            text = normalize(text)
            keys = grams(text)
            self.texts[text] = len(keys)
            for g in keys:
                self.postings[g].add(text)

    def match(self, text):
        text = normalize(text)
        if text in self.texts:
            return True
        keys = grams(text)
        overlaps = Counter(ref for g in keys for ref in self.postings.get(g, ()))
        for ref, common in overlaps.items():
            size = self.texts[ref]
            if 5 * common >= 4 * (len(keys) + size - common):
                return True
            if size >= 8 and common == size and " " + ref + " " in " " + text + " ":
                return True
        return False


def build():
    panel, sizes, panel_hash = frozen_panel()
    rows, seen, excluded, counts, inputs = [], set(), [], Counter(), {}
    for domain in DOMAINS:
        path = BASE / domain / "tasks.jsonl"
        inputs[domain] = digest(path.read_bytes())
        for row in lines(path):
            uid = row["id"]
            if uid in seen or row["domain"] != domain or not row["prompt"].strip():
                raise ValueError(f"Invalid candidate: {uid}")
            seen.add(uid)
            if overlaps_panel(panel, row):
                excluded.append(uid)
                continue
            rows.append(row)
            counts[domain] += 1
    if any(counts[d] < 4 for d in DOMAINS):
        raise ValueError(f"Four distinct problems required per domain: {counts}")
    return publish(rows, inputs, sizes, panel_hash, excluded)


def frozen_panel():
    from competition.gemma12b.check_native_panel_overlap import reference_tasks

    refs = sorted(reference_tasks())
    sizes = Counter(r[0] for r in refs)
    if sizes != {"compare": 414, "blind_final": 328}:
        raise ValueError(f"Frozen reference panel mismatch: {sizes}")
    return Panel(refs), sizes, digest(canonical(refs))


def overlaps_panel(panel, row):
    return row["id"] in panel.ids or any(
        panel.match(text) for text in {row["prompt"], row.get("overlap_text", "")} if text
    )


def publish(
    rows,
    inputs,
    sizes,
    panel_hash,
    excluded,
    *,
    levels=None,
    previous=None,
    activate=True,
    derivation=None,
    immutable_manifest=False,
):
    payload = b"".join(canonical(r) + b"\n" for r in sorted(rows, key=lambda r: r["id"]))
    key = digest(payload)
    manifest = {
        "release": key,
        "domains": dict(Counter(r["domain"] for r in rows)),
        "sources": dict(Counter(r["source"] for r in rows)),
        "source_digests": inputs,
        "panel_sha256": panel_hash,
        "panels": sizes,
        "excluded_global_overlap": excluded,
    }
    if derivation is not None:
        manifest["derivation"] = derivation
    active = BASE / "catalog.json"
    with (BASE / ".catalog.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if previous is not None:
            if json.loads(active.read_bytes()) != previous:
                raise ValueError("The active catalog changed while preparing the new release")
            if key == previous["release"]:
                current_labels = previous.get("routing_labels_sha256")
                if levels is not None and current_labels and current_labels != digest(canonical(levels)):
                    raise ValueError("Cannot change the routing labels of a published release")
                return previous
            former_manifest = release_path(previous["release"], ".manifest.json")
            if not former_manifest.exists():
                atomic(former_manifest, canonical(previous))
        label_path = release_path(key, ".labels.json")
        new_labels = None
        if label_path.exists():
            existing = label_path.read_bytes()
            if levels is not None and existing != canonical(levels):
                raise ValueError("Cannot change the routing labels of a published release")
            manifest["routing_labels_sha256"] = digest(existing)
        elif levels is not None:
            new_labels = canonical(levels)
            manifest["routing_labels_sha256"] = digest(new_labels)
        manifest_path = release_path(key, ".manifest.json")
        if (
            (not activate or immutable_manifest)
            and manifest_path.exists()
            and json.loads(manifest_path.read_bytes()) != manifest
        ):
            raise ValueError("Cannot change the manifest of a published release")
        if new_labels is not None:
            atomic(label_path, new_labels)
        atomic(release_path(key), payload)
        atomic(manifest_path, canonical(manifest))
        if activate:
            atomic(active, canonical(manifest))
    return manifest


def load_research_labels(directory):
    """Verify and index the archived task statements and their 31B difficulty labels."""
    from competition.gemma12b.mixed_rl.routing import RouteLabels

    candidates = (directory / "candidates.jsonl").read_bytes()
    summary = json.loads((directory / "summary.json").read_bytes())
    if summary.get("candidates_sha256") != digest(candidates) or summary.get("model") != "google/gemma-4-31B-it":
        raise ValueError("Research difficulty archive does not match its candidates or model")
    rows = [json.loads(line) for line in candidates.splitlines()]
    if any(row["domain"] != "research" for row in rows):
        raise ValueError("Research difficulty archive contains a non-research task")
    return {row["id"]: row for row in rows}, RouteLabels.load(rows, directory=directory)


def validate_labeled_research(row, candidate):
    """Require the labeled prompt, source, and answer to match a supported reward schema."""
    from competition.gemma12b.mixed_rl.research import CITATION_MODE, CitationSearch, answer_key, score

    uid = row["id"]
    fields = ("id", "domain", "source", "source_id", "source_revision", "prompt", "overlap_text")
    metadata = row.get("metadata", {})
    source_fields = ("source_record", "source_revision", "source_task_id")
    if any(row.get(field) != candidate.get(field) for field in fields) or any(
        metadata.get(field) != candidate.get("metadata", {}).get(field) for field in source_fields
    ):
        raise ValueError(f"Research statement or source identity differs from its label: {uid}")
    private = row.get("private", {})
    if any(private.get(field) != value for field, value in candidate["private"].items()):
        raise ValueError(f"Research reward identity differs from its labeled candidate: {uid}")
    gold = private.get("gold_answer")
    mode = metadata.get("reward_mode")
    if answer_key(gold) is None:
        raise ValueError(f"Missing labeled research answer: {uid}")
    if row["source"] == "trillionlabs/SimScholar-RL" and mode == "extractive_qa":
        if not isinstance(private.get("paper_id"), str) or not re.fullmatch(r"[a-f0-9]{40}", private["paper_id"]):
            raise ValueError(f"Missing extractive reward paper identity: {uid}")
        return
    if row["source"] != "simscholar_citations" or mode != CITATION_MODE:
        raise ValueError(f"Unsupported labeled research reward schema: {uid}")
    try:
        fixture = private["citation_fixture"]
        search = CitationSearch(fixture)
        seed = str(private["seed_corpus_id"])
        target = str(private["target_corpus_id"])
        required = fixture["evidence_sections"]
        references = {hit["paper_id"] for hit in search.references(seed)}
        if target not in required or not required.keys() <= references:
            raise ValueError("Missing citation path")
        for paper_id, sections in required.items():
            if not sections or not all(search.read_section(paper_id, section).get("text") for section in sections):
                raise ValueError("Missing citation evidence section")
        aliases = private.get("answer_aliases", [])
        if not isinstance(aliases, list) or any(answer_key(alias) is None for alias in aliases):
            raise ValueError("Invalid citation answer aliases")
        grounded = score(row, gold, search.section_reads)
        if (grounded, score(row, gold), score(row, "", search.section_reads)) != (1, 0, 0):
            raise ValueError("Invalid citation reward controls")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid citation fixture for labeled research: {uid}") from exc


def replace_research(path, *, labels_directory=None, source_release=None, activate=True):
    """Publish selected research alongside non-research tasks from a chosen catalog release."""
    from competition.gemma12b.mixed_rl.routing import RouteLabels, measurement_level

    current = json.loads((BASE / "catalog.json").read_bytes())
    key, old_rows = catalog(source_release or current["release"])
    source = current if key == current["release"] else json.loads(release_path(key, ".manifest.json").read_bytes())
    panel, sizes, panel_hash = frozen_panel()
    if source["release"] != key or source["panel_sha256"] != panel_hash:
        raise ValueError("The source catalog manifest has a mismatched release or reference panel")
    inputs = dict(source["source_digests"])
    selected = path.read_bytes()
    inputs["research"] = digest(selected)
    old_by_id = {row["id"]: row for row in old_rows}
    old_levels = RouteLabels.load(old_rows, release=key).levels
    rows = [row for row in old_rows if row["domain"] != "research"]
    levels = {row["id"]: old_levels[row["id"]] for row in rows}
    research = [json.loads(line) for line in selected.splitlines()]
    if len(research) < 4:
        raise ValueError("Four distinct research problems required")
    archive, labels = load_research_labels(labels_directory) if labels_directory is not None else ({}, None)
    for row in research:
        uid = row["id"]
        if uid in levels or row["domain"] != "research" or not row["prompt"].strip():
            raise ValueError(f"Invalid research candidate: {uid}")
        if overlaps_panel(panel, row):
            raise ValueError(f"Research candidate overlaps the frozen panel: {uid}")
        if uid in archive:
            validate_labeled_research(row, archive[uid])
            level = labels.levels[uid]
        elif old_by_id.get(uid) == row:
            level = old_levels[uid]
        else:
            measurement = row.get("metadata", {}).get("difficulty_measurement")
            if not isinstance(measurement, dict) or measurement.get("model") != "google/gemma-4-E4B-it":
                raise ValueError(f"Research candidate requires an E4B difficulty measurement: {uid}")
            level = measurement_level(measurement)
        levels[uid] = level
        rows.append(row)
    RouteLabels.from_levels(rows, levels)
    derivation = dict(source.get("derivation", {}))
    if source_release or labels is not None:
        derivation["research_replacement_source_release"] = key
    if labels is not None:
        derivation["research_difficulty_rows_sha256"] = labels.sha256
    return publish(
        rows,
        inputs,
        sizes,
        panel_hash,
        source["excluded_global_overlap"],
        levels=levels,
        previous=current if activate else None,
        activate=activate,
        derivation=derivation or None,
    )


def patch_paths(patch):
    """List changed paths without applying the patch, including both sides of path moves."""
    data = patch.encode()
    command = ["git", "apply", "--numstat", "-z", "--no-index"]
    directions = ([], ["--reverse"]) if re.search(rb"(?m)^(rename|copy) from ", data) else ([],)
    paths = set()
    for direction in directions:
        stats = subprocess.check_output([*command, *direction], input=data, stderr=subprocess.PIPE, timeout=20)
        paths.update(line.split(b"\t", 2)[2].decode() for line in stats.split(b"\0")[:-1])
    return paths


def smith_test_nodes(raw, field):
    nodes = raw[field]
    return json.loads(nodes) if isinstance(nodes, str) else nodes


def smith_inline_f2p_paths(raw):
    """Find F2P test nodes in Python source paths the upstream generator may delete."""
    paths = set()
    for node in smith_test_nodes(raw, "FAIL_TO_PASS"):
        file, separator, _ = node.partition("::")
        path = PurePosixPath(file)
        if (
            separator
            and path.suffix == ".py"
            and not path.name.lower().startswith("test")
            and not path.stem.endswith("test")
            and not {"tests", "test", "specs"}.intersection(path.parts[:-1])
        ):
            # SWE-smith's convention recognizes dedicated test paths by their filenames and directories.
            paths.add(file)
    return paths


def smith_file_risks(rows):
    """Find repairs that can be restored and F2P source modules that can be deleted."""
    import pyarrow.parquet as pq

    inputs = json.loads((BASE.parent / "swe-rl-provisional/metadata.json").read_bytes())
    by_file = defaultdict(list)
    for row in rows:
        if row["source"] == "swe_smith":
            by_file[row["env"]["source_file"]].append(row)
    overlaps, inline_f2p = {}, {}
    fields = ["instance_id", "repo", "problem_statement", "patch", "FAIL_TO_PASS", "PASS_TO_PASS"]
    for source, indexed in sorted(by_file.items()):
        path = ROOT / "private_record/sources" / source
        with path.open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != inputs["inputs_sha256"][str(path.relative_to(ROOT))]
            ):
                raise ValueError(f"SWE-smith source shard changed: {source}")
        upstream = pq.read_table(path, columns=fields).take([row["env"]["source_row"] for row in indexed])
        for row, raw in zip(indexed, upstream.to_pylist(), strict=True):
            uid = row["id"]
            if (uid, row["env"]["repo"], row["prompt"]) != (
                raw["instance_id"],
                raw["repo"],
                raw["problem_statement"].strip(),
            ):
                raise ValueError(f"SWE-smith source row changed: {uid}")
            changed = patch_paths(raw["patch"])
            collision = {}
            for field in ("FAIL_TO_PASS", "PASS_TO_PASS"):
                paths = sorted(changed.intersection(node.split("::", 1)[0] for node in smith_test_nodes(raw, field)))
                if paths:
                    collision[field] = paths
            if collision:
                overlaps[uid] = collision
            paths = smith_inline_f2p_paths(raw)
            if paths:
                inline_f2p[uid] = sorted(paths)
    return overlaps, inline_f2p


def filter_smith_overlap(source_release):
    """Publish a filtered release without changing the default catalog or earlier releases."""
    from competition.gemma12b.mixed_rl.routing import RouteLabels

    key, original = catalog(source_release)
    source_manifest = json.loads(release_path(key, ".manifest.json").read_bytes())
    overlaps, inline_f2p = smith_file_risks(original)
    excluded = overlaps.keys() | inline_f2p.keys()
    if not excluded:
        return source_manifest
    retained = [row for row in original if row["id"] not in excluded]
    if sum(row["domain"] == "software" for row in retained) < 4:
        raise ValueError("Four distinct software problems required after filtering")
    old_levels = RouteLabels.load(original, release=key).levels
    levels = {row["id"]: old_levels[row["id"]] for row in retained}
    return publish(
        retained,
        source_manifest["source_digests"],
        source_manifest["panels"],
        source_manifest["panel_sha256"],
        source_manifest["excluded_global_overlap"],
        levels=levels,
        activate=False,
        derivation={
            "source_release": key,
            "excluded_smith_test_path_overlap": overlaps,
            "excluded_smith_inline_f2p": inline_f2p,
        },
    )


def filter_gold_timeouts(source_release, ledger, *, activate=False):
    """Derive a catalog from reviewed, revision-bound gold timeouts."""
    from competition.gemma12b.mixed_rl.routing import RouteLabels

    previous = json.loads((BASE / "catalog.json").read_bytes()) if activate else None
    key, original = catalog(source_release)
    if previous is not None and previous["release"] != key:
        raise ValueError("The source release must be active to activate the gold timeout filter")
    source = json.loads(release_path(key, ".manifest.json").read_bytes())
    records = json.loads(ledger.read_bytes())
    if source["release"] != key or not isinstance(records, dict) or not isinstance(records.get("excluded"), dict):
        raise ValueError("Invalid source manifest or gold timeout ledger")

    derivation = dict(source.get("derivation", {}))
    already_excluded = derivation.get("excluded_swe_gold_timeouts", {})
    by_id = {row["id"]: row for row in original}
    exclusions = {}
    for uid, record in records["excluded"].items():
        if (
            not isinstance(record, dict)
            or record.get("source") not in ("swe_smith", "swe_gym")
            or not isinstance(record.get("dataset_revision"), str)
            or not record["dataset_revision"]
            or record.get("deadline") not in ("source_test", "whole_case")
            or type(record.get("timeout_seconds")) is not int
            or record["timeout_seconds"] <= 0
            or any(
                not isinstance(record.get(field), str) or not re.fullmatch(r"[a-f0-9]{64}", record[field])
                for field in ("report_sha256", "gold_sha256")
            )
        ):
            raise ValueError(f"Invalid gold timeout proof: {uid}")
        row = by_id.get(uid)
        if row is None and already_excluded.get(uid) == record:
            continue
        if (
            row is None
            or row["domain"] != "software"
            or row["source"] != record["source"]
            or row.get("env", {}).get("dataset_revision") != record["dataset_revision"]
        ):
            raise ValueError(f"Gold timeout task or source revision does not match: {uid}")
        exclusions[uid] = record

    if not exclusions and not activate:
        return source
    retained = [row for row in original if row["id"] not in exclusions]
    if sum(row["domain"] == "software" for row in retained) < 4:
        raise ValueError("Four distinct software problems required after filtering")
    old_levels = RouteLabels.load(original, release=key).levels
    levels = {row["id"]: old_levels[row["id"]] for row in retained}
    if exclusions:
        derivation["gold_timeout_exclusion_source_release"] = key
        derivation["excluded_swe_gold_timeouts"] = {**already_excluded, **exclusions}
    return publish(
        retained,
        source["source_digests"],
        source["panels"],
        source["panel_sha256"],
        source["excluded_global_overlap"],
        levels=levels,
        previous=previous,
        activate=activate,
        derivation=derivation if exclusions or "derivation" in source else None,
        immutable_manifest=True,
    )


def actor_rows(manifest, rows):
    """Expose only the public student prompt and opaque environment routing fields."""
    by_id = {r["id"]: r for r in rows}
    for group in manifest["groups"]:
        verify_group(manifest, group)
        row = by_id[group["id"]]
        yield {
            "prompt": row["prompt"],
            "id": row["id"],
            "domain": row["domain"],
            "group": group["group"],
            "release": manifest["release"],
            "loop_num_passes": group["loop_num_passes"],
        }


def release_path(key, suffix=".jsonl"):
    if not isinstance(key, str) or re.fullmatch(r"[a-f0-9]{64}", key) is None:
        raise ValueError("Expected a catalog SHA-256 release")
    return BASE / "releases" / (key + suffix)


def catalog(key=None):
    if key is None:
        key = json.loads((BASE / "catalog.json").read_bytes())["release"]
    data = release_path(key).read_bytes()
    if digest(data) != key:
        raise ValueError("Catalog hash mismatch")
    return key, [json.loads(line) for line in data.splitlines()]


def group_digest(manifest, group):
    from competition.gemma12b.mixed_rl.routing import FIXED_DEPTH_ROUTING, RANDOM_DEPTH_ROUTING

    identity = [
        manifest[k] for k in ("release", "policy", "step", "seed", "each", "generations", "verified_only", "routing")
    ]
    if "domain_counts" in manifest:
        identity.append(manifest["domain_counts"])
    fields = [identity, group["id"], group["domain"], group["difficulty"], group["loop_num_passes"]]
    if "scores_sha256" in manifest["routing"] and manifest["routing"].get("strategy") not in (
        FIXED_DEPTH_ROUTING,
        RANDOM_DEPTH_ROUTING,
    ):
        fields.extend((group["q"], group["routing_score"]))
    return digest(canonical(fields))


def verify_group(manifest, group):
    """Reject edited routing fields or rollout seeds before admitting receipts."""
    from competition.gemma12b.mixed_rl.routing import (
        FIXED_DEPTH_ROUTING,
        LEGACY_VERSION,
        LEVELS,
        SCREEN_VERSION,
        VERSION,
        fixed_depth,
    )

    depth = group.get("loop_num_passes")
    routing = manifest["routing"]
    if (
        type(depth) is not int
        or depth not in (1, 2, 3)
        or group.get("difficulty") not in LEVELS
        or routing["version"] not in (VERSION, LEGACY_VERSION, SCREEN_VERSION)
        or (
            routing.get("strategy") == FIXED_DEPTH_ROUTING
            and depth != fixed_depth(routing.get("depth_counts"))
        )
        or (manifest.get("phase") == "screen" and depth != 1)
        or (manifest.get("phase") == "reroll" and depth == 1)
        or group_digest(manifest, group) != group["group"]
    ):
        raise ValueError("Group identity or routing does not match its manifest")
    if group["rollouts"] != rollout_seeds(group["group"], manifest["generations"]):
        raise ValueError("Rollout identities do not match the routed group")


def rollout_seeds(group, generations):
    return [{"index": i, "seed": int(digest(canonical([group, i]))[:8], 16)} for i in range(generations)]


def sample_swe_epoch(rng, members, count, state):
    """Use the remaining eligible issues before filling a batch from a new epoch."""
    number = state["number"]
    used = set(state["used_ids"])
    remaining = [iid for iid in members if iid not in used]
    if len(remaining) >= count:
        selected = rng.sample(remaining, count)
        used.update(selected)
    else:
        tail = rng.sample(remaining, len(remaining))
        tail_ids = set(tail)
        head = rng.sample([iid for iid in members if iid not in tail_ids], count - len(tail))
        number += 1
        selected = tail + head
        used = set(head)
    return selected, {"number": number, "used_ids": sorted(used)}


def no_swe_domains(available):
    return AGENT_DOMAINS if set(available) == set(AGENT_DOMAINS) else NON_SWE_DOMAINS


def domain_quotas(domains, groups_per_round, step):
    base, extras = divmod(groups_per_round, len(domains))
    quotas = dict.fromkeys(domains, base)
    for offset in range(extras):
        quotas[domains[(step * extras + offset) % len(domains)]] += 1
    return quotas


def draw(
    key,
    rows,
    policy,
    step,
    seed=42,
    each=4,
    generations=8,
    verified_only=False,
    *,
    difficulty=None,
    previous_routing=None,
    routing_scores=None,
    exclude_zero_of_eight=False,
    tasksync_min_one_from_round=None,
    swe_epoch=None,
    no_swe=False,
    depth_counts=None,
    random_depth_routing=False,
    depth_difficulty_weight=None,
):
    """Draw balanced domain quotas and assign depth before generation."""
    from competition.gemma12b.mixed_rl.routing import (
        DEPTH_DIFFICULTY_ROUTING,
        DORY_ROUTING,
        DORY_ROUTING_02,
        FIXED_DEPTH_ROUTING,
        RANDOM_DEPTH_ROUTING,
        VERSION,
        RouteLabels,
        assign_depths,
        e4b_depth_counts,
        fixed_depth,
    )

    if not policy.strip() or step < 0 or each <= 0 or generations <= 0:
        raise ValueError("Invalid round parameters")
    if exclude_zero_of_eight and routing_scores is None:
        raise ValueError("Excluding low recorded scores requires an E4B routing score snapshot")
    if no_swe and (verified_only or swe_epoch is not None or each != 8):
        raise ValueError("The no-SWE draw requires 32 problems and no SWE options")
    previous_strategy = (previous_routing or {}).get("strategy")
    scored_strategy = previous_strategy if previous_strategy in DEPTH_DIFFICULTY_ROUTING.values() else DORY_ROUTING
    if depth_difficulty_weight is not None:
        if type(depth_difficulty_weight) not in (int, float) or depth_difficulty_weight not in DEPTH_DIFFICULTY_ROUTING:
            raise ValueError("The depth difficulty weight must be 0.2 or 0.3")
        scored_strategy = DEPTH_DIFFICULTY_ROUTING[depth_difficulty_weight]
        if previous_routing is not None and previous_strategy != scored_strategy:
            raise ValueError("Cannot resume with a different depth routing strategy")
    if verified_only:
        from competition.gemma12b.mixed_rl.software_reward import is_ready
    if difficulty is None:
        difficulty = RouteLabels.load(rows, release=key)
    manifest = {
        "release": key,
        "policy": policy,
        "step": step,
        "seed": seed,
        "each": each,
        "generations": generations,
        "verified_only": verified_only,
        "phase": "rollout",
        "routing": {"version": VERSION, "labels_sha256": difficulty.sha256},
    }
    quotas = dict.fromkeys(DOMAINS, each)
    if no_swe or any(row["domain"] == MATH_SCIENCE_DOMAIN for row in rows):
        if each not in (4, 8):
            raise ValueError("The balanced draw requires 16 or 32 groups")
        domains = no_swe_domains(row["domain"] for row in rows) if no_swe else (*DOMAINS, MATH_SCIENCE_DOMAIN)
        groups_per_round = each * len(DOMAINS)
        quotas = domain_quotas(domains, groups_per_round, step)
        manifest["domain_counts"] = quotas
        if previous_routing is None and depth_counts is None:
            manifest["routing"]["depth_counts"] = e4b_depth_counts(groups_per_round)
    if depth_counts is not None:
        manifest["routing"]["depth_counts"] = depth_counts
    elif previous_routing is not None and "depth_counts" in previous_routing:
        manifest["routing"]["depth_counts"] = previous_routing["depth_counts"]
    random_depth_routing = random_depth_routing or previous_strategy == RANDOM_DEPTH_ROUTING
    recorded_counts = manifest["routing"].get("depth_counts")
    if (depth_difficulty_weight is not None or scored_strategy == DORY_ROUTING_02) and (
        routing_scores is None or random_depth_routing or fixed_depth(recorded_counts) is not None
    ):
        raise ValueError("A depth difficulty weight requires frozen routing scores and a mixed-depth scored draw")
    excluded = frozenset()
    if routing_scores is not None:
        manifest["routing"].update(
            strategy=scored_strategy, scores_sha256=routing_scores.sha256, exclude_zero_of_eight=exclude_zero_of_eight
        )
        if exclude_zero_of_eight:
            excluded = routing_scores.excluded
            if tasksync_min_one_from_round and step + 1 >= tasksync_min_one_from_round:
                excluded = excluded | routing_scores.tasksync_below_one
                # Record the sampling policy outside routing to preserve unrelated rollout seeds.
                manifest["tasksync_min_one_from_round"] = tasksync_min_one_from_round
    if random_depth_routing:
        manifest["routing"]["strategy"] = RANDOM_DEPTH_ROUTING
    elif fixed_depth(recorded_counts) is not None and (
        (previous_routing is None and depth_counts is not None)
        or previous_strategy == FIXED_DEPTH_ROUTING
    ):
        manifest["routing"]["strategy"] = FIXED_DEPTH_ROUTING
    if previous_strategy is not None and previous_strategy != manifest["routing"].get("strategy"):
        raise ValueError("Cannot resume with a different depth routing strategy")
    groups = []
    for domain, count in quotas.items():
        members = sorted(
            r["id"]
            for r in rows
            if r["domain"] == domain
            and r["id"] not in excluded
            and (not verified_only or domain != "software" or is_ready(r))
        )
        if len(members) < count:
            raise ValueError(f"{domain}: only {len(members)} eligible tasks for {count} draws")
        rng = random.Random(digest(canonical([key, step, seed, domain])))
        if domain == "software" and swe_epoch is not None:
            selected, manifest["routing"]["swe_epoch"] = sample_swe_epoch(rng, members, count, swe_epoch)
        else:
            selected = rng.sample(members, count)
        groups.extend({"id": uid, "domain": domain} for uid in selected)
    for group in groups:
        group["difficulty"] = difficulty.levels[group["id"]]
    assign_depths(groups, manifest, scores=routing_scores.scores if routing_scores is not None else None)
    for group in groups:
        group["group"] = group_digest(manifest, group)
        group["rollouts"] = rollout_seeds(group["group"], generations)
    random.Random(digest(canonical(manifest))).shuffle(groups)
    return {**manifest, "groups": groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    replace = sub.add_parser("replace-research")
    replace.add_argument("tasks", type=Path, help="Selected research task records as JSONL")
    replace.add_argument("--labels-directory", type=Path, help="Archive of candidates and their 31B difficulty labels")
    replace.add_argument("--source-release", help="Source catalog SHA-256 release; defaults to the active catalog")
    replace.add_argument("--no-activate", action="store_true", help="Write the release without activating it")
    filter_smith = sub.add_parser("filter-smith-overlap")
    filter_smith.add_argument("release", help="Source catalog SHA-256 release to filter")
    filter_gold = sub.add_parser("filter-gold-timeouts")
    filter_gold.add_argument("release", help="Source catalog SHA-256 release to filter")
    filter_gold.add_argument("ledger", type=Path, help="Reviewed and bound gold timeout records as JSON")
    filter_gold.add_argument("--activate", action="store_true", help="Make the filtered release the active catalog")
    sample = sub.add_parser("draw")
    sample.add_argument("--policy", required=True)
    sample.add_argument("--step", type=int, required=True)
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument("--verified-only", action="store_true")
    sample.add_argument("--output", type=Path, required=True)
    sample.add_argument(
        "--actor-rows", type=Path, help="Optional Halo-compatible JSONL with one public prompt per group"
    )
    args = parser.parse_args()
    if args.command == "build":
        print(json.dumps(build()))
    elif args.command == "replace-research":
        print(
            json.dumps(
                replace_research(
                    args.tasks,
                    labels_directory=args.labels_directory,
                    source_release=args.source_release,
                    activate=not args.no_activate,
                )
            )
        )
    elif args.command == "filter-smith-overlap":
        print(json.dumps(filter_smith_overlap(args.release)))
    elif args.command == "filter-gold-timeouts":
        print(json.dumps(filter_gold_timeouts(args.release, args.ledger, activate=args.activate)))
    else:
        key, rows = catalog()
        value = draw(key, rows, args.policy, args.step, args.seed, verified_only=args.verified_only)
        if args.actor_rows and args.actor_rows.resolve() == args.output.resolve():
            raise ValueError("Actor input and controller manifest need distinct paths")
        atomic(args.output, canonical(value))
        if args.actor_rows:
            atomic(args.actor_rows, b"".join(canonical(r) + b"\n" for r in actor_rows(value, rows)))


if __name__ == "__main__":
    main()
