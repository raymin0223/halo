"""Build the local catalog, audit the frozen panels and draw balanced on-policy groups."""

# ruff: noqa: PLC0415, T201

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "private_record/phase1/mixed-rl"
DOMAINS = ("software", "support", "research", "app")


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
    from competition.gemma12b.check_native_panel_overlap import reference_tasks

    refs = sorted(reference_tasks())
    sizes = Counter(r[0] for r in refs)
    if sizes != {"compare": 414, "blind_final": 328}:
        raise ValueError(f"Frozen reference panel mismatch: {sizes}")
    panel = Panel(refs)
    rows, seen, excluded, counts, inputs = [], set(), [], Counter(), {}
    for domain in DOMAINS:
        path = BASE / domain / "tasks.jsonl"
        inputs[domain] = digest(path.read_bytes())
        for row in lines(path):
            uid = row["id"]
            if uid in seen or row["domain"] != domain or not row["prompt"].strip():
                raise ValueError(f"Invalid candidate: {uid}")
            seen.add(uid)
            if uid in panel.ids or any(
                panel.match(text) for text in {row["prompt"], row.get("overlap_text", "")} if text
            ):
                excluded.append(uid)
                continue
            rows.append(row)
            counts[domain] += 1
    if any(counts[d] < 4 for d in DOMAINS):
        raise ValueError(f"Four distinct problems required per domain: {counts}")
    payload = b"".join(canonical(r) + b"\n" for r in sorted(rows, key=lambda r: r["id"]))
    key = digest(payload)
    atomic(BASE / "releases" / (key + ".jsonl"), payload)
    manifest = {
        "release": key,
        "domains": counts,
        "sources": dict(Counter(r["source"] for r in rows)),
        "source_digests": inputs,
        "panel_sha256": digest(canonical(refs)),
        "panels": sizes,
        "excluded_global_overlap": excluded,
    }
    atomic(BASE / "catalog.json", canonical(manifest))
    return manifest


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


def catalog():
    key = json.loads((BASE / "catalog.json").read_bytes())["release"]
    data = (BASE / "releases" / (key + ".jsonl")).read_bytes()
    if digest(data) != key:
        raise ValueError("Catalog hash mismatch")
    return key, [json.loads(line) for line in data.splitlines()]


def group_digest(manifest, group):
    identity = [
        manifest[k] for k in ("release", "policy", "step", "seed", "each", "generations", "verified_only", "routing")
    ]
    return digest(canonical([identity, group["id"], group["domain"], group["difficulty"], group["loop_num_passes"]]))


def verify_group(manifest, group):
    """Reject edited routing fields or rollout seeds before admitting receipts."""
    from competition.gemma12b.mixed_rl.routing import LEGACY_VERSION, LEVELS, SCREEN_VERSION, VERSION

    depth = group.get("loop_num_passes")
    if (
        type(depth) is not int
        or depth not in (1, 2, 3)
        or group.get("difficulty") not in LEVELS
        or manifest["routing"]["version"] not in (VERSION, LEGACY_VERSION, SCREEN_VERSION)
        or (manifest.get("phase") == "screen" and depth != 1)
        or (manifest.get("phase") == "reroll" and depth == 1)
        or group_digest(manifest, group) != group["group"]
    ):
        raise ValueError("Group identity or routing does not match its manifest")
    if group["rollouts"] != rollout_seeds(group["group"], manifest["generations"]):
        raise ValueError("Rollout identities do not match the routed group")


def rollout_seeds(group, generations):
    return [{"index": i, "seed": int(digest(canonical([group, i]))[:8], 16)} for i in range(generations)]


def draw(key, rows, policy, step, seed=42, each=4, generations=8, verified_only=False, *, difficulty=None):
    from competition.gemma12b.mixed_rl.routing import VERSION, RouteLabels, assign_depths

    if not policy.strip() or step < 0 or each <= 0 or generations <= 0:
        raise ValueError("Invalid round parameters")
    if verified_only:
        from competition.gemma12b.mixed_rl.software_reward import is_ready
    if difficulty is None:
        difficulty = RouteLabels.load(rows)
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
    groups = []
    for domain in DOMAINS:
        members = sorted(
            r["id"]
            for r in rows
            if r["domain"] == domain and (not verified_only or domain != "software" or is_ready(r))
        )
        if len(members) < each:
            raise ValueError(f"{domain}: only {len(members)} eligible tasks for {each} draws")
        rng = random.Random(digest(canonical([key, step, seed, domain])))
        groups.extend({"id": uid, "domain": domain} for uid in rng.sample(members, each))
    for group in groups:
        group["difficulty"] = difficulty.levels[group["id"]]
    assign_depths(groups, manifest)
    for group in groups:
        group["group"] = group_digest(manifest, group)
        group["rollouts"] = rollout_seeds(group["group"], generations)
    random.Random(digest(canonical(manifest))).shuffle(groups)
    return {**manifest, "groups": groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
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
