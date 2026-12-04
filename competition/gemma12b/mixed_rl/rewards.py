"""Grade trusted controller artifacts with bounded CPU concurrency; assemble complete on-policy groups."""

# ruff: noqa: PLC0415

import argparse
import json
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from competition.gemma12b.mixed_rl.pool import atomic, canonical, catalog, lines
from competition.gemma12b.swe_rl_reward import training_reward


def score(task, evidence):
    domain = task["domain"]
    if domain == "software":
        from competition.gemma12b.mixed_rl.software_reward import grade

        if "report" in evidence:
            raw = grade(task, evidence)
        else:
            from competition.gemma12b.mixed_rl.patches import grade_patches

            raw = grade_patches(task, [evidence["patch"]])[0]
        return raw, training_reward(int(raw), evidence["assistant_output_tokens"])
    if domain == "support":
        from competition.gemma12b.mixed_rl.support import grade

        raw = grade(task, evidence)
    elif domain == "app":
        from competition.gemma12b.mixed_rl.app_reward import grade_app

        raw = grade_app(task, evidence)
    elif domain == "research":
        from competition.gemma12b.mixed_rl.research import score as research_score

        raw = research_score(task, evidence["final_answer"])
    else:
        raise ValueError(f"Unknown reward domain: {domain}")
    if not isinstance(raw, (int, float)) or not math.isfinite(raw) or not 0 <= raw <= 1:
        raise ValueError("Invalid raw reward")
    return float(raw), float(raw)


def software_batch(task, entries):
    from competition.gemma12b.mixed_rl.patches import grade_patches

    evidence = [entry["evidence"] for entry in entries]
    rewards = grade_patches(task, [e["patch"] for e in evidence])
    return [(r, training_reward(int(r), e["assistant_output_tokens"])) for r, e in zip(rewards, evidence, strict=True)]


def adjudicate(manifest, rows, receipts, workers=8):
    tasks = {t["id"]: t for t in rows}
    expected = {(g["group"], r["index"]): (g, r["seed"]) for g in manifest["groups"] for r in g["rollouts"]}
    observed, results = set(), defaultdict(dict)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}
        batches = defaultdict(list)
        for line in receipts:
            key = (line["group"], line["index"])
            if key in observed or key not in expected:
                raise ValueError("Duplicate or unexpected trajectory")
            g, seed = expected[key]
            if any(line[k] != manifest[k] for k in ("release", "policy", "step")) or (
                line["id"] != g["id"] or line["seed"] != seed
            ):
                raise ValueError("Rollout identity does not match frozen policy round")
            observed.add(key)
            if line.get("infrastructure_error"):
                results[key[0]][key[1]] = {"error": "upstream_infrastructure_error"}
                continue
            if g["domain"] == "software" and "report" not in line["evidence"]:
                batch = batches[key[0]]
                batch.append(line)
                if len(batch) == len(g["rollouts"]):
                    pending[pool.submit(software_batch, tasks[g["id"]], batch)] = [(key[0], e["index"]) for e in batch]
                    del batches[key[0]]
            else:
                pending[pool.submit(score, tasks[g["id"]], line["evidence"])] = key
        for group, batch in batches.items():
            # A controller may already have receipts for some peers in a group.
            pending[pool.submit(software_batch, tasks[batch[0]["id"]], batch)] = [(group, e["index"]) for e in batch]
        for future in as_completed(pending):
            keys = pending[future]
            many = isinstance(keys, list)
            if not many:
                keys = [keys]
            try:
                values = future.result()
                for (group, index), (raw, shaped) in zip(keys, values if many else [values], strict=True):
                    results[group][index] = {"raw": raw, "reward": shaped}
            except Exception as exc:
                for group, index in keys:
                    results[group][index] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    groups = []
    for g in manifest["groups"]:
        outcomes = [results[g["group"]].get(r["index"], {"error": "missing_receipt"}) for r in g["rollouts"]]
        if any("error" in o for o in outcomes):
            status = "invalid_group"
        elif len({o["raw"] for o in outcomes}) == 1:
            status = "uniform_reward"
        else:
            status = "update"
            mean = sum(o["reward"] for o in outcomes) / len(outcomes)
            for outcome in outcomes:
                outcome["advantage"] = outcome["reward"] - mean
        groups.append(
            {"id": g["id"], "domain": g["domain"], "group": g["group"], "status": status, "outcomes": outcomes}
        )
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("round", "receipts", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=8)
    args = parser.parse_args()
    key, rows = catalog()
    manifest = json.loads(args.round.read_bytes())
    if manifest["release"] != key:
        raise ValueError("Round belongs to a different data release")
    result = adjudicate(manifest, rows, lines(args.receipts), args.workers)
    atomic(args.output, canonical({k: manifest[k] for k in ("release", "policy", "step")} | {"groups": result}))
