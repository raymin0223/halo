"""Grade trusted controller artifacts with bounded CPU concurrency and compute on-policy advantages."""

# ruff: noqa: PLC0415

import argparse
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from competition.gemma12b.mixed_rl import support_limits
from competition.gemma12b.mixed_rl.grading_diagnostics import GradingDiagnostics
from competition.gemma12b.mixed_rl.length_reward import output_length_penalty
from competition.gemma12b.mixed_rl.oprd_replay import MISSING_RECEIPT, SWE_TEST_TIMEOUT, replay_digest
from competition.gemma12b.mixed_rl.pool import (
    MATH_SCIENCE_DOMAIN,
    actor_rows,
    atomic,
    canonical,
    catalog,
    group_digest,
    lines,
    rollout_seeds,
    verify_group,
)
from competition.gemma12b.mixed_rl.routing import LEGACY_VERSION, SCREEN_VERSION, VERSION, route_survivors


def score(task, evidence):
    penalty = output_length_penalty(evidence["assistant_output_tokens"])
    domain = task["domain"]
    if domain == "software":
        from competition.gemma12b.mixed_rl.software_reward import grade

        if "report" in evidence:
            raw = grade(task, evidence)
        else:
            from competition.gemma12b.mixed_rl.patches import grade_patches

            raw = grade_patches(task, [evidence["patch"]])[0]
    elif domain == "support":
        from competition.gemma12b.mixed_rl.support import grade

        raw = grade(task, evidence)
    elif domain == "app":
        from competition.gemma12b.mixed_rl.app_reward import grade_app

        raw = grade_app(task, evidence)
    elif domain == "research":
        from competition.gemma12b.mixed_rl.research import score as research_score

        raw = research_score(task, evidence["final_answer"], evidence.get("section_reads", ()))
    elif domain == MATH_SCIENCE_DOMAIN:
        from competition.gemma12b.mixed_rl.math_science import score as math_science_score

        raw = math_science_score(task, evidence["final_answer"], evidence["finish_reason"])
    else:
        raise ValueError(f"Unknown reward domain: {domain}")
    if not isinstance(raw, (int, float)) or not math.isfinite(raw) or not 0 <= raw <= 1:
        raise ValueError("Invalid raw reward")
    return float(raw), float(raw) - penalty


def software_batch(task, entries, *, round_folder=None):
    from competition.gemma12b.mixed_rl.patches import IncompleteSWEBatch, grade_patches

    results = [None] * len(entries)
    valid = []
    for index, entry in enumerate(entries):
        evidence = entry["evidence"]
        try:
            diff = evidence["patch"]
            if not isinstance(diff, str):
                raise ValueError("Expected a text patch")
            penalty = output_length_penalty(evidence["assistant_output_tokens"])
        except (KeyError, TypeError, ValueError) as exc:
            results[index] = f"{type(exc).__name__}: {str(exc)[:300]}"
        else:
            valid.append((index, diff, penalty))
    if not valid:
        return results
    diffs = [diff for _, diff, _ in valid]
    try:
        rewards = grade_patches(task, diffs, round_folder=round_folder, allow_timeouts=True)
    except IncompleteSWEBatch as exc:
        rewards = [exc.outcomes.get(i, f"RuntimeError: {exc}") for i in range(len(diffs))]
    for (index, _, penalty), reward in zip(valid, rewards, strict=True):
        results[index] = reward if reward is None or isinstance(reward, str) else (reward, reward - penalty)
    return results


def adjudicate(manifest, rows, receipts, workers=8, *, round_folder=None, diagnostics=None):
    tasks = {t["id"]: t for t in rows}
    for group in manifest["groups"]:
        verify_group(manifest, group)
    expected = {(g["group"], r["index"]): (g, r["seed"]) for g in manifest["groups"] for r in g["rollouts"]}
    observed, results = set(), defaultdict(dict)
    replay_hashes = {}

    def ungraded(key, reason, **detail):
        group, index = key
        results[group][index] = {"error": reason}
        if diagnostics is not None:
            g, seed = expected[key]
            diagnostics.record(
                "ungraded_rollout",
                error=reason,
                index=index,
                seed=seed,
                **{k: g[k] for k in ("id", "domain", "group", "loop_num_passes")},
                **{k: manifest[k] for k in ("step", "policy", "release")},
                **detail,
            )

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
            if type(line.get("loop_num_passes")) is not int or line["loop_num_passes"] != g["loop_num_passes"]:
                raise ValueError("Served student depth does not match the routed group")
            observed.add(key)
            if line.get("infrastructure_error"):
                error = "upstream_infrastructure_error"
                if g["domain"] == "support" and line.get("inconclusive_reason") == support_limits.REASON:
                    error = support_limits.REASON
                ungraded(key, error, collection_error=str(line["infrastructure_error"])[:500])
                continue
            evidence = line.get("evidence")
            if not isinstance(evidence, dict):
                ungraded(key, "missing_evidence")
                continue
            if "student_turns" in evidence:
                replay_hashes[key] = replay_digest(evidence)
                # Keep long repeated prompt prefixes out of the CPU verifier queue.
                evidence = {k: v for k, v in evidence.items() if k != "student_turns"}
            if g["domain"] == "software" and "report" not in evidence:
                batch = batches[key[0]]
                batch.append({**line, "evidence": evidence})
                if len(batch) == len(g["rollouts"]):
                    future = pool.submit(software_batch, tasks[g["id"]], batch, round_folder=round_folder)
                    pending[future] = [(key[0], e["index"]) for e in batch]
                    del batches[key[0]]
            else:
                pending[pool.submit(score, tasks[g["id"]], evidence)] = key
        for group, batch in batches.items():
            # A controller may already have receipts for some peers in a group.
            future = pool.submit(software_batch, tasks[batch[0]["id"]], batch, round_folder=round_folder)
            pending[future] = [(group, e["index"]) for e in batch]
        for key in expected:
            if key not in observed:
                ungraded(key, MISSING_RECEIPT)
        for future in as_completed(pending):
            keys = pending[future]
            many = isinstance(keys, list)
            if not many:
                keys = [keys]
            try:
                values = future.result()
                pairs = list(zip(keys, values if many else [values], strict=True))
                for (group, index), scored in pairs:
                    if many and scored is None:
                        ungraded((group, index), SWE_TEST_TIMEOUT)
                        continue
                    if many and isinstance(scored, str):
                        ungraded((group, index), scored)
                        continue
                    raw, shaped = scored
                    results[group][index] = {"raw": raw, "reward": shaped}
                    if (group, index) in replay_hashes:
                        results[group][index]["replay_sha256"] = replay_hashes[group, index]
            except Exception as exc:
                for group, index in keys:
                    ungraded((group, index), f"{type(exc).__name__}: {str(exc)[:300]}", exception=exc)
    groups = []
    for g in manifest["groups"]:
        outcomes = [results[g["group"]][r["index"]] for r in g["rollouts"]]
        scored = [o for o in outcomes if "error" not in o]
        if len(scored) < 2:
            status = "invalid_group"
        elif len({o["raw"] for o in scored}) == 1:
            status = "uniform_reward"
        elif len({o["reward"] for o in scored}) == 1:
            status = "zero_advantage"
        else:
            status = "update"
            mean = sum(o["reward"] for o in scored) / len(scored)
            for outcome in scored:
                outcome["advantage"] = outcome["reward"] - mean
        groups.append(
            {
                **{k: g[k] for k in ("id", "domain", "group", "difficulty", "loop_num_passes")},
                "status": status,
                "outcomes": outcomes,
            }
        )
    return groups


def depth_summary(groups):
    """Count selected, usable and excluded prompt groups separately for each rollout depth."""
    result = {}
    for depth in (1, 2, 3):
        statuses = Counter(g["status"] for g in groups if g["loop_num_passes"] == depth)
        result[str(depth)] = {
            "selected": sum(statuses.values()),
            **{k: statuses[k] for k in ("update", "uniform_reward", "zero_advantage", "invalid_group")},
        }
    return result


def plan_after_screen(manifest, graded):
    """Keep one-pass survivors' graded trajectories and queue fresh deeper groups."""
    survivors = [g for g in graded if g["status"] == "update"]
    depths = route_survivors(survivors, manifest)
    plan = {k: v for k, v in manifest.items() if k != "groups"}
    plan.update(phase="reroll", groups=[], reused=[], screened_by_status=depth_summary(graded)["1"])
    for g in survivors:
        depth = depths[g["group"]]
        if depth == 1:
            plan["reused"].append(g)
            continue
        new = {k: g[k] for k in ("id", "domain", "difficulty")}
        new.update(loop_num_passes=depth, screen_group=g["group"])
        new["group"] = group_digest(plan, new)
        new["rollouts"] = rollout_seeds(new["group"], plan["generations"])
        plan["groups"].append(new)
    return plan


def grade_phase(manifest, rows, receipts, workers=8, *, round_folder=None, diagnostics=None):
    version = manifest["routing"]["version"]
    phase = manifest.get("phase")
    phases = {LEGACY_VERSION: (None,), SCREEN_VERSION: ("screen", "reroll"), VERSION: ("rollout",)}
    if phase not in phases.get(version, ()):
        raise ValueError("Unknown grading phase or protocol")
    graded = adjudicate(manifest, rows, receipts, workers, round_folder=round_folder, diagnostics=diagnostics)
    if phase == "screen":
        return plan_after_screen(manifest, graded)
    if phase == "reroll":
        for g in manifest["reused"]:
            if g["status"] != "update" or g["loop_num_passes"] != 1 or group_digest(manifest, g) != g["group"]:
                raise ValueError("Invalid reused one-pass group")
        graded = manifest["reused"] + graded
        if len({g["id"] for g in graded}) != len(graded):
            raise ValueError("Duplicate task in final update")
    result = {k: manifest[k] for k in ("release", "policy", "step")}
    if phase == "reroll":
        result["screened_by_status"] = manifest["screened_by_status"]
    return {**result, "phase": "graded", "groups": graded, "by_depth": depth_summary(graded)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("round", "receipts", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=8)
    parser.add_argument("--actor-rows", type=Path, help="Write deeper rollout requests after screening")
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.round, args.receipts, args.output, args.actor_rows) if p]
    if len(set(paths)) != len(paths):
        raise ValueError("Grading inputs and outputs need distinct paths")
    diagnostics = GradingDiagnostics(args.round, args.receipts)
    if diagnostics.path in paths:
        raise ValueError("The grading journal must be separate from round inputs and outputs")
    try:
        manifest = json.loads(args.round.read_bytes())
        if args.actor_rows and manifest.get("phase") != "screen":
            raise ValueError("Only screening produces further rollout requests")
        _, rows = catalog(manifest["release"])
        result = grade_phase(
            manifest,
            rows,
            lines(args.receipts),
            args.workers,
            round_folder=args.round.resolve().parent,
            diagnostics=diagnostics,
        )
        if args.actor_rows:
            atomic(args.actor_rows, b"".join(canonical(r) + b"\n" for r in actor_rows(result, rows)))
        atomic(args.output, canonical(result))
    except Exception as exc:
        diagnostics.record("grader_failed", error=f"{type(exc).__name__}: {str(exc)[:300]}", exception=exc)
        raise


if __name__ == "__main__":
    main()
