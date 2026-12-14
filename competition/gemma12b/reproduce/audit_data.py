"""Verify the v6 training catalog, replay prompt selection, and check Dev v3.0 on CPU."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

from competition.gemma12b import dev_dataset
from competition.gemma12b.agents import app, research, support
from competition.gemma12b.mixed_rl import pool, support_prompt
from competition.gemma12b.mixed_rl.routing import RouteLabels, measurement_level
from competition.gemma12b.mixed_rl.routing_scores import MODEL, MODEL_REVISION, SEEDS, RoutingScores
from competition.gemma12b.mixed_rl.v2_release import report_counts
from competition.gemma12b.mixed_rl.v3_release import V2_RELEASE, V3_RELEASE
from competition.gemma12b.reproduce import dataset

SUPPORT_TASKS_SHA256 = "a8c674429b2429d65d76148146b214c7d7d7af716a8bf0b9988f38b415f679ee"
APP_SPECS_SHA256 = "a5e5030a1f9a44656b0e8563704c720f247ecd20e591378d483c00055999f5d6"


def checked_bytes(path, digest):
    return dataset.checked(path.name, path.read_bytes(), digest)


def load_catalog():
    key, rows = pool.catalog(V3_RELEASE)
    manifest = dataset.TRAIN.with_suffix(".manifest.json")
    meta = json.loads(checked_bytes(pool.release_path(key, ".manifest.json"), dataset.METADATA[manifest]))
    labels = RouteLabels.load(rows, release=key)
    # Rebuild from per-seed outcomes, including fractional TaskSync grades and every skipped Support seed.
    scores = RoutingScores.load(key, rows, labels)
    counts = report_counts(rows, labels, scores)
    report = dataset.RL / "rl-pool-v3.0.json"
    summary = json.loads(checked_bytes(pool.BASE / report.name, dataset.METADATA[report]))
    if (
        Counter(row["source"] for row in rows) != meta["sources"]
        or Counter(row["domain"] for row in rows) != meta["domains"]
        or meta["derivation"]["source_release"] != V2_RELEASE
        or summary["release"] != key
        or summary["source_release"] != V2_RELEASE
        or summary["routing_scores_sha256"] != scores.sha256
        or summary["domains"] != counts
        or summary["totals"] != {"exclude_off": len(rows), "exclude_on": len(rows) - len(scores.excluded)}
    ):
        raise ValueError("The catalog disagrees with its manifest or published counts")
    for row in rows:
        uid = row["id"]
        screen = row["metadata"]["difficulty_measurement"]
        if (
            (screen["model"], screen["revision"]) != (MODEL, MODEL_REVISION)
            or measurement_level(screen) != labels.levels[uid]
            or screen["successes"] == screen["attempts"]
            or (uid in scores.excluded) != (scores.scores[uid] == 0)
        ):
            raise ValueError(f"Screening outcome disagrees with the v3.0 rules for {uid}")
    below_one = {
        row["id"]
        for row in rows
        if row["source"] == "tasksync"
        and math.fsum(row["metadata"]["difficulty_measurement"]["reward_by_seed"].values()) < 1
    }
    if below_one != scores.tasksync_below_one:
        raise ValueError("TaskSync filter disagrees with the eight recorded grades")
    return rows, labels, scores, summary


def screen_counts(rows, labels, scores, *, strict=True):
    outcomes = Counter()
    grades = Counter()
    skipped = Counter()
    levels = Counter()
    zero_excluded = partial_only = below_one = 0
    for row in rows:
        uid = row["id"]
        screen = row["metadata"]["difficulty_measurement"]
        grades[screen["attempts"]] += 1
        outcomes[f"{screen['successes']}/{screen['attempts']}"] += 1
        skipped.update(screen.get("skipped_by_seed", {}).values())
        if uid in scores.excluded:
            zero_excluded += 1
        elif strict and uid in scores.tasksync_below_one:
            below_one += 1
        else:
            levels[labels.levels[uid]] += 1
            partial_only += screen["successes"] == 0
    return {
        "catalog": len(rows),
        "graded_seeds_per_task": grades,
        "successes_over_grades": outcomes,
        "skipped_seeds": skipped,
        "zero_reward_excluded": zero_excluded,
        "additional_tasksync_excluded": below_one,
        "excluded": zero_excluded + below_one,
        "eligible": sum(levels.values()),
        "eligible_on_partial_credit_only": partial_only,
        "eligible_levels": levels,
    }


def draw(rows, labels, scores, step, first_strict_round, policy="audit"):
    manifest = pool.draw(
        V3_RELEASE,
        rows,
        policy,
        step,
        seed=42,
        each=8,
        generations=8,
        difficulty=labels,
        routing_scores=scores,
        exclude_zero_of_eight=True,
        tasksync_min_one_from_round=first_strict_round,
        no_swe=True,
        depth_counts={"1": 12, "2": 20, "3": 0},
        depth_difficulty_weight=0.2,
    )
    groups = manifest["groups"]
    ids = {g["id"] for g in groups}
    if len(ids) != 32 or Counter(g["loop_num_passes"] for g in groups) != {1: 12, 2: 20}:
        raise ValueError(f"Invalid draw at round {step}")
    active = step + 1 >= first_strict_round
    if manifest.get("tasksync_min_one_from_round") != (first_strict_round if active else None):
        raise ValueError(f"Unexpected TaskSync rule at round {step}")
    if ids & scores.excluded or (active and ids & scores.tasksync_below_one):
        raise ValueError(f"Draw contains excluded tasks at round {step}")
    return manifest


def draw_counts(rows, labels, scores, rounds, first_strict_round=1):
    # The policy name affects rollout seeds and group order. Task IDs and depths depend only on the draw.
    slots = []
    for step in range(rounds):
        slots.extend(draw(rows, labels, scores, step, first_strict_round)["groups"])
    task_ids = {r["id"] for r in rows if r["source"] == "tasksync"}
    return {
        "rounds": rounds,
        "tasksync_min_one_from_round": first_strict_round,
        "groups": len(slots),
        "unique_tasks": len({g["id"] for g in slots}),
        "domains": Counter(g["domain"] for g in slots),
        "tasksync_groups": sum(g["id"] in task_ids for g in slots),
        "tasksync_below_one_groups": sum(g["id"] in scores.tasksync_below_one for g in slots),
        "levels_by_pass": {
            depth: Counter(g["difficulty"] for g in slots if g["loop_num_passes"] == depth) for depth in (1, 2)
        },
    }


def verify_history(run, rows, labels, scores, first_strict_round):
    """Compare each saved draw with its expected schedule without changing any training files."""
    folders = sorted((run / "rounds").glob("round-*/round.json"), key=lambda p: int(p.parent.name[6:]))
    if not folders:
        raise ValueError(f"No saved draws at {run}")
    first_applied = first_updated = None
    tasksync = {r["id"] for r in rows if r["source"] == "tasksync"}
    saved_count = completed = weak = count = 0
    skipped = Counter()
    task_sources = {r["id"]: r["source"] for r in rows}
    unique = set()
    for step, path in enumerate(folders):
        raw = path.read_bytes()
        recorded = json.loads(raw)
        if path.parent.name != f"round-{step}" or recorded["step"] != step:
            raise ValueError(f"Missing or out-of-sequence draw at {path}")
        expected = draw(rows, labels, scores, step, first_strict_round, recorded["policy"])
        # A resumed run can contain both the original v5 rounds and new v6 draws.
        original = dict.fromkeys(support_prompt.SUPPORT_DOMAINS, dev_dataset.V3_SUPPORT_PROMPT_VERSION)
        current = dict.fromkeys(support_prompt.SUPPORT_DOMAINS, support_prompt.SUPPORT_ROLE_GUIDANCE_VERSION)
        expected["support_role_guidance"] = original if recorded.get("support_role_guidance") == original else current
        if expected != recorded:
            raise ValueError(f"Draw or filter differs at {path}. Check the selected schedule.")
        actors = b"".join(pool.canonical(row) + b"\n" for row in pool.actor_rows(expected, rows))
        if actors != (path.parent / "actor.jsonl").read_bytes():
            raise ValueError(f"Actor inputs differ at {path}")
        saved_count += 1
        count += sum(g["id"] in tasksync for g in recorded["groups"])
        weak += sum(g["id"] in scores.tasksync_below_one for g in recorded["groups"])
        unique.update(g["id"] for g in recorded["groups"])
        tail = path.parent / "tail-cutoff.json"
        if tail.is_file():
            report = json.loads(tail.read_bytes())
            if report["manifest_sha256"] != pool.digest(raw):
                raise ValueError(f"Cutoff log does not match the draw at {path}")
            episodes = {
                (g["group"], g["id"], d["index"], d["seed"]) for g in recorded["groups"] for d in g["rollouts"]
            }
            for item in report["skipped"]:
                key = item["group"], item["id"], item["index"], item["seed"]
                if key not in episodes or item["source"] != task_sources[item["id"]]:
                    raise ValueError(f"Invalid skipped rollout at {tail}")
                episodes.remove(key)
                category = "tasksync_below_one" if item["id"] in scores.tasksync_below_one else item["source"]
                skipped[category] += 1
        active = "tasksync_min_one_from_round" in recorded
        if active and first_applied is None:
            first_applied = step + 1
        history = run / "checkpoints/history" / f"round-{step}.json"
        if history.is_file():
            record = json.loads(history.read_bytes())
            if record["manifest_sha256"] != pool.digest(raw) or record["round"] != step:
                raise ValueError(f"History mismatch at {history}")
            if record["metrics"]["updated"]:
                completed += 1
                if active and first_updated is None:
                    first_updated = record["next_update"]
    return {
        "saved_rounds": saved_count,
        "completed_updates": completed,
        "unique_drawn_tasks": len(unique),
        "tail_cutoff_episodes": dict(skipped),
        "tail_cutoff_total": sum(skipped.values()),
        "configured_first_strict_round": first_strict_round,
        "first_observed_strict_round": first_applied,
        "first_completed_strict_update": first_updated,
        "tasksync_groups": count,
        "tasksync_below_one_groups": weak,
    }


def support_overlap(rows, panel):
    raw = checked_bytes(support.AREAL / "tau2_rl_train.jsonl", support.RL_SHA)
    areal = {task["id"]: task for task in map(json.loads, raw.splitlines())}
    matches = 0
    dev_hashes = {}
    for domain in sorted({r["domain"] for r in panel}):
        folder = support.UPSTREAM / "data/tau2/domains" / domain
        sierra = {r["id"]: r for r in support.read(folder / "tasks.json")}
        extended = {r["id"]: r for r in support.read(folder / "tasks_full.json")} if domain == "telecom" else {}
        fields, parents, phrases = set(), set(), []
        for row in rows:
            if row["domain"] != "support" or row["subdomain"] != domain:
                continue
            if row["source"] == "areal-tau2":
                task = areal[row["source_id"]]
            else:
                task = (extended if row["source_split"] == "full" else sierra)[row["source_id"]]
                if support.sha(task) != row["private"]["task_sha256"]:
                    raise ValueError("Sierra fixture changed")
            signatures, phrase = support.keys(domain, task)
            fields.update(signatures)
            phrases.append(phrase)
            parents.add(task["id"].partition("[PERSONA:")[0])
        for row in panel:
            if row["domain"] != domain:
                continue
            uid = row["task_id"]
            dev_hashes[row["id"]] = support.sha(sierra[uid])
            signatures, phrase = support.keys(domain, sierra[uid])
            if (
                uid.partition("[PERSONA:")[0] in parents
                or signatures & fields
                or any(support.same_request(phrase, train) for train in phrases)
            ):
                matches += 1
    dataset.checked("Support dev tasks", pool.canonical(dev_hashes), SUPPORT_TASKS_SHA256)
    return matches


def research_overlap(rows, panel, train_papers):
    raw = checked_bytes(research.DATA / "qa/full.jsonl", research.QA_HASH)
    qa = {item["id"]: item for item in map(json.loads, raw.splitlines())}
    items = [qa[r["id"]] for r in panel]
    questions = pool.Panel([("dev", "research", item["id"], item["question"]) for item in items])
    paper_ids, arxiv_ids = set(), set()
    for q in items:
        paper_ids.update([q["seed_paper_id"], *q["gold_paper_ids"], *q["bridge_paper_ids"]])
        arxiv_ids.update([q["seed_arxiv_id"], *q["gold_arxiv_ids"], *q["bridge_arxiv_ids"]])
    train_arxiv = {r["private"].get("arxiv_id") for r in rows if r["source"] == "trillionlabs/SimScholar-RL"}
    for row in rows:
        if row["source"] == "allenai/qasper":
            train_arxiv.update(row["private"]["citation_fixture"]["papers"])
    return {
        "agenthop_question_matches": sum(pool.overlaps_panel(questions, row) for row in rows),
        "agenthop_paper_matches": len(paper_ids & train_papers),
        "agenthop_arxiv_matches": len({uid for uid in arxiv_ids & train_arxiv if uid}),
    }


def app_overlap(rows, panel):
    def trigrams(words):
        return set(zip(words, words[1:], words[2:], strict=False))

    prompts = {app.words(r["prompt"]) for r in rows if r["domain"] == "app"}
    grams = [trigrams(prompt) for prompt in prompts]
    matches = 0
    dev_hashes = {}
    for row in panel:
        spec = (app.STORE / "data/tasks" / row["id"] / "specs.json").read_bytes()
        dev_hashes[row["id"]] = pool.digest(spec)
        words = app.words(json.loads(spec)["instruction"])
        current = trigrams(words)
        if words in prompts or any(
            5 * len(current & other) >= 4 * len(current | other) for other in grams if current and other
        ):
            matches += 1
    dataset.checked("AppWorld dev specifications", pool.canonical(dev_hashes), APP_SPECS_SHA256)
    return matches


def overlap_counts(rows, panels, fixtures):
    sierra = {(r["subdomain"], r["source_id"].partition("[PERSONA:")[0]) for r in rows if r["source"] == "sierra-tau2"}
    parents = {(r["domain"], r["task_id"].partition("[PERSONA:")[0]) for r in panels["support"]}
    scenarios = {r["source_id"].partition("_")[0] for r in rows if r["source"] == "appworld"}
    papers = {
        r["private"][key]
        for r in rows
        if r["domain"] == "research"
        for key in ("paper_id", "seed_paper_id", "target_paper_id")
        if key in r["private"]
    }
    matches = {
        "sierra_parent_matches": len(sierra & parents),
        "appworld_scenario_matches": len(scenarios & {r["group"] for r in panels["app"]}),
        "agenthop_seed_paper_matches": len(papers & {r["group"] for r in panels["research"]}),
    }
    if fixtures:
        matches.update(research_overlap(rows, panels["research"], papers))
        matches["tau2_request_matches"] = support_overlap(rows, panels["support"])
        matches["appworld_instruction_matches"] = app_overlap(rows, panels["app"])
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", action="store_true", help="Include the ordered evaluation IDs")
    parser.add_argument(
        "--fixtures", action="store_true", help="Also compare local upstream task content and evidence"
    )
    parser.add_argument("--rounds", type=int, default=43, help="Number of consecutive draws starting at round zero")
    parser.add_argument("--historical", action="store_true", help="Switch to the stricter filter at round 19")
    parser.add_argument("--run-dir", type=Path, help="Also audit the existing manifests and checkpoint history")
    args = parser.parse_args()
    first_strict_round = 19 if args.historical else 1
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    rows, labels, scores, summary = load_catalog()
    dev, checksum = dev_dataset.load(dev_dataset.V3_NAME)
    if checksum != dev_dataset.V3_SHA256:
        raise ValueError("Dev v3.0 digest changed")
    panels = dev["rows"]
    splits = {"support": "domain", "research": "question_type", "app": "upstream_split"}
    selection = {}
    for domain, field in splits.items():
        ids = [r["id"] for r in panels[domain]]
        selection[domain] = {
            "tasks": len(ids),
            "ids_sha256": pool.digest(pool.canonical(ids)),
            "strata": Counter(r[field] for r in panels[domain]),
        }
        if args.ids:
            selection[domain]["ids"] = ids
    overlaps = overlap_counts(rows, panels, args.fixtures)
    report = {
        "frozen_catalog": summary,
        "tasksync_min_one_from_round": first_strict_round,
        "before_threshold": screen_counts(rows, labels, scores, strict=False),
        "screen_model": MODEL,
        "screen_revision": MODEL_REVISION,
        "screen_seeds": sorted(SEEDS),
        "screen": screen_counts(rows, labels, scores),
        "screens_by_source": {
            src: screen_counts([r for r in rows if r["source"] == src], labels, scores)
            for src in sorted({r["source"] for r in rows})
        },
        "planned_draws": draw_counts(rows, labels, scores, args.rounds, first_strict_round),
        "dev_sha256": checksum,
        "dev": selection,
        "fixtures_checked": args.fixtures,
        "overlaps": overlaps,
    }
    if args.run_dir is not None:
        report["observed_run"] = verify_history(args.run_dir, rows, labels, scores, first_strict_round)
    sys.stdout.write(json.dumps(report, sort_keys=True, indent=2) + "\n")
    return int(any(overlaps.values()))


if __name__ == "__main__":
    sys.exit(main())
