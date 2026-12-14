"""Materialize and verify per-task scores for the E4B rollout curriculum."""

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from types import MappingProxyType

from competition.gemma12b.mixed_rl.length_reward import MAX_OUTPUT_TOKENS
from competition.gemma12b.mixed_rl.pool import BASE, atomic, canonical, digest, release_path

TIER_SCORES = {"hard": 0.125, "medium": 0.5, "easy": 0.8125}
MODEL = "google/gemma-4-E4B-it"
MODEL_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
SEEDS = frozenset(range(42, 50))
SEED_KEYS = frozenset(map(str, SEEDS))
MIN_GRADED_SEEDS = 6
SCORE_SCHEMES = {
    1: (".routing-scores.json", 2),
    2: (".routing-scores-v2.json", 3),
}
# The second scheme is still used when a saved draw binds its snapshot hash.
CURRENT_VERSION = 1


def midpoint_quantiles(scores):
    """Rank scores from lowest to highest and give tied scores the same midpoint."""
    counts = Counter(scores.values())
    quantiles = {}
    below = 0
    for score, count in sorted(counts.items()):
        quantiles[score] = (below + count / 2) / len(scores)
        below += count
    return {uid: quantiles[score] for uid, score in scores.items()}


def _count(value):
    if type(value) is not int or not 0 <= value <= len(SEEDS):
        raise ValueError("Expected an integer count between zero and eight")
    return value


def _support_score(screen):
    successes = _count(screen["graded_successes"])
    failures = _count(screen["graded_failures"])
    inconclusive = _count(screen["inconclusive_attempts"])
    seeds = screen["attempted_seeds"]
    if (
        len(seeds) != successes + failures + inconclusive
        or len(set(seeds)) != len(seeds)
        or any(type(seed) is not int or seed not in SEEDS for seed in seeds)
        or screen["possible_successes_out_of_8"] != [successes, len(SEEDS) - failures]
    ):
        raise ValueError("Support screening counts disagree with its seeds or success interval")
    if successes + failures < len(SEEDS):
        return None
    provenance = {
        "kind": "e4b_support",
        "successes": successes,
        "attempts": len(SEEDS),
        "model": MODEL,
        "revision": MODEL_REVISION,
        "customer_output_tokens": 4096,
    }
    return successes / len(SEEDS), successes == 0, provenance


def _e4b_score(measurement, *, tasksync, support=False):
    if (measurement.get("model"), measurement.get("revision")) != (MODEL, MODEL_REVISION):
        return None
    attempts = _count(measurement["attempts"])
    successes = _count(measurement["successes"])
    correct = measurement["correct_by_seed"]
    if (
        correct.keys() - SEED_KEYS
        or len(correct) != attempts
        or any(type(value) is not bool for value in correct.values())
        or sum(correct.values()) != successes
    ):
        raise ValueError("E4B outcome counts disagree with the graded seeds")
    if not support and attempts < len(SEEDS):
        return None
    provenance = {
        "kind": "e4b_binary",
        "successes": successes,
        "attempts": attempts,
        "model": MODEL,
        "revision": MODEL_REVISION,
        "source": measurement.get("screen_report") or measurement["responses"],
    }
    if support:
        skipped = measurement["skipped_by_seed"]
        customer_cap = measurement["customer_output_tokens"]
        if (
            attempts < MIN_GRADED_SEEDS
            or correct.keys() & skipped.keys()
            or correct.keys() | skipped.keys() != SEED_KEYS
            or set(skipped.values()) - {"customer_length_limit", "context_window_exceeded"}
            or customer_cap != MAX_OUTPUT_TOKENS
        ):
            raise ValueError("Support rescreen requires six or more grades and a verified limit for each skipped seed")
        provenance.update(kind="e4b_support", customer_output_tokens=customer_cap, skipped_by_seed=skipped)
    if not tasksync:
        return successes / attempts, successes == 0, provenance
    rewards = measurement["reward_by_seed"]
    if rewards.keys() != SEED_KEYS or any(
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not 0 <= value <= 1
        or correct[seed] != (value == 1)
        for seed, value in rewards.items()
    ):
        raise ValueError("TaskSync requires eight native rewards consistent with the grading records")
    provenance.update(kind="e4b_tasksync_native", reward_by_seed=rewards)
    return math.fsum(rewards.values()) / attempts, all(value == 0 for value in rewards.values()), provenance


def _gym_score(measurement, max_wins):
    attempts = _count(measurement["attempts"])
    successes = _count(measurement["successes"])
    if successes > attempts:
        raise ValueError("SWE-Gym success count exceeds measured attempts")
    if attempts != len(SEEDS) or measurement.get("same_required_test_list") is not True:
        return None
    provenance = {**measurement, "kind": "swe_gym_published"}
    return successes / attempts, successes <= max_wins, provenance


def _task_score(row, tier, gym_measurements, gym_max_wins):
    source = row["source"]
    domain = row["domain"]
    measurement = row.get("metadata", {}).get("difficulty_measurement")
    result = None
    if source == "swe_gym" and row["id"] in gym_measurements:
        result = _gym_score(gym_measurements[row["id"]], gym_max_wins)
    elif domain == "support" and measurement is not None:
        result = _e4b_score(measurement, tasksync=False, support=True)
    elif domain == "support" and "e4b_support_screen" in row:
        result = _support_score(row["e4b_support_screen"])
    elif domain in ("app", "research", "math_science") and measurement is not None:
        result = _e4b_score(measurement, tasksync=source == "tasksync")
    if result is None:
        return TIER_SCORES[tier], False, {"kind": "label_fallback", "level": tier, "source": source}
    return result


def _artifact(release, rows, labels, gym_measurements, version):
    ids = {row["id"] for row in rows}
    if len(ids) != len(rows) or ids != labels.levels.keys():
        raise ValueError("Routing scores require one frozen label for every unique release task")
    _, gym_max_wins = SCORE_SCHEMES[version]
    tasks = {}
    for row in rows:
        uid = row["id"]
        try:
            score, excluded, provenance = _task_score(row, labels.levels[uid], gym_measurements, gym_max_wins)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"Invalid routing score evidence for {uid}: {error}") from error
        tasks[uid] = {"score": score, "excluded": excluded, "provenance": provenance}
    for uid, q in midpoint_quantiles({uid: record["score"] for uid, record in tasks.items()}).items():
        tasks[uid]["q"] = q
    return {"version": version, "release": release, "labels_sha256": labels.sha256, "tasks": tasks}


def _gym_measurements(rows):
    ids = {row["id"] for row in rows if row["source"] == "swe_gym"}
    if not ids:
        return {}
    folder = BASE / "labels"
    data = (folder / "difficulty.jsonl").read_bytes()
    summary = json.loads((folder / "summary.json").read_bytes())
    if digest(data) != summary["rows_sha256"]:
        raise ValueError("Archived Gym score source differs from its published checksum")
    result = {}
    for line in data.splitlines():
        record = json.loads(line)
        uid = record["id"]
        if uid in ids and record["source"] == "swe_gym" and record["origin"] == "published_measurement":
            if uid in result:
                raise ValueError(f"Duplicate archived SWE-Gym score for {uid}")
            result[uid] = record["measurement"]
    return result


@dataclass(frozen=True)
class RoutingScores:
    scores: MappingProxyType
    excluded: frozenset[str]
    sha256: str
    tasksync_below_one: frozenset[str]

    @classmethod
    def from_rows(cls, release, rows, labels, *, gym_measurements=None):
        """Build scores from explicit evidence without reading or writing files."""
        return cls._from_artifact(_artifact(release, rows, labels, gym_measurements or {}, CURRENT_VERSION))

    @classmethod
    def _from_artifact(cls, artifact):
        records = artifact["tasks"]
        return cls(
            MappingProxyType({uid: row["score"] for uid, row in records.items()}),
            frozenset(uid for uid, row in records.items() if row["excluded"]),
            digest(canonical(artifact)),
            # Derive the stricter draw filter without changing the published score sheet.
            frozenset(
                uid
                for uid, row in records.items()
                if row["provenance"]["kind"] == "e4b_tasksync_native"
                and math.fsum(row["provenance"]["reward_by_seed"].values()) < 1
            ),
        )

    @classmethod
    def load(cls, release, rows, labels, *, expected_sha256=None):
        versions = (CURRENT_VERSION,) if expected_sha256 is None else reversed(SCORE_SCHEMES)
        for version in versions:
            suffix, _ = SCORE_SCHEMES[version]
            path = release_path(release, suffix)
            if not path.is_file():
                continue
            data = path.read_bytes()
            if expected_sha256 is not None:
                if digest(data) != expected_sha256:
                    continue
                artifact = json.loads(data)
                if (
                    artifact["version"] != version
                    or artifact["release"] != release
                    or artifact["labels_sha256"] != labels.sha256
                    or artifact["tasks"].keys() != labels.levels.keys()
                    or canonical(artifact) != data
                ):
                    raise ValueError(f"Saved routing score snapshot does not match release {release}")
                return cls._from_artifact(artifact)
            artifact = _artifact(release, rows, labels, _gym_measurements(rows), version)
            if data != canonical(artifact):
                raise ValueError(f"Routing score sidecar does not match the frozen evidence for {release}")
            return cls._from_artifact(artifact)
        if expected_sha256 is not None:
            raise FileNotFoundError(f"Missing saved routing score snapshot {expected_sha256} for {release}")
        raise FileNotFoundError(
            f"Missing routing scores for {release}. Run python -m competition.gemma12b.mixed_rl.routing_scores"
            f" materialize {release}."
        )


def materialize(release):
    from competition.gemma12b.mixed_rl.pool import catalog  # noqa: PLC0415
    from competition.gemma12b.mixed_rl.routing import RouteLabels  # noqa: PLC0415

    release, rows = catalog(release)
    labels = RouteLabels.load(rows, release=release)
    artifact = _artifact(release, rows, labels, _gym_measurements(rows), CURRENT_VERSION)
    suffix, _ = SCORE_SCHEMES[CURRENT_VERSION]
    path = release_path(release, suffix)
    data = canonical(artifact)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to replace a different frozen routing score sidecar at {path}")
    else:
        atomic(path, data)
    scores = RoutingScores._from_artifact(artifact)
    return {
        "release": release,
        "path": str(path),
        "sha256": scores.sha256,
        "tasks": len(rows),
        "excluded": len(scores.excluded),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("materialize").add_argument("release")
    sys.stdout.write(json.dumps(materialize(parser.parse_args().release)) + "\n")
