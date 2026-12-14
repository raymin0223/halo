"""Bind the private difficulty sidecar to catalog tasks and allocate a depth per prompt."""

import json
from dataclasses import dataclass
from types import MappingProxyType

from competition.gemma12b.mixed_rl.pool import BASE, canonical, digest, release_path

LEVELS = {"easy": 1, "medium": 2, "hard": 3}
LEGACY_VERSION = "difficulty-quota-6-2-2-v1"
SCREEN_VERSION = "post-screen-6-2-2-v2"
VERSION = "preassigned-2-deep-2-middle-v3"
DORY_ROUTING = "dory-midrank-0.3-v1"
DORY_ROUTING_02 = "dory-midrank-0.2-v1"
DEPTH_DIFFICULTY_ROUTING = {0.3: DORY_ROUTING, 0.2: DORY_ROUTING_02}
FIXED_DEPTH_ROUTING = "fixed-depth"
RANDOM_DEPTH_ROUTING = "seeded-random-v1"


def measurement_level(measurement):
    """Bin exact integer outcomes; ungraded retained patches do not contribute to the denominator."""
    denominators = [measurement[k] for k in ("attempts", "graded_retained_patches") if k in measurement]
    successes = measurement.get("successes")
    if len(denominators) != 1 or type(successes) is not int:
        raise ValueError("Measured difficulty requires integer successes and one graded attempt count")
    attempts = denominators[0]
    if type(attempts) is not int or attempts <= 0 or not 0 <= successes <= attempts:
        raise ValueError("Invalid difficulty success/attempt counts")
    if 3 * successes <= attempts:
        return "hard"
    if 3 * successes >= 2 * attempts:
        return "easy"
    return "medium"


@dataclass(frozen=True)
class RouteLabels:
    levels: MappingProxyType
    sha256: str

    @classmethod
    def from_levels(cls, rows, levels_by_id):
        """Use an explicit, content-addressed curriculum for a complete catalog."""
        ids = {r["id"] for r in rows}
        if len(ids) != len(rows) or levels_by_id.keys() != ids or any(v not in LEVELS for v in levels_by_id.values()):
            raise ValueError("Difficulty mapping must label each catalog task exactly once as easy, medium or hard")
        levels = dict(levels_by_id)
        return cls(MappingProxyType(levels), digest(canonical(levels)))

    @classmethod
    def load(cls, rows, directory=None, *, release=None):
        if release is not None and directory is None:
            snapshot = release_path(release, ".labels.json")
            if snapshot.is_file():
                labels = cls.from_levels(rows, json.loads(snapshot.read_bytes()))
                manifest = json.loads(release_path(release, ".manifest.json").read_bytes())
                if manifest["release"] != release or manifest.get("routing_labels_sha256") != labels.sha256:
                    raise ValueError("Catalog routing labels do not match their release manifest")
                return labels
        from competition.gemma12b.mixed_rl.difficulty import MODEL_REV, RUBRIC, known, statement  # noqa: PLC0415

        directory = directory or BASE / "labels"
        report = json.loads((directory / "summary.json").read_bytes())
        data = (directory / "difficulty.jsonl").read_bytes()
        rows_hash = digest(data)
        ids = {row["id"]: row for row in rows}
        if (
            rows_hash != report["rows_sha256"]
            or len(rows) != len(ids)
            or report["rows"] != len(ids)
            or report["total_tasks"] != len(ids)
            or report["task_ids_sha256"] != digest(canonical(sorted(ids)))
            or report["model_revision"] != MODEL_REV
            or report["rubric_sha256"] != digest(RUBRIC.encode())
        ):
            raise ValueError("Difficulty sidecar checksum, task identity, model revision or completeness mismatch")
        levels = {}
        for line in data.splitlines():
            rec = json.loads(line)
            uid = rec["id"]
            row = ids.get(uid)
            if uid in levels or row is None or (row["domain"], row["source"]) != (rec["domain"], rec["source"]):
                raise ValueError(f"Unexpected or duplicated difficulty identity: {uid}")
            native = known(row)
            if native is not None:
                if any(rec.get(k) != v for k, v in native.items()):
                    raise ValueError(f"Difficulty disagrees with source for {uid}")
                if rec["origin"] == "published_measurement":
                    level = measurement_level(rec["measurement"])
                else:
                    level = rec["level"]
            else:
                if (
                    rec["origin"] != "model_estimate"
                    or rec.get("revision") != MODEL_REV
                    or rec.get("key") != digest(canonical([MODEL_REV, RUBRIC, statement(row)]))
                ):
                    raise ValueError(f"Difficulty estimate does not match current task statement: {uid}")
                level = rec["level"]
            if level not in LEVELS:
                raise ValueError(f"Unknown difficulty level for {uid}: {level}")
            levels[uid] = level
        if levels.keys() != ids.keys():
            raise ValueError("Incomplete difficulty sidecar")
        return cls(MappingProxyType(levels), rows_hash)


def quotas(step, size):
    """Round 3:1:1 to the surviving group count by largest remainder within this step."""
    if step < 0 or size < 0:
        raise ValueError("Invalid routing schedule position")
    weights = {1: 3, 2: 1, 3: 1}
    slots = {d: size * w // 5 for d, w in weights.items()}
    tie_order = (3, 2, 1) if step % 2 == 0 else (2, 3, 1)
    ranked = sorted(tie_order, key=lambda d: size * weights[d] % 5, reverse=True)
    for depth in ranked[: size - sum(slots.values())]:
        slots[depth] += 1
    return slots


def route_survivors(groups, manifest):
    """Assign depths only to admitted screen groups, using their frozen difficulty."""
    slots = quotas(manifest["step"], len(groups))
    ranked = sorted(groups, key=lambda g: (-LEVELS[g["difficulty"]], digest(canonical([g["group"], "tie"]))))
    depths = [d for d in (3, 2, 1) for _ in range(slots[d])]
    return {g["group"]: depth for g, depth in zip(ranked, depths, strict=True)}


def e4b_depth_counts(groups_per_round):
    deep = 3 * groups_per_round // 16
    return {"1": groups_per_round - 2 * deep, "2": deep, "3": deep}


def fixed_depth(counts):
    active = [depth for depth in (1, 2, 3) if counts and counts.get(str(depth))]
    return active[0] if len(active) == 1 else None


def assign_depths(groups, manifest, *, scores=None):
    """Assign the frozen draw to rollout depths using its routing strategy."""
    counts = manifest["routing"].get("depth_counts")
    strategy = manifest["routing"].get("strategy")
    if counts is not None and (
        counts.keys() != {"1", "2", "3"}
        or any(type(count) is not int or count < 0 for count in counts.values())
        or sum(counts.values()) != len(groups)
    ):
        raise ValueError("The depth counts must account for every drawn group")
    if strategy == FIXED_DEPTH_ROUTING:
        depth = fixed_depth(counts)
        if depth is None:
            raise ValueError("Fixed-depth routing requires one occupied depth")
        for group in groups:
            group["loop_num_passes"] = depth
        return

    def rank(group):
        tie = digest(canonical([manifest["seed"], manifest["step"], group["id"]]))
        return -LEVELS[group["difficulty"]], tie

    if strategy == RANDOM_DEPTH_ROUTING:
        if counts is None or fixed_depth(counts) is not None:
            raise ValueError("Random depth routing requires counts for multiple depths")
        seed = [manifest["seed"], manifest["step"], RANDOM_DEPTH_ROUTING]
        ranked = sorted(groups, key=lambda group: digest(canonical([*seed, group["id"]])))
    elif scores is None:
        if strategy in DEPTH_DIFFICULTY_ROUTING.values():
            raise ValueError("Difficulty-weighted depth routing requires the frozen routing scores")
        ranked = sorted(groups, key=rank)
    else:
        from competition.gemma12b.mixed_rl.routing_scores import midpoint_quantiles  # noqa: PLC0415

        difficulty_weight = 0.2 if strategy == DORY_ROUTING_02 else 0.3
        quantiles = midpoint_quantiles({g["id"]: scores[g["id"]] for g in groups})
        for group in groups:
            uid = group["id"]
            seed = digest(canonical([manifest["seed"], manifest["step"], uid, DORY_ROUTING]))
            uniform = int(seed[:13], 16) / 16**13
            group["q"] = quantiles[uid]
            group["routing_score"] = difficulty_weight * group["q"] + 0.7 * uniform
        ranked = sorted(groups, key=lambda g: (g["routing_score"], g["id"]))

    deep, middle = (counts["3"], counts["2"]) if counts is not None else (2, 2)
    for i, group in enumerate(ranked):
        group["loop_num_passes"] = 3 if i < deep else 2 if i < deep + middle else 1
