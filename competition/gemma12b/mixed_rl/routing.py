"""Bind the private difficulty sidecar to catalog tasks and allocate a depth per prompt."""

import json
from dataclasses import dataclass
from types import MappingProxyType

from competition.gemma12b.mixed_rl.pool import BASE, canonical, digest, release_path

LEVELS = {"easy": 1, "medium": 2, "hard": 3}
LEGACY_VERSION = "difficulty-quota-6-2-2-v1"
SCREEN_VERSION = "post-screen-6-2-2-v2"
VERSION = "preassigned-2-deep-2-middle-v3"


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


def assign_depths(groups, manifest):
    """Rank the frozen draw before generation, breaking equal difficulty with the round seed."""

    def rank(group):
        tie = digest(canonical([manifest["seed"], manifest["step"], group["id"]]))
        return -LEVELS[group["difficulty"]], tie

    for i, group in enumerate(sorted(groups, key=rank)):
        group["loop_num_passes"] = 3 if i < 2 else 2 if i < 4 else 1
