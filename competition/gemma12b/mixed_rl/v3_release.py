"""Build the immutable Support, Research, and App training catalog v3.0."""

import argparse
import fcntl
import json
import sys

from competition.gemma12b.mixed_rl import pool
from competition.gemma12b.mixed_rl.routing import RouteLabels
from competition.gemma12b.mixed_rl.routing_scores import RoutingScores, materialize
from competition.gemma12b.mixed_rl.v2_release import report_counts

VERSION = "v3.0"
V2_RELEASE = "8083d2942c3453bdfbdcf59717dd792ff72a20977b227de1bd8e9ef8599c706c"
V3_RELEASE = "c4112b91041ca21f66a366b02352d47d028614522ad3904dbe3444ac1a52973a"


def build():
    _, source_rows = pool.catalog(V2_RELEASE)
    source_metadata = pool.release_path(V2_RELEASE, ".manifest.json").read_bytes()
    source_manifest = json.loads(source_metadata)
    source_labels = RouteLabels.load(source_rows, release=V2_RELEASE)
    source_scores = RoutingScores.load(V2_RELEASE, source_rows, source_labels)
    rows = [row for row in source_rows if row["domain"] in pool.AGENT_DOMAINS]
    levels = {row["id"]: source_labels.levels[row["id"]] for row in rows}
    labels = RouteLabels.from_levels(rows, levels)
    payload = b"".join(pool.canonical(row) + b"\n" for row in sorted(rows, key=lambda row: row["id"]))
    if pool.digest(payload) != V3_RELEASE:
        raise ValueError("The selected rows differ from the pinned v3.0 release")
    scores = RoutingScores.from_rows(V3_RELEASE, rows, labels)
    if scores.scores != {uid: source_scores.scores[uid] for uid in levels} or (
        scores.excluded != source_scores.excluded.intersection(levels)
    ):
        raise ValueError("Retained tasks must keep their original routing scores and eligibility")

    evidence = (*pool.AGENT_DOMAINS, "e4b_research_v2_screen", "native_prescreen", "telecom_remainder_prescreen")
    manifest = pool.publish(
        rows,
        {key: source_manifest["source_digests"][key] for key in evidence},
        source_manifest["panels"],
        source_manifest["panel_sha256"],
        source_manifest["excluded_global_overlap"],
        levels=levels,
        activate=False,
        derivation={
            "dataset_version": VERSION,
            "source_release": V2_RELEASE,
            "source_manifest_sha256": pool.digest(source_metadata),
            "source_routing_scores_sha256": source_scores.sha256,
        },
    )
    published_scores = materialize(manifest["release"])
    if published_scores["sha256"] != scores.sha256:
        raise ValueError("The published v3.0 routing scores differ from the verified scores")
    counts = report_counts(rows, labels, scores)
    record = {
        "version": VERSION,
        "release": manifest["release"],
        "source_release": V2_RELEASE,
        "routing_scores_sha256": scores.sha256,
        "domains": counts,
        "totals": {
            mode: sum(count[mode]["total"] for count in counts.values()) for mode in ("exclude_off", "exclude_on")
        },
    }
    path = pool.BASE / f"rl-pool-{VERSION}.json"
    data = pool.canonical(record)
    with (pool.BASE / ".catalog.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError("Cannot redefine the recorded v3.0 release")
        else:
            pool.atomic(path, data)
    return record


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    sys.stdout.write(json.dumps(build(), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
