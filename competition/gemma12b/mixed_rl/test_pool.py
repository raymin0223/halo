"""Regression checks for mixed sampling, leakage gates and training group admission."""

import copy
import unittest
from unittest.mock import patch

from competition.gemma12b.mixed_rl import pool
from competition.gemma12b.mixed_rl.length_reward import output_length_penalty
from competition.gemma12b.mixed_rl.pool import DOMAINS, Panel, draw
from competition.gemma12b.mixed_rl.rewards import adjudicate, depth_summary, score
from competition.gemma12b.mixed_rl.routing import RouteLabels


def test_filter_smith_overlap_preserves_source_release_and_difficulty(tmp_path, monkeypatch):
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    base = tmp_path / "phase" / "mixed-rl"
    monkeypatch.setattr(pool, "ROOT", tmp_path)
    monkeypatch.setattr(pool, "BASE", base)
    base.mkdir(parents=True)
    source = "swe_rl/train.parquet"
    path = tmp_path / "private_record/sources" / source
    path.parent.mkdir(parents=True)
    smith = []
    rows = []
    for index, uid in enumerate(("f2p", "p2p", "inline", "clean")):
        f2p_module = {"f2p": "src.py", "inline": "package/utility.py"}.get(uid, "tests.py")
        f2p = [f"{f2p_module}::test_failure"]
        p2p = ["src.py::test_regression" if uid == "p2p" else "tests.py::test_regression"]
        smith.append(
            {
                "instance_id": uid,
                "repo": "sm/example",
                "problem_statement": uid,
                "patch": "diff --git a/src.py b/src.py\n--- a/src.py\n+++ b/src.py\n@@ -1 +1 @@\n-one\n+two\n",
                "FAIL_TO_PASS": f2p,
                "PASS_TO_PASS": p2p,
            }
        )
        rows.append(
            {
                "id": uid,
                "domain": "software",
                "source": "swe_smith",
                "prompt": uid,
                "env": {"repo": "sm/example", "source_file": source, "source_row": index},
            }
        )
    pq.write_table(pa.Table.from_pylist(smith), path)
    metadata = base.parent / "swe-rl-provisional/metadata.json"
    pool.atomic(
        metadata, pool.canonical({"inputs_sha256": {str(path.relative_to(tmp_path)): pool.digest(path.read_bytes())}})
    )
    rows.extend({"id": f"gym{i}", "domain": "software", "source": "swe_gym"} for i in range(3))
    rows.append({"id": "research", "domain": "research", "source": "simscholar_citations"})
    levels = {row["id"]: "hard" if row["id"] == "clean" else "easy" for row in rows}
    original = pool.publish(rows, {}, {}, "panel", [], levels=levels)
    key = original["release"]
    files = [
        base / "catalog.json",
        *(pool.release_path(key, suffix) for suffix in (".jsonl", ".labels.json", ".manifest.json")),
    ]
    before = {file: file.read_bytes() for file in files}

    filtered = pool.filter_smith_overlap(key)
    assert filtered["release"] != key
    assert filtered["derivation"] == {
        "source_release": key,
        "excluded_smith_test_path_overlap": {
            "f2p": {"FAIL_TO_PASS": ["src.py"]},
            "p2p": {"PASS_TO_PASS": ["src.py"]},
        },
        "excluded_smith_inline_f2p": {"f2p": ["src.py"], "inline": ["package/utility.py"]},
    }
    _, retained = pool.catalog(filtered["release"])
    assert {row["id"]: row for row in retained} == {
        row["id"]: row for row in rows if row["id"] not in {"f2p", "p2p", "inline"}
    }
    assert RouteLabels.load(retained, release=filtered["release"]).levels == {
        row["id"]: levels[row["id"]] for row in retained
    }
    assert pool.filter_smith_overlap(key) == filtered
    assert before == {file: file.read_bytes() for file in files}


def test_patch_paths_include_old_and_new_paths_in_rename():
    patch = "diff --git a/old.py b/new.py\nsimilarity index 100%\nrename from old.py\nrename to new.py\n"
    assert pool.patch_paths(patch) == {"old.py", "new.py"}


def test_smith_inline_f2p_paths_follows_upstream_test_file_convention():
    raw = {
        "FAIL_TO_PASS": '["src/code.py::test_example","src/code.py::test_second",'
        '"src/Test_code.py::test_example","src/code_test.py::test_example",'
        '"src/tests/code.py::test_example","test/code.py::test_example","specs/code.py::test_example",'
        '"src/untagged.py","docs/example.rst::test_example"]'
    }
    assert pool.smith_inline_f2p_paths(raw) == {"src/code.py"}


class SamplingTests(unittest.TestCase):
    def test_balanced_reproducible(self):
        rows = [{"id": f"{d}{i}", "domain": d} for d in DOMAINS for i in range(8)]
        labels = RouteLabels.from_levels(rows, {r["id"]: "medium" for r in rows})
        first = draw("release", rows, "policy-1", 0, difficulty=labels)
        self.assertEqual(first, draw("release", list(reversed(rows)), "policy-1", 0, difficulty=labels))
        self.assertEqual(len({g["id"] for g in first["groups"]}), 16)
        self.assertEqual(sum(len(g["rollouts"]) for g in first["groups"]), 128)
        self.assertNotEqual(first, draw("release", rows, "policy-1", 1, difficulty=labels))
        self.assertFalse(any("private" in g or "prompt" in g for g in first["groups"]))

    def test_overlap(self):
        stem = "an original test question with many distinct words to check for embedded evaluation examples"
        panel = Panel([("compare", "test", "foo", stem)])
        self.assertTrue(panel.match("EXTRA " + stem.upper() + " extra"))
        self.assertFalse(panel.match("different question"))

    def test_grade(self):
        rows = [{"id": str(i), "domain": d, "private": {"gold_answer": "A"}} for i, d in enumerate(DOMAINS)]
        labels = RouteLabels.from_levels(rows, {r["id"]: "medium" for r in rows})
        manifest = draw("v", rows, "p", 3, each=1, difficulty=labels)
        group = next(g for g in manifest["groups"] if g["domain"] == "research")
        receipts = [
            dict(
                release="v",
                policy="p",
                step=3,
                id=group["id"],
                group=group["group"],
                loop_num_passes=group["loop_num_passes"],
                **attempt,
                evidence={"final_answer": "A" if attempt["index"] < 2 else "B", "assistant_output_tokens": [120]},
            )
            for attempt in group["rollouts"]
        ]

        def results(entries):
            return next(g for g in adjudicate(manifest, rows, entries) if g["domain"] == "research")

        result = results(receipts)
        self.assertEqual(result["status"], "update")
        self.assertEqual(result["outcomes"][0]["advantage"], 0.75)
        self.assertEqual(results(receipts[:1])["status"], "invalid_group")
        uniform = copy.deepcopy(receipts)
        for r in uniform:
            r["evidence"]["final_answer"] = "A"
        self.assertEqual(results(uniform)["status"], "uniform_reward")
        with self.assertRaises(ValueError):
            results(receipts + receipts[:1])
        with self.assertRaises(ValueError):
            results([dict(receipts[0], policy="stale")])

        wrong_depth = receipts[0]["loop_num_passes"] % 3 + 1
        with self.assertRaisesRegex(ValueError, "depth"):
            results([dict(receipts[0], loop_num_passes=wrong_depth)])
        # Equal task scores remain tied across different generation lengths.
        uniform[0]["evidence"]["assistant_output_tokens"] = [32_768]
        self.assertEqual(results(uniform)["status"], "uniform_reward")
        self.assertEqual(sum(c["selected"] for c in depth_summary(adjudicate(manifest, rows, receipts)).values()), 4)
        missing = copy.deepcopy(receipts)
        del missing[0]["evidence"]["assistant_output_tokens"]
        self.assertEqual(results(missing)["status"], "invalid_group")
        with patch(
            "competition.gemma12b.mixed_rl.research.score",
            side_effect=lambda _, answer, _section_reads: 0.5 if answer == "A" else 0.0,
        ):
            for r in receipts:
                if r["evidence"]["final_answer"] == "A":
                    r["evidence"]["assistant_output_tokens"] = [32_768]
            group_result = results(receipts)
            self.assertEqual(group_result["status"], "update")
            self.assertEqual(group_result["outcomes"][0]["reward"], 0.5)
            self.assertEqual(group_result["outcomes"][0]["advantage"], 0.375)

    def test_native_reward_across_valid_lengths(self):
        self.assertEqual(output_length_penalty([20_000, 20_000]), 0)
        self.assertEqual(output_length_penalty([30_720]), 0)
        self.assertEqual(output_length_penalty([30_720, 30_720, 32_768]), 0)
        for invalid in ([], [True], [32_769], [-1]):
            with self.assertRaises(ValueError):
                output_length_penalty(invalid)
        with patch("competition.gemma12b.mixed_rl.app_reward.grade_app", return_value=0.375):
            self.assertEqual(score({"domain": "app"}, {"assistant_output_tokens": [30_720]}), (0.375, 0.375))
