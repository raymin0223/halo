"""Regression checks for mixed sampling, leakage gates and training group admission."""

import copy
import unittest
from unittest.mock import patch

import pytest

from competition.gemma12b.mixed_rl import pool
from competition.gemma12b.mixed_rl.difficulty import MODEL_REV, RUBRIC, statement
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


def test_filter_gold_timeouts_preserves_source_and_can_activate(tmp_path, monkeypatch):
    monkeypatch.setattr(pool, "BASE", tmp_path)
    timed_out = {
        "id": "slow",
        "domain": "software",
        "source": "swe_smith",
        "env": {"dataset_revision": "revision"},
    }
    survivors = [{**timed_out, "id": f"issue-{i}"} for i in range(4)]
    survivors.append({"id": "other", "domain": "research", "source": "research"})
    rows = [timed_out, *survivors]
    levels = {row["id"]: "medium" for row in rows}
    levels["slow"] = "hard"
    earlier = {"a_prior_filter": ["another-case"]}
    source = pool.publish(
        rows, {"software": "input"}, {"compare": 414}, "panel", ["overlap"], levels=levels, derivation=earlier
    )
    source_key = source["release"]
    artifacts = [pool.release_path(source_key, suffix) for suffix in (".jsonl", ".manifest.json", ".labels.json")]
    before = {path: path.read_bytes() for path in artifacts}
    ledger = tmp_path / "gold-timeouts.json"
    proof = {
        "source": "swe_smith",
        "dataset_revision": "revision",
        "report_sha256": "1" * 64,
        "gold_sha256": "2" * 64,
        "deadline": "source_test",
        "timeout_seconds": 240,
    }

    for invalid_uid, invalid_proof, error in (
        ("other", proof, "does not match"),
        ("unknown", proof, "does not match"),
        ("slow", {**proof, "dataset_revision": "another-revision"}, "does not match"),
        ("slow", {**proof, "gold_sha256": "not-a-digest"}, "Invalid gold timeout proof"),
    ):
        ledger.write_bytes(pool.canonical({"excluded": {invalid_uid: invalid_proof}}))
        with pytest.raises(ValueError, match=error):
            pool.filter_gold_timeouts(source_key, ledger, activate=True)
    assert pool.catalog()[0] == source_key

    ledger.write_bytes(pool.canonical({"excluded": {"slow": proof}}))
    filtered = pool.filter_gold_timeouts(source_key, ledger)
    assert pool.catalog()[0] == source_key
    filtered_key, retained = pool.catalog(filtered["release"])
    assert {row["id"]: row for row in retained} == {row["id"]: row for row in survivors}
    assert RouteLabels.load(retained, release=filtered_key).levels == {
        row["id"]: levels[row["id"]] for row in survivors
    }
    assert filtered["derivation"] == {
        **earlier,
        "gold_timeout_exclusion_source_release": source_key,
        "excluded_swe_gold_timeouts": {"slow": proof},
    }
    for field in ("source_digests", "panels", "panel_sha256", "excluded_global_overlap"):
        assert filtered[field] == source[field]
    assert pool.filter_gold_timeouts(source_key, ledger, activate=True) == filtered
    assert pool.catalog()[0] == filtered_key
    with pytest.raises(ValueError, match="source release must be active"):
        pool.filter_gold_timeouts(source_key, ledger, activate=True)
    assert pool.filter_gold_timeouts(filtered_key, ledger, activate=True) == filtered
    assert before == {path: path.read_bytes() for path in artifacts}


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


def test_replace_research_imports_bound_labels_on_an_inactive_filtered_release(tmp_path, monkeypatch):
    def jsonl(path, rows):
        data = b"".join(pool.canonical(row) + b"\n" for row in rows)
        pool.atomic(path, data)
        return pool.digest(data)

    base = tmp_path / "catalog"
    base.mkdir()
    monkeypatch.setattr(pool, "BASE", base)
    monkeypatch.setattr(pool, "frozen_panel", lambda: (Panel([]), {}, "panel"))
    clean = {"id": "clean", "domain": "software", "source": "swe_smith"}
    removed = {**clean, "id": "removed"}
    active = pool.publish([clean, removed], {}, {}, "panel", [], levels={"clean": "easy", "removed": "hard"})
    exclusions = {"excluded_smith_inline_f2p": {"removed": ["src.py"]}}
    parent = pool.publish(
        [clean], {}, {}, "panel", [], levels={"clean": "easy"}, activate=False, derivation=exclusions
    )

    directory = tmp_path / "labels"
    candidates = [
        {
            "id": f"paper-{i}",
            "domain": "research",
            "source": "trillionlabs/SimScholar-RL",
            "source_id": str(i),
            "prompt": f"Which method does paper {i} establish?",
            "metadata": {"reward_mode": "extractive_qa"},
            "private": {"gold_answer": "Method X", "paper_id": "a" * 40},
        }
        for i in range(5)
    ]
    estimates = [
        {
            **{k: row[k] for k in ("id", "domain", "source")},
            "origin": "model_estimate",
            "revision": MODEL_REV,
            "level": "hard" if i == 0 else "medium",
            "key": pool.digest(pool.canonical([MODEL_REV, RUBRIC, statement(row)])),
        }
        for i, row in enumerate(candidates)
    ]
    summary = {
        "model": "google/gemma-4-31B-it",
        "model_revision": MODEL_REV,
        "rubric_sha256": pool.digest(RUBRIC.encode()),
        "candidates_sha256": jsonl(directory / "candidates.jsonl", candidates),
        "rows_sha256": jsonl(directory / "difficulty.jsonl", estimates),
        "task_ids_sha256": pool.digest(pool.canonical(sorted(row["id"] for row in candidates))),
        "rows": len(candidates),
        "total_tasks": len(candidates),
    }
    pool.atomic(directory / "summary.json", pool.canonical(summary))

    selected = tmp_path / "selected.jsonl"
    options = {"labels_directory": directory, "source_release": parent["release"], "activate": False}
    jsonl(selected, [{**candidates[0], "prompt": "Changed statement"}, *candidates[1:4]])
    with pytest.raises(ValueError, match="statement or source identity"):
        pool.replace_research(selected, **options)
    jsonl(selected, [{**candidates[0], "metadata": {}}, *candidates[1:4]])
    with pytest.raises(ValueError, match="Unsupported labeled research reward schema"):
        pool.replace_research(selected, **options)

    jsonl(selected, candidates[:4])
    release = pool.replace_research(selected, **options)
    _, rows = pool.catalog(release["release"])
    assert {row["id"]: row for row in rows} == {row["id"]: row for row in [clean, *candidates[:4]]}
    assert dict(RouteLabels.load(rows, release=release["release"]).levels) == {
        "clean": "easy",
        **{record["id"]: record["level"] for record in estimates[:4]},
    }
    assert release["derivation"] == {
        **exclusions,
        "research_replacement_source_release": parent["release"],
        "research_difficulty_rows_sha256": summary["rows_sha256"],
    }
    assert pool.catalog()[0] == active["release"]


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
        partial = results(missing)
        self.assertEqual(partial["status"], "update")
        self.assertIn("error", partial["outcomes"][0])
        self.assertEqual(partial["outcomes"][1]["advantage"], 1 - 1 / 7)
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
