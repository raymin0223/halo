"""Depth allocation, public outcome thresholds and actor/controller isolation."""

import json
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from competition.gemma12b.mixed_rl import oprd100, pool
from competition.gemma12b.mixed_rl.pool import DOMAINS, actor_rows, draw, group_digest, rollout_seeds, verify_group
from competition.gemma12b.mixed_rl.rewards import grade_phase
from competition.gemma12b.mixed_rl.routing import (
    DORY_ROUTING,
    DORY_ROUTING_02,
    LEVELS,
    RANDOM_DEPTH_ROUTING,
    SCREEN_VERSION,
    RouteLabels,
    assign_depths,
    measurement_level,
    quotas,
)
from competition.gemma12b.mixed_rl.routing_scores import MODEL, MODEL_REVISION, RoutingScores


def test_agent_only_no_swe_draw_rotates_32_groups():
    domains = pool.AGENT_DOMAINS
    rows = [{"id": f"{domain}-{i}", "domain": domain} for domain in domains for i in range(11)]
    levels = RouteLabels.from_levels(rows, {row["id"]: "medium" for row in rows})
    total = Counter()
    for step in range(3):
        manifest = draw(
            "release", rows, "policy", step, each=8, no_swe=True, difficulty=levels,
            depth_counts={"1": 12, "2": 20, "3": 0},
        )
        groups = manifest["groups"]
        counts = Counter(group["domain"] for group in groups)
        assert counts == manifest["domain_counts"]
        assert sorted(counts.values()) == [10, 11, 11]
        assert set(counts) == set(domains)
        assert len({group["id"] for group in groups}) == 32
        assert Counter(group["loop_num_passes"] for group in groups) == {1: 12, 2: 20}
        total.update(counts)
    assert total == dict.fromkeys(domains, 32)


def test_random_depth_draw_ignores_labels_and_scores_and_preserves_the_screen_filter():
    rows = [{"id": f"{domain}-{i}", "domain": domain} for domain in pool.NON_SWE_DOMAINS for i in range(9)]
    blocked = {f"{domain}-0" for domain in pool.NON_SWE_DOMAINS}
    scores = {row["id"]: i / len(rows) for i, row in enumerate(rows)}

    def sample(level, raw_scores, *, step=0, seed=42):
        labels = RouteLabels.from_levels(rows, dict.fromkeys(scores, level))
        sheet = SimpleNamespace(scores=raw_scores, excluded=blocked, sha256=pool.digest(pool.canonical(raw_scores)))
        manifest = draw(
            "release",
            rows,
            "policy",
            step,
            seed=seed,
            each=8,
            no_swe=True,
            difficulty=labels,
            routing_scores=sheet,
            exclude_zero_of_eight=True,
            depth_counts={"1": 16, "2": 16, "3": 0},
            random_depth_routing=True,
        )
        assert manifest["routing"]["strategy"] == RANDOM_DEPTH_ROUTING
        assert manifest["routing"]["scores_sha256"] == sheet.sha256
        for group in manifest["groups"]:
            assert "q" not in group and "routing_score" not in group
            verify_group(manifest, group)
        return {g["id"]: g["loop_num_passes"] for g in manifest["groups"]}

    baseline = sample("easy", scores)
    assert set(baseline) == scores.keys() - blocked
    assert Counter(baseline.values()) == {1: 16, 2: 16}
    assert sample("hard", {key: 1 - value for key, value in scores.items()}) == baseline
    assert sample("easy", scores, step=1) != baseline
    assert sample("easy", scores, seed=43) != baseline


def test_depth_difficulty_weight_preserves_noise_and_owns_resumed_draw():
    rows = [{"id": f"{domain}-{i}", "domain": domain} for domain in pool.NON_SWE_DOMAINS for i in range(9)]
    scores = {row["id"]: i / len(rows) for i, row in enumerate(rows)}
    options = {
        "each": 8,
        "no_swe": True,
        "difficulty": RouteLabels.from_levels(rows, dict.fromkeys(scores, "medium")),
        "routing_scores": SimpleNamespace(scores=scores, sha256=pool.digest(pool.canonical(scores))),
        "depth_counts": {"1": 12, "2": 20, "3": 0},
    }
    args = ("release", rows, "policy", 4)
    default = draw(*args, **options)
    assert draw(*args, **options, depth_difficulty_weight=0.3) == default
    experiment = draw(*args, **options, depth_difficulty_weight=0.2)
    assert default["routing"]["strategy"] == DORY_ROUTING
    assert experiment["routing"]["strategy"] == DORY_ROUTING_02
    assert {g["id"] for g in default["groups"]} == {g["id"] for g in experiment["groups"]}
    ranked = sorted(experiment["groups"], key=lambda group: (group["routing_score"], group["id"]))
    assert [g["loop_num_passes"] for g in ranked] == [2] * 20 + [1] * 12
    for group in ranked:
        fingerprint = pool.digest(pool.canonical([42, 4, group["id"], DORY_ROUTING]))
        noise = int(fingerprint[:13], 16) / 16**13
        assert group["routing_score"] == 0.2 * group["q"] + 0.7 * noise
        verify_group(experiment, group)
    assert draw(*args, **options, previous_routing=experiment["routing"]) == experiment
    with pytest.raises(ValueError, match="different depth routing strategy"):
        draw(*args, **options, previous_routing=experiment["routing"], depth_difficulty_weight=0.3)
    with pytest.raises(ValueError, match="mixed-depth scored draw"):
        draw(*args, **options, random_depth_routing=True, depth_difficulty_weight=0.2)


def test_score_sheet_uses_native_rewards_and_respects_measured_denominators():
    def measurement(rewards):
        native = {str(seed): reward for seed, reward in enumerate(rewards, 42)}
        correct = {seed: reward == 1 for seed, reward in native.items()}
        return {
            "difficulty_measurement": {
                "model": MODEL,
                "revision": MODEL_REVISION,
                "attempts": len(native),
                "successes": sum(correct.values()),
                "correct_by_seed": correct,
                "reward_by_seed": native,
                "screen_report": "test-screen",
            }
        }

    rows = [
        {"id": "fractional", "domain": "app", "source": "tasksync", "metadata": measurement([0.2] + [0] * 7)},
        {"id": "exact", "domain": "app", "source": "tasksync", "metadata": measurement([0.2] * 5 + [0] * 3)},
        {"id": "above", "domain": "app", "source": "tasksync", "metadata": measurement([0.25] * 8)},
        {"id": "incomplete", "domain": "app", "source": "tasksync", "metadata": measurement([0.1])},
        {"id": "zero", "domain": "app", "source": "tasksync", "metadata": measurement([0] * 8)},
        {"id": "partial", "domain": "app", "source": "awm", "metadata": measurement([0])},
        {"id": "gym-low", "domain": "software", "source": "swe_gym"},
        {"id": "gym-three", "domain": "software", "source": "swe_gym"},
        {"id": "gym-four", "domain": "software", "source": "swe_gym"},
        {"id": "smith", "domain": "software", "source": "swe_smith"},
    ]
    labels = RouteLabels.from_levels(rows, dict.fromkeys((row["id"] for row in rows), "hard"))
    gym = {
        "gym-low": {"attempts": 8, "successes": 2, "same_required_test_list": True},
        "gym-three": {"attempts": 8, "successes": 3, "same_required_test_list": True},
        "gym-four": {"attempts": 8, "successes": 4, "same_required_test_list": True},
    }
    score_sheet = RoutingScores.from_rows("test-release", rows, labels, gym_measurements=gym)
    assert score_sheet.excluded == {"zero", "gym-low"}
    assert score_sheet.tasksync_below_one == {"zero", "fractional"}
    assert score_sheet.scores == {
        "fractional": 0.025,
        "exact": 0.125,
        "above": 0.25,
        "incomplete": 0.125,
        "zero": 0,
        "partial": 0.125,
        "gym-low": 0.25,
        "gym-three": 0.375,
        "gym-four": 0.5,
        "smith": 0.125,
    }


def test_support_rescreen_routes_by_valid_grades_and_filters_all_zero():
    rows = []
    for uid, successes in (("mixed", 3), ("zero", 0)):
        rows.append(
            {
                "id": uid,
                "source": "areal-tau2",
                "domain": "support",
                "metadata": {
                    "difficulty_measurement": {
                        "model": MODEL,
                        "revision": MODEL_REVISION,
                        "attempts": 6,
                        "successes": successes,
                        "correct_by_seed": {str(seed): seed < 42 + successes for seed in range(42, 48)},
                        "skipped_by_seed": {"48": "customer_length_limit", "49": "context_window_exceeded"},
                        "customer_output_tokens": 32_768,
                        "screen_report": "test-screen",
                    }
                },
            }
        )
    labels = RouteLabels.from_levels(rows, {"mixed": "medium", "zero": "hard"})
    scores = RoutingScores.from_rows("test-release", rows, labels)
    assert scores.scores == {"mixed": 0.5, "zero": 0.0}
    assert scores.excluded == {"zero"}


def test_replacing_research_keeps_in_progress_draw_on_recorded_release(tmp_path, monkeypatch):
    monkeypatch.setattr(pool, "BASE", tmp_path)
    monkeypatch.setattr(pool, "frozen_panel", lambda: (pool.Panel([]), {}, "test-panel"))
    monkeypatch.setattr(oprd100, "policy_revision", lambda _: "test-policy")
    original = [
        {"id": f"{domain}-{i}", "domain": domain, "source": domain, "prompt": f"Original task {i}"}
        for domain in DOMAINS
        for i in range(4)
    ]
    prior = pool.publish(original, {}, {}, "test-panel", [], levels={r["id"]: "medium" for r in original})
    state = SimpleNamespace(update=0, student="test-student", next_round=0, records={})
    run_dir = tmp_path / "run"
    oprd100.draw_next(state, run_dir)
    saved_draw = run_dir / "rounds/round-0/round.json"
    original_draw = saved_draw.read_bytes()
    replacements = [
        {
            "id": f"candidate-{i}",
            "domain": "research",
            "source": "fixture",
            "prompt": f"Replacement task {i}",
            "metadata": {
                "difficulty_measurement": {"model": "google/gemma-4-E4B-it", "successes": i + 1, "attempts": 6}
            },
        }
        for i in range(4)
    ]
    selected = tmp_path / "selected.jsonl"
    selected.write_bytes(b"".join(pool.canonical(row) + b"\n" for row in replacements))
    active = pool.replace_research(selected)
    assert active["release"] != prior["release"]
    assert pool.replace_research(selected) == active

    oprd100.draw_next(state, run_dir)
    assert saved_draw.read_bytes() == original_draw
    state.records[0] = {"manifest_sha256": pool.digest(original_draw)}
    state.next_round = 1
    oprd100.draw_next(state, run_dir)
    next_draw = json.loads((run_dir / "rounds/round-1/round.json").read_bytes())
    assert next_draw["release"] == active["release"]
    assert {g["id"]: g["difficulty"] for g in next_draw["groups"] if g["domain"] == "research"} == {
        "candidate-0": "hard",
        "candidate-1": "hard",
        "candidate-2": "medium",
        "candidate-3": "easy",
    }
    _, new_rows = pool.catalog()
    _, old_rows = pool.catalog(prior["release"])
    assert [r for r in new_rows if r["domain"] != "research"] == [r for r in old_rows if r["domain"] != "research"]


class RoutingTests(unittest.TestCase):
    def test_measurements(self):
        for wins, expected in enumerate(["hard", "hard", "medium", "medium", "easy", "easy"]):
            self.assertEqual(measurement_level({"attempts": 5, "successes": wins}), expected)
        for wins, expected in ((1, "hard"), (2, "easy")):
            self.assertEqual(
                measurement_level({"graded_retained_patches": 3, "retained_patches": 9, "successes": wins}),
                expected,
            )
        for record in [
            {"successes": 0, "attempts": 0},
            {"successes": 2, "attempts": 1},
            {"successes": 1, "attempts": True},
            {"successes": 1, "attempts": 2, "graded_retained_patches": 3},
        ]:
            with self.assertRaises(ValueError):
                measurement_level(record)

    def test_complete_levels(self):
        rows = [{"id": "x"}]
        for mapping in ({}, {"x": "unknown"}, {"x": "easy", "y": "medium"}):
            with self.assertRaises(ValueError):
                RouteLabels.from_levels(rows, mapping)

    def test_fixed_slots_before_generation(self):
        rows = [{"id": f"{d}_{i}", "domain": d, "prompt": "task"} for d in DOMAINS for i in range(4)]
        levels = RouteLabels.from_levels(rows, {r["id"]: tuple(LEVELS)[i % 3] for i, r in enumerate(rows)})
        m = draw("r", rows, "p", 7, difficulty=levels)
        self.assertEqual(m, draw("r", rows[::-1], "p", 7, difficulty=levels))
        self.assertEqual(
            pool.digest(pool.canonical(m)), "cb885d7176214f2e55d448b43d4bafd381830766f5d1559e97b7746fe65dc220"
        )
        groups = m["groups"]
        self.assertEqual(Counter(g["loop_num_passes"] for g in groups), {1: 12, 2: 2, 3: 2})
        self.assertEqual(sum(len(g["rollouts"]) for g in groups), 128)
        for g in groups:
            verify_group(m, g)
            for h in groups:
                if h["loop_num_passes"] < g["loop_num_passes"]:
                    self.assertLessEqual(LEVELS[h["difficulty"]], LEVELS[g["difficulty"]])
        by_step = set()
        for step in range(10):
            tied = [dict(g, difficulty="hard") for g in groups]
            assign_depths(tied, {**m, "step": step})
            by_step.add(tuple(sorted(g["id"] for g in tied if g["loop_num_passes"] == 3)))
        self.assertGreater(len(by_step), 1)
        receipts = [
            {
                **{k: m[k] for k in ("release", "policy", "step")},
                **{k: g[k] for k in ("group", "id", "loop_num_passes")},
                **r,
                "evidence": {"report": {}, "bit": int(r["index"] == 0 and g["loop_num_passes"] != 3)},
            }
            for g in groups
            for r in g["rollouts"]
        ]
        with patch("competition.gemma12b.mixed_rl.rewards.score", side_effect=lambda _, e: (e["bit"], e["bit"])):
            result = grade_phase(m, rows, receipts)
        self.assertEqual(result["phase"], "graded")
        self.assertEqual(result["by_depth"]["3"]["uniform_reward"], 2)
        self.assertEqual(sum(s["update"] for s in result["by_depth"].values()), 14)

    def test_five_domain_draw_rotates_extra_group(self):
        rotation = ("software", "support", "research", "app", "math_science")
        rows = [{"id": f"{domain}_{i}", "domain": domain} for domain in rotation for i in range(6)]
        levels = RouteLabels.from_levels(rows, {r["id"]: tuple(LEVELS)[i % 3] for i, r in enumerate(rows)})
        total = Counter()
        for step, extra in enumerate(rotation):
            with self.subTest(step=step):
                m = draw("r", rows, "p", step, difficulty=levels)
                self.assertEqual(m, draw("r", rows[::-1], "p", step, difficulty=levels))
                groups = m["groups"]
                counts = Counter(g["domain"] for g in groups)
                self.assertEqual(counts, {domain: 4 if domain == extra else 3 for domain in rotation})
                self.assertEqual(m["domain_counts"], counts)
                self.assertEqual(len({g["id"] for g in groups}), 16)
                self.assertTrue(all(len(g["rollouts"]) == 8 for g in groups))
                self.assertEqual(Counter(g["loop_num_passes"] for g in groups), {1: 10, 2: 3, 3: 3})
                for g in groups:
                    verify_group(m, g)
                with self.assertRaises(ValueError):
                    verify_group({**m, "domain_counts": {}}, groups[0])
                total.update(counts)
        self.assertEqual(total, dict.fromkeys(rotation, 16))
        self.assertEqual(draw("r", rows, "p", 5, difficulty=levels)["domain_counts"][rotation[0]], 4)
        prior = draw("r", rows, "p", 5, difficulty=levels, previous_routing={})
        self.assertNotIn("depth_counts", prior["routing"])
        self.assertEqual(Counter(g["loop_num_passes"] for g in prior["groups"]), {1: 12, 2: 2, 3: 2})

    def test_32_group_draw_rotates_two_slots_and_scales_depth_counts(self):
        rotation = (*DOMAINS, "math_science")
        rows = [{"id": f"{domain}_{i}", "domain": domain} for domain in rotation for i in range(8)]
        levels = RouteLabels.from_levels(rows, {r["id"]: tuple(LEVELS)[i % 3] for i, r in enumerate(rows)})
        total = Counter()
        for step in range(5):
            with self.subTest(step=step):
                m = draw("r", rows, "p", step, each=8, difficulty=levels)
                groups = m["groups"]
                extras = {rotation[(2 * step + i) % 5] for i in range(2)}
                self.assertEqual(m["domain_counts"], {domain: 6 + (domain in extras) for domain in rotation})
                self.assertEqual(Counter(g["domain"] for g in groups), m["domain_counts"])
                self.assertEqual(len({g["id"] for g in groups}), 32)
                self.assertEqual(sum(len(g["rollouts"]) for g in groups), 256)
                self.assertEqual(Counter(g["loop_num_passes"] for g in groups), {1: 20, 2: 6, 3: 6})
                self.assertEqual(
                    sorted(LEVELS[g["difficulty"]] for g in groups if g["loop_num_passes"] == 3),
                    sorted(LEVELS[g["difficulty"]] for g in groups)[-6:],
                )
                for g in groups:
                    verify_group(m, g)
                total.update(m["domain_counts"])
        self.assertEqual(total, dict.fromkeys(rotation, 32))
        prior = draw(
            "r", rows, "p", 5, each=8, difficulty=levels, previous_routing={"depth_counts": {"1": 24, "2": 4, "3": 4}}
        )
        self.assertEqual(Counter(g["loop_num_passes"] for g in prior["groups"]), {1: 24, 2: 4, 3: 4})

    def test_dory_midpoints_rank_the_filtered_round_and_bind_group_identity(self):
        domains = (*DOMAINS, "math_science")
        rows = [{"id": f"{domain}-{i}", "domain": domain} for domain in domains for i in range(7)]
        levels = RouteLabels.from_levels(rows, {r["id"]: "hard" for r in rows})
        raw = {r["id"]: (i % 3) / 8 for i, r in enumerate(rows)}
        seed_draw = draw("r", rows, "p", 0, each=8, difficulty=levels)
        blocked = next(g["id"] for g in seed_draw["groups"] if g["domain"] == "research")
        score_sheet = SimpleNamespace(scores=raw, excluded={blocked}, sha256="score-sheet")
        full = draw("r", rows, "p", 0, each=8, difficulty=levels, routing_scores=score_sheet)
        filtered = draw(
            "r", rows, "p", 0, each=8, difficulty=levels, routing_scores=score_sheet, exclude_zero_of_eight=True
        )
        assert full["routing"]["exclude_zero_of_eight"] is False
        assert filtered["routing"]["exclude_zero_of_eight"] is True
        assert blocked in {g["id"] for g in full["groups"]}
        assert blocked not in {g["id"] for g in filtered["groups"]}
        assert filtered["domain_counts"] == full["domain_counts"]
        ranked = sorted(filtered["groups"], key=lambda g: (g["routing_score"], g["id"]))
        assert [g["loop_num_passes"] for g in ranked] == [3] * 6 + [2] * 6 + [1] * 20
        observed = [raw[g["id"]] for g in ranked]
        for group in ranked:
            value = raw[group["id"]]
            assert group["q"] == (sum(p < value for p in observed) + 0.5 * observed.count(value)) / 32
            assert 0.3 * group["q"] <= group["routing_score"] < 0.3 * group["q"] + 0.7
            verify_group(filtered, group)
        with self.assertRaises(ValueError):
            verify_group(filtered, {**ranked[0], "q": 0.0})

    def test_legacy_post_screen_on_policy_routing(self):
        rows = [{"id": f"{d}_{i}", "domain": d, "prompt": "statement"} for d in DOMAINS for i in range(4)]
        levels = RouteLabels.from_levels(rows, {r["id"]: tuple(LEVELS)[i % 3] for i, r in enumerate(rows)})
        m = draw("r", rows, "p", 7, difficulty=levels)
        self.assertEqual(m, draw("r", rows[::-1], "p", 7, difficulty=levels))
        m["routing"]["version"] = SCREEN_VERSION
        m["phase"] = "screen"
        for g in m["groups"]:
            g["loop_num_passes"] = 1
            g["group"] = group_digest(m, g)
            g["rollouts"] = rollout_seeds(g["group"], m["generations"])
        self.assertEqual(Counter(g["domain"] for g in m["groups"]), dict.fromkeys(DOMAINS, 4))
        self.assertTrue(all(r["loop_num_passes"] == 1 and "difficulty" not in r for r in actor_rows(m, rows)))

        def receipts(manifest, mixed_ids):
            for g in manifest["groups"]:
                for rollout in g["rollouts"]:
                    bit = int(g["id"] in mixed_ids and rollout["index"] == 0)
                    yield {
                        **{k: manifest[k] for k in ("release", "policy", "step")},
                        **{k: g[k] for k in ("group", "id", "loop_num_passes")},
                        **rollout,
                        "evidence": {"report": {}, "bit": bit},
                    }

        def grade(manifest, mixed_ids):
            with patch("competition.gemma12b.mixed_rl.rewards.score", side_effect=lambda _, e: (e["bit"], e["bit"])):
                return grade_phase(manifest, rows, receipts(manifest, mixed_ids))

        for count in range(17):
            ids = {g["id"] for g in m["groups"][:count]}
            plan = grade(m, ids)
            self.assertEqual(plan["screened_by_status"]["update"], count)
            depths = plan["reused"] + plan["groups"]
            self.assertEqual({g["id"] for g in depths}, ids)
            self.assertEqual(Counter(g["loop_num_passes"] for g in depths), Counter(quotas(7, count)))
            self.assertTrue(all(x["loop_num_passes"] > 1 for x in actor_rows(plan, rows)))
            for g in plan["groups"]:
                verify_group(plan, g)
                self.assertNotEqual(g["group"], g["screen_group"])
                for h in depths:
                    if h["loop_num_passes"] < g["loop_num_passes"]:
                        self.assertLessEqual(LEVELS[h["difficulty"]], LEVELS[g["difficulty"]])
            final = grade(plan, set())
            self.assertEqual(final["by_depth"]["1"]["update"], len(plan["reused"]))
            self.assertTrue(all(g["status"] == "uniform_reward" for g in final["groups"] if g["loop_num_passes"] > 1))
            final = grade(plan, ids)
            self.assertEqual(sum(d["update"] for d in final["by_depth"].values()), count)
            if plan["groups"]:
                with self.assertRaises(ValueError):
                    grade_phase(plan, rows, receipts(m, ids))
        self.assertEqual(quotas(0, 10), {1: 6, 2: 2, 3: 2})
        self.assertEqual(quotas(0, 16), {1: 10, 2: 3, 3: 3})
