"""Depth allocation, public outcome thresholds and actor/controller isolation."""

import json
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from competition.gemma12b.mixed_rl import oprd100, pool
from competition.gemma12b.mixed_rl.pool import DOMAINS, actor_rows, draw, group_digest, rollout_seeds, verify_group
from competition.gemma12b.mixed_rl.rewards import grade_phase
from competition.gemma12b.mixed_rl.routing import (
    LEVELS,
    SCREEN_VERSION,
    RouteLabels,
    assign_depths,
    measurement_level,
    quotas,
)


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
    state = SimpleNamespace(update=0, student="test-student", next_round=0)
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
