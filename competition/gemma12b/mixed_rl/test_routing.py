"""Depth allocation, public outcome thresholds and actor/controller isolation."""

import unittest
from collections import Counter

from competition.gemma12b.mixed_rl.pool import DOMAINS, actor_rows, draw, verify_group
from competition.gemma12b.mixed_rl.routing import LEVELS, RouteLabels, measurement_level, quotas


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

    def test_100_round_schedule_and_receipt_binding(self):
        rows = [{"id": f"{d}_{i}", "domain": d, "prompt": "statement"} for d in DOMAINS for i in range(10)]
        levels = RouteLabels.from_levels(rows, {r["id"]: tuple(LEVELS)[i % 3] for i, r in enumerate(rows)})
        total = Counter()
        block = Counter()
        for step in range(100):
            m = draw("r", rows, "p", step, difficulty=levels)
            groups = m["groups"]
            counts = Counter(g["loop_num_passes"] for g in groups)
            self.assertEqual(quotas(step, len(groups)), counts)
            self.assertEqual(Counter(g["domain"] for g in groups), dict.fromkeys(DOMAINS, 4))
            for g in groups:
                verify_group(m, g)
                self.assertEqual(len(g["rollouts"]), 8)
                for other in groups:
                    if g["loop_num_passes"] > other["loop_num_passes"]:
                        self.assertGreaterEqual(LEVELS[g["difficulty"]], LEVELS[other["difficulty"]])
            total.update(counts)
            block.update(counts)
            if step % 5 == 4:
                self.assertEqual(block, {1: 48, 2: 16, 3: 16})
                block.clear()
        self.assertEqual(total, {1: 960, 2: 320, 3: 320})
        self.assertEqual(m, draw("r", rows[::-1], "p", 99, difficulty=levels))
        public = list(actor_rows(m, rows))
        self.assertTrue(all(r["prompt"] == "statement" and "difficulty" not in r for r in public))
        self.assertEqual([r["loop_num_passes"] for r in public], [g["loop_num_passes"] for g in groups])
        with self.assertRaises(ValueError):
            verify_group(m, {**groups[0], "loop_num_passes": groups[0]["loop_num_passes"] % 3 + 1})
