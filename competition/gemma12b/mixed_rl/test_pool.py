"""Regression checks for mixed sampling, leakage gates and training group admission."""

import copy
import unittest
from unittest.mock import patch

from competition.gemma12b.mixed_rl.length_reward import output_length_penalty
from competition.gemma12b.mixed_rl.pool import DOMAINS, Panel, draw
from competition.gemma12b.mixed_rl.rewards import adjudicate, depth_summary, score
from competition.gemma12b.mixed_rl.routing import RouteLabels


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
