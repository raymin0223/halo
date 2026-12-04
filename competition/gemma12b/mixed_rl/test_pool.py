"""Regression checks for mixed sampling, leakage gates and training group admission."""

import copy
import unittest

from competition.gemma12b.mixed_rl.pool import DOMAINS, Panel, draw
from competition.gemma12b.mixed_rl.rewards import adjudicate


class SamplingTests(unittest.TestCase):
    def test_balanced_reproducible(self):
        rows = [{"id": f"{d}{i}", "domain": d} for d in DOMAINS for i in range(8)]
        first = draw("release", rows, "policy-1", 0)
        self.assertEqual(first, draw("release", list(reversed(rows)), "policy-1", 0))
        self.assertEqual(len({g["id"] for g in first["groups"]}), 16)
        self.assertEqual(sum(len(g["rollouts"]) for g in first["groups"]), 128)
        self.assertNotEqual(first, draw("release", rows, "policy-1", 1))
        self.assertFalse(any("private" in g or "prompt" in g for g in first["groups"]))

    def test_overlap(self):
        stem = "an original test question with many distinct words to check for embedded evaluation examples"
        panel = Panel([("compare", "test", "foo", stem)])
        self.assertTrue(panel.match("EXTRA " + stem.upper() + " extra"))
        self.assertFalse(panel.match("different question"))

    def test_grade(self):
        rows = [{"id": str(i), "domain": d, "private": {"gold_answer": "A"}} for i, d in enumerate(DOMAINS)]
        manifest = draw("v", rows, "p", 3, each=1)
        group = next(g for g in manifest["groups"] if g["domain"] == "research")
        receipts = [
            dict(
                release="v",
                policy="p",
                step=3,
                id=group["id"],
                group=group["group"],
                **attempt,
                evidence={"final_answer": "A" if attempt["index"] < 2 else "B"},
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
