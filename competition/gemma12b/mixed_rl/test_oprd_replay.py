"""Regression tests for grading-to-OPRD replay joins and engine-level token alignment."""

import copy
import unittest
from unittest.mock import patch

from competition.gemma12b.mixed_rl.oprd_replay import capture_student_turn, replay_rows
from competition.gemma12b.mixed_rl.pool import DOMAINS, MATH_SCIENCE_DOMAIN, draw
from competition.gemma12b.mixed_rl.rewards import grade_phase
from competition.gemma12b.mixed_rl.routing import RouteLabels


def call(prompt, ids, alias):
    response = {
        "model": alias,
        "prompt_token_ids": prompt,
        "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(ids)},
        "choices": [
            {
                "message": {"role": "assistant"},
                "token_ids": ids,
                "logprobs": {"content": [{"token": f"token_id:{i}", "logprob": -0.5} for i in ids]},
            }
        ],
    }
    return capture_student_turn(response, logprobs_mode="processed_logprobs", top_k=64, top_p=0.95)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"id": d, "domain": d, "private": {"gold_answer": "A"}} for d in ("research", "software", "app", "support")
        ]
        labels = RouteLabels.from_levels(self.rows, {r["id"]: "medium" for r in self.rows})
        self.round = draw("release", self.rows, "model-revision-12b", 8, each=1, generations=4, difficulty=labels)
        group = next(g for g in self.round["groups"] if g["domain"] == "research")
        alias = f"{self.round['policy']}-p{group['loop_num_passes']}"
        self.receipts = [
            {
                **{k: self.round[k] for k in ("release", "policy", "step")},
                **{k: group[k] for k in ("id", "group", "loop_num_passes")},
                **r,
                "evidence": {
                    "final_answer": answer,
                    "assistant_output_tokens": [2, 1],
                    "student_turns": [call([0, 1], [2, 3], alias), call([0, 1, 2, 3, 99, 98], [4], alias)],
                },
            }
            for r, answer in zip(group["rollouts"], ["A", "B", "A", "B"], strict=True)
        ]
        self.graded = grade_phase(self.round, self.rows, self.receipts)

    def test_causal_turns_and_verified_scores(self):
        result = replay_rows(self.round, self.graded, iter(self.receipts))
        self.assertEqual([r.advantage for r in result], [0.5, 0.5, -0.5, -0.5] * 2)
        self.assertEqual(result[0].loop_num_passes, self.receipts[0]["loop_num_passes"])
        self.assertEqual(list(result[1].prompt_token_ids), [0, 1, 2, 3, 99, 98])
        self.assertEqual(list(result[1].token_ids), [4])
        self.assertEqual(list(result[1].token_logprobs), [-0.5])
        self.assertEqual(result[1].top_p, 0.95)
        for receipt in self.receipts:
            receipt["evidence"]["final_answer"] = "A"
        uniform = grade_phase(self.round, self.rows, self.receipts)
        self.assertEqual(replay_rows(self.round, uniform, self.receipts), [])

    def test_full_vocabulary_recipe_rejects_truncated_evaluation_receipts(self):
        for top_k, top_p in [(64, 1.0), (-1, 0.95), (-1, 1.0)]:
            for receipt in self.receipts:
                for turn in receipt["evidence"]["student_turns"]:
                    turn.update(top_k=top_k, top_p=top_p)
            graded = grade_phase(self.round, self.rows, self.receipts)
            if top_k > 0 or top_p < 1:
                with self.assertRaisesRegex(ValueError, "full-vocabulary"):
                    replay_rows(self.round, graded, self.receipts, require_full_sampling=True)
            else:
                rows = replay_rows(self.round, graded, self.receipts, require_full_sampling=True)
                self.assertEqual(len(rows), 8)

    def test_opd_admits_valid_tokens_even_with_uniform_rewards_or_too_few_other_rollouts(self):
        for receipt in self.receipts:
            receipt["evidence"]["final_answer"] = "B"
            for turn in receipt["evidence"]["student_turns"]:
                turn.update(top_k=-1, top_p=1.0)
        for receipts in (self.receipts, self.receipts[:1]):
            graded = grade_phase(self.round, self.rows, receipts)
            self.assertEqual(replay_rows(self.round, graded, receipts), [])
            turns = replay_rows(self.round, graded, receipts, token_opd=True)
            self.assertEqual(len(turns), len(receipts) * 2)
            self.assertEqual(list(turns[1].prompt_token_ids), [0, 1, 2, 3, 99, 98])
            self.assertTrue(all(turn.advantage == 0 for turn in turns))

    def test_replay_drops_a_saved_grade_that_admitted_only_three_rollouts(self):
        saved = copy.deepcopy(self.graded)
        group = next(group for group in saved["groups"] if group["domain"] == "research")
        self.assertEqual(group["status"], "update")
        saved.pop("min_graded_rollouts")
        group.pop("graded_rollouts")
        group["outcomes"][3] = {"error": "upstream_infrastructure_error"}
        self.assertEqual(replay_rows(self.round, saved, self.receipts[:3]), [])

    def test_zero_advantage_members_remain_in_the_token_denominator(self):
        labels = RouteLabels.from_levels(self.rows, {r["id"]: "medium" for r in self.rows})
        manifest = draw("release", self.rows, "model-revision-12b", 8, each=1, generations=4, difficulty=labels)
        group = next(g for g in manifest["groups"] if g["domain"] == "research")
        receipts = []
        for draw_identity, reward in zip(group["rollouts"], [0.0, 0.5, 0.5, 1.0], strict=True):
            receipt = {**self.receipts[0], **draw_identity, "group": group["group"]}
            receipt["evidence"] = {**receipt["evidence"], "score": reward}
            receipts.append(receipt)
        with patch("competition.gemma12b.mixed_rl.rewards.score", side_effect=lambda _, e: (e["score"], e["score"])):
            out = grade_phase(manifest, self.rows, receipts)
        rows = replay_rows(manifest, out, receipts)
        self.assertEqual(sum(len(r.token_ids) for r in rows), 12)
        self.assertEqual([r.advantage for r in rows], [-0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5])

    def test_swe_replays_only_the_scored_members_after_a_native_timeout(self):
        labels = RouteLabels.from_levels(self.rows, {r["id"]: "medium" for r in self.rows})
        manifest = draw("release", self.rows, "model-revision-12b", 8, each=1, generations=5, difficulty=labels)
        group = next(g for g in manifest["groups"] if g["domain"] == "software")
        alias = f"{manifest['policy']}-p{group['loop_num_passes']}"
        receipts = [
            {
                **{k: manifest[k] for k in ("release", "policy", "step")},
                **{k: group[k] for k in ("id", "group", "loop_num_passes")},
                **identity,
                "evidence": {
                    "patch": diff,
                    "assistant_output_tokens": [1],
                    "student_turns": [call([0, 1], [2], alias)],
                },
            }
            for identity, diff in zip(group["rollouts"], ["pass", "slow", "fail", "pass-2", "fail-2"], strict=True)
        ]
        with patch("competition.gemma12b.mixed_rl.patches.grade_patches", return_value=[1, None, 0, 1, 0]) as grader:
            graded = grade_phase(manifest, self.rows, receipts)
        grader.assert_called_once_with(
            self.rows[1], ["pass", "slow", "fail", "pass-2", "fail-2"], round_folder=None, allow_timeouts=True
        )
        result = next(g for g in graded["groups"] if g["domain"] == "software")
        self.assertEqual(result["status"], "update")
        self.assertEqual(result["outcomes"][1], {"error": "swe_test_timeout"})
        replay = replay_rows(manifest, graded, receipts)
        expected = [(0, 0.5), (2, -0.5), (3, 0.5), (4, -0.5)]
        self.assertEqual([(r.index, r.advantage) for r in replay], expected)
        with self.assertRaisesRegex(ValueError, "Missing receipts"):
            replay_rows(manifest, graded, receipts[::2])
        for raw, status in (([1, None, 0, 1, None], "invalid_group"), ([1, None, 1, 1, 1], "uniform_reward")):
            with patch("competition.gemma12b.mixed_rl.patches.grade_patches", return_value=raw):
                graded = grade_phase(manifest, self.rows, receipts)
            result = next(g for g in graded["groups"] if g["domain"] == "software")
            self.assertEqual(result["status"], status)
            self.assertEqual(replay_rows(manifest, graded, receipts), [])

        receipts[1]["evidence"]["assistant_output_tokens"] = [32769]
        with patch("competition.gemma12b.mixed_rl.patches.grade_patches", return_value=[1, 0, 1, 0]) as grader:
            graded = grade_phase(manifest, self.rows, receipts)
        grader.assert_called_once_with(
            self.rows[1], ["pass", "fail", "pass-2", "fail-2"], round_folder=None, allow_timeouts=True
        )
        result = next(g for g in graded["groups"] if g["domain"] == "software")
        self.assertEqual(result["status"], "update")
        self.assertIn("ValueError", result["outcomes"][1]["error"])
        self.assertEqual([(r.index, r.advantage) for r in replay_rows(manifest, graded, receipts)], expected)

    def test_six_graded_rollouts_reach_replay_in_every_domain(self):
        domains = (*DOMAINS, MATH_SCIENCE_DOMAIN)
        tasks = [{"id": f"{domain}-{i}", "domain": domain} for domain in domains for i in range(4)]
        labels = RouteLabels.from_levels(tasks, {task["id"]: "medium" for task in tasks})
        manifest = draw("release", tasks, "model-revision-12b", 8, each=4, generations=8, difficulty=labels)
        groups = {g["domain"]: g for g in manifest["groups"]}
        receipts = []
        for g in groups.values():
            alias = f"{manifest['policy']}-p{g['loop_num_passes']}"
            for identity in g["rollouts"]:
                index = identity["index"]
                receipt = {
                    **{k: manifest[k] for k in ("release", "policy", "step")},
                    **{k: g[k] for k in ("id", "group", "loop_num_passes")},
                    **identity,
                }
                if index == 5:
                    receipt["infrastructure_error"] = "customer or runtime limit"
                else:
                    receipt["evidence"] = {
                        "report": {},
                        "score": None if index == 2 else float(index < 4),
                        "assistant_output_tokens": [1],
                        "student_turns": [call([0, 1], [2], alias)],
                    }
                receipts.append(receipt)

        def score(_, evidence):
            if evidence["score"] is None:
                raise TimeoutError("verifier did not return a reward")
            return evidence["score"], evidence["score"]

        with patch("competition.gemma12b.mixed_rl.rewards.score", side_effect=score):
            graded = grade_phase(manifest, tasks, receipts)
            # An absent receipt can also be represented explicitly by the grader.
            missing = [r for r in receipts if r["index"] != 5]
            graded_missing = grade_phase(manifest, tasks, missing)
        updates = [g for g in graded["groups"] if g["status"] == "update"]
        self.assertEqual({g["domain"] for g in updates}, set(domains))
        for group in updates:
            self.assertIn("TimeoutError", group["outcomes"][2]["error"])
            self.assertEqual(group["outcomes"][5], {"error": "upstream_infrastructure_error"})
        expected = [(i, 0.5 if i < 4 else -0.5) for i in (0, 1, 3, 4, 6, 7)]
        for grades, input_receipts in ((graded, receipts), (graded_missing, missing)):
            replay = replay_rows(manifest, grades, input_receipts)
            self.assertEqual(len(replay), 30)
            for domain in domains:
                self.assertEqual([(r.index, r.advantage) for r in replay if r.domain == domain], expected)
        with self.assertRaisesRegex(ValueError, "Missing receipts"):
            replay_rows(manifest, graded, missing)

    def test_swapped_capture_missing_duplicate_or_stale_receipts(self):
        mutated = copy.deepcopy(self.receipts)
        mutated[0]["evidence"]["student_turns"][1]["prompt_token_ids"][-1] = 7
        for receipts in (
            mutated,
            self.receipts[:1],
            self.receipts + self.receipts,
            [dict(self.receipts[0], policy="stale")],
            [dict(self.receipts[0], seed=0)],
            [dict(self.receipts[0], loop_num_passes=4)],
        ):
            with self.assertRaises(ValueError):
                replay_rows(self.round, self.graded, receipts)

    def test_capture_from_different_endpoint_rejected_even_if_graded(self):
        receipt = self.receipts[0]
        turn = receipt["evidence"]["student_turns"][0]
        for alias in [
            f"stale-p{receipt['loop_num_passes']}",
            f"{receipt['policy']}-p{1 + receipt['loop_num_passes'] % 3}",
        ]:
            turn["served_model"] = alias
            graded = grade_phase(self.round, self.rows, self.receipts)
            with self.assertRaisesRegex(ValueError, "served checkpoint or depth"):
                replay_rows(self.round, graded, self.receipts)

    def test_reject_wrong_log_probability_convention(self):
        with self.assertRaisesRegex(ValueError, "processed_logprobs"):
            capture_student_turn({}, logprobs_mode="raw_logprobs", top_k=64, top_p=0.95)
        bad = copy.deepcopy(self.receipts)
        del bad[0]["evidence"]["student_turns"]
        legacy_grade = grade_phase(self.round, self.rows, bad)
        with self.assertRaisesRegex(ValueError, "missing or differ"):
            replay_rows(self.round, legacy_grade, bad)
