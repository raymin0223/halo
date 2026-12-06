"""CPU-only controls with actual AReaL databases, tool execution and transcript replay."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.data_model.simulation import SimulationRun

from competition.gemma12b.agents.support import MAX_TOKENS
from competition.gemma12b.mixed_rl import support_limits
from competition.gemma12b.mixed_rl.pool import BASE, canonical, lines
from competition.gemma12b.mixed_rl.support import grade, orchestrator, simulation_evidence, start_support


def simulation(task, messages):
    return {
        "simulation": {
            "id": "control",
            "task_id": task.id,
            "start_time": "",
            "end_time": "",
            "duration": 0,
            "termination_reason": "agent_stop",
            "messages": [m.model_dump(mode="json") for m in messages],
        }
    }


class SupportControls(unittest.TestCase):
    def test_actor_samples_from_the_full_vocabulary(self):
        row = next(iter(lines(BASE / "support/tasks.jsonl")))
        url = "http://localhost:8000/v1"
        for customer_cap in (None, support_limits.E4B_CUSTOMER_MAX_TOKENS):
            episode = orchestrator(row, ("policy", url), ("customer", url), seed=42, customer_max_tokens=customer_cap)
            actor = episode.agent.llm_args
            self.assertEqual((actor["temperature"], actor["top_p"], actor["extra_body"]["top_k"]), (1.0, 1.0, -1))
            self.assertTrue(actor["extra_body"]["chat_template_kwargs"]["enable_thinking"])
            self.assertEqual(actor["max_tokens"], MAX_TOKENS)
            self.assertEqual(episode.user.llm_args["temperature"], 0)
            self.assertEqual(episode.user.llm_args["max_tokens"], customer_cap or MAX_TOKENS)

    def test_replay(self):
        rows = list(lines(BASE / "support/tasks.jsonl"))
        for domain in ("airline", "retail"):
            row = next(r for r in rows if r["subdomain"] == domain and r["private"]["actions"] > 0)
            task, env = start_support(row)
            history = []
            for i, action in enumerate(task.evaluation_criteria.actions):
                call = ToolCall(id=str(i), name=action.name, requestor=action.requestor, arguments=action.arguments)
                msg_type = AssistantMessage if action.requestor == "assistant" else UserMessage
                reply = env.get_response(call)
                self.assertFalse(reply.error)
                history.extend([msg_type(role=action.requestor, tool_calls=[call]), reply])
            history.append(
                AssistantMessage(role="assistant", content=" ".join(task.evaluation_criteria.communicate_info or []))
            )
            self.assertEqual(grade(row, simulation(task, history)), 1, domain)
            self.assertEqual(grade(row, simulation(task, [])), 0, domain)
        row = next(r for r in rows if r["subdomain"] == "telecom" and "ACTION" not in r["private"]["basis"])
        task, _ = start_support(row)
        self.assertEqual(grade(row, simulation(task, [])), 0)

    def test_blank_student_reply_ends_and_grades_the_native_trajectory(self):
        row = next(r for r in lines(BASE / "support/tasks.jsonl") if r["id"] == "areal:airline_144")
        url = "http://localhost:8000/v1"
        episode = orchestrator(row, ("policy", url), ("customer", url), seed=42)
        question = "Could you help with my reservation?"
        empty = AssistantMessage(role="assistant", content="  ")

        def customer_reply(_, state):
            return UserMessage(role="user", content=question), state

        with (
            patch("tau2.user.user_simulator.UserSimulator.generate_next_message", side_effect=customer_reply),
            patch("tau2.agent.llm_agent.generate", return_value=empty) as student,
        ):
            result = episode.run()
        student.assert_called_once()
        self.assertEqual(result.termination_reason.value, "agent_stop")
        self.assertIsInstance(result.messages[-1], UserMessage)
        self.assertEqual(result.messages[-1].content, question)
        self.assertEqual(grade(row, simulation_evidence(result)), 0.0)

    def test_receipt_preserves_native_tool_errors_after_canonicalization(self):
        row = next(
            r for r in lines(BASE / "support/tasks.jsonl") if r["subdomain"] == "airline" and r["private"]["actions"]
        )
        task, env = start_support(row)
        action = task.evaluation_criteria.actions[0]
        call = ToolCall(
            id="invalid", name=action.name, requestor=action.requestor, arguments={"z_invalid": 1, "a_invalid": 2}
        )
        actor = AssistantMessage if action.requestor == "assistant" else UserMessage
        reply = env.get_response(call)
        self.assertTrue(reply.error)
        history = [actor(role=action.requestor, tool_calls=[call]), reply]
        payload = simulation(task, history)
        with self.assertRaisesRegex(ValueError, "Tool call:"):
            grade(row, json.loads(canonical(payload)))

        evidence = json.loads(canonical(simulation_evidence(SimulationRun.model_validate(payload["simulation"]))))
        self.assertEqual(grade(row, evidence), 0.0)
        evidence["tool_arguments_json"][0] = '{"z_invalid": 2, "a_invalid": 2}'
        with self.assertRaisesRegex(ValueError, "Ordered tool arguments differ"):
            grade(row, evidence)

    def test_customer_limit_reuse_binds_policy_seed_and_cap(self):
        manifest = {"policy": "policy", "release": "release", "step": 1}
        group = {"domain": "support", "group": "support-1", "id": "task", "loop_num_passes": 1}
        draw = {"index": 0, "seed": 12}
        capped = support_limits.E4B_CUSTOMER_MAX_TOKENS
        with TemporaryDirectory() as root:
            folder = Path(root)
            path = folder / "episode-errors" / group["group"] / "0.json"
            path.parent.mkdir(parents=True)
            for cap in (None, capped):
                message = UserMessage(
                    role="user",
                    content="truncated response" if cap else None,
                    raw_data={"finish_reason": "length"},
                    usage={"prompt_tokens": 500, "completion_tokens": cap or MAX_TOKENS},
                )
                if cap:
                    support_limits.check_customer_message(message, "gemma-base")
                with self.assertRaises(support_limits.CustomerLengthLimit) as failure:
                    support_limits.check_customer_message(message, "gemma-base", customer_max_tokens=cap)
                proof = failure.exception.proof
                self.assertEqual(proof["has_text"], cap is not None)
                path.write_text(
                    json.dumps(
                        {
                            **manifest,
                            **group,
                            **draw,
                            "inconclusive_reason": support_limits.REASON,
                            "customer_limit": proof,
                        }
                    )
                )
                self.assertEqual(
                    support_limits.saved_limit(folder, manifest, group, draw, customer_max_tokens=cap), proof
                )
                self.assertIsNone(
                    support_limits.saved_limit(
                        folder, manifest, group, draw, customer_max_tokens=capped if cap is None else None
                    )
                )
                self.assertIsNone(
                    support_limits.saved_limit(folder, manifest, group, {**draw, "seed": 13}, customer_max_tokens=cap)
                )

    def test_customer_limit_catches_parsed_tool_call_at_cap(self):
        cap = support_limits.E4B_CUSTOMER_MAX_TOKENS
        message = UserMessage(
            role="user",
            tool_calls=[ToolCall(id="tool", name="inspect", requestor="user", arguments={})],
            raw_data={"finish_reason": "tool_calls"},
            usage={"prompt_tokens": 100, "completion_tokens": cap - 1},
        )
        support_limits.check_customer_message(message, "gemma-base", customer_max_tokens=cap)
        message.usage["completion_tokens"] = cap
        with self.assertRaises(support_limits.CustomerLengthLimit) as failure:
            support_limits.check_customer_message(message, "gemma-base", customer_max_tokens=cap)
        self.assertTrue(failure.exception.proof["has_tool_calls"])
