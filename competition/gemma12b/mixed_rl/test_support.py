"""CPU-only controls with actual AReaL databases, tool execution and transcript replay."""

import unittest

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage

from competition.gemma12b.mixed_rl.pool import BASE, lines
from competition.gemma12b.mixed_rl.support import grade, orchestrator, start_support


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
        episode = orchestrator(row, ("policy", url), ("customer", url), seed=42)
        actor = episode.agent.llm_args
        self.assertEqual((actor["temperature"], actor["top_p"], actor["extra_body"]["top_k"]), (1.0, 1.0, -1))
        self.assertTrue(actor["extra_body"]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(episode.user.llm_args["temperature"], 0)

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
