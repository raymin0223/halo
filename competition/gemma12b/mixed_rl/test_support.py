"""CPU-only controls with actual AReaL databases, tool execution and transcript replay."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.data_model.simulation import SimulationRun
from tau2.registry import registry
from tau2.user.base import UserState

from competition.gemma12b import dev_dataset
from competition.gemma12b.agents import support as evaluation
from competition.gemma12b.agents.support import MAX_TOKENS
from competition.gemma12b.mixed_rl import support_limits
from competition.gemma12b.mixed_rl.pool import BASE, canonical, lines
from competition.gemma12b.mixed_rl.support import (
    TELECOM_TOOL_ROLE_GUIDANCE,
    grade,
    orchestrator,
    simulation_evidence,
    start_support,
)
from competition.gemma12b.mixed_rl.support_prompt import (
    SUPPORT_DOMAINS,
    SUPPORT_ROLE_GUIDANCE_VERSION,
    TELECOM_ROLE_GUIDANCE_V2,
    guidance_identity,
    support_agent_policy,
)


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
    def test_role_guidance_only_changes_the_agent_policy(self):
        rows = list(lines(BASE / "support/tasks.jsonl"))
        url = "http://localhost:8000/v1"
        for domain in SUPPORT_DOMAINS:
            row = next(r for r in rows if r["subdomain"] == domain)
            args = (row, ("policy", url), ("customer", url), 42)
            baseline = orchestrator(*args)
            guided = orchestrator(*args, telecom_role_guidance=True)
            strict = orchestrator(*args, telecom_role_guidance=TELECOM_ROLE_GUIDANCE_V2)
            previous = orchestrator(*args, support_role_guidance="v3")
            v4 = orchestrator(*args, support_role_guidance="v4")
            v5 = orchestrator(*args, support_role_guidance="v5")
            current = orchestrator(*args, support_role_guidance=SUPPORT_ROLE_GUIDANCE_VERSION)
            if domain == "airline":
                self.assertTrue(current.agent.domain_policy.startswith(v5.agent.domain_policy + "\n"))
                added = current.agent.domain_policy.removeprefix(v5.agent.domain_policy)
                self.assertIn("Only when calling `book_reservation`", added)
                self.assertIn("new booking the customer has explicitly confirmed", added)
                self.assertIn("`payment_id` instead of `id`", added)
                self.assertIn("key in the `payment_methods` map from `get_user_details`", added)
                self.assertIn("`amount` to the amount charged to that method", added)
                self.assertIn("Split payments must sum to the booking total including fees", added)
            else:
                self.assertEqual(current.agent.system_prompt, v5.agent.system_prompt)
            policy = baseline.agent.domain_policy
            if domain == "telecom":
                policy = TELECOM_TOOL_ROLE_GUIDANCE + "\n\n" + policy
                before, _, rules = strict.agent.domain_policy.partition("\n\n# Tool ownership and error recovery\n")
                self.assertEqual(before, baseline.agent.domain_policy)
                tool_names = ", ".join(t.name for t in baseline.agent.tools)
                self.assertIn(f"agent tool list: {tool_names}.", rules)
                self.assertNotIn("toggle_data", rules)
                self.assertIn("only after a successful tool response or explicit confirmation", rules)
                self.assertEqual(previous.agent.system_prompt, strict.agent.system_prompt)
                self.assertIn("You can check if Airplane Mode is ON", previous.agent.domain_policy)
                self.assertNotIn("You can check if Airplane Mode is ON", current.agent.domain_policy)
                self.assertIn(
                    "Ask the customer to check whether Airplane Mode is on and tell you what they see.",
                    current.agent.domain_policy,
                )
                self.assertIn("Only the customer can perform the phone diagnostics", current.agent.domain_policy)
                self.assertIn(f"agent tool list: {tool_names}.", current.agent.domain_policy)
                self.assertIn("use the make_payment tool", v4.agent.domain_policy)
                self.assertNotIn("use the make_payment tool", current.agent.domain_policy)
                self.assertIn("complete the payment themselves", current.agent.domain_policy)
                self.assertIn("Always check that the bill status is updated to PAID", current.agent.domain_policy)
            else:
                self.assertEqual(strict.agent.system_prompt, baseline.agent.system_prompt)
                self.assertEqual(v4.agent.system_prompt, previous.agent.system_prompt)
                rules = current.agent.domain_policy.removeprefix(policy)
                self.assertIn(f"agent tool list: {', '.join(t.name for t in baseline.agent.tools)}.", rules)
                self.assertIn("explicit approval required", rules)
                self.assertIn("only after a successful tool response", rules)
                self.assertNotIn("phone check", rules)
            self.assertIn("If a tool returns 'not found', stop calling that function", v4.agent.domain_policy)
            self.assertNotIn("If a tool returns 'not found', stop calling that function", current.agent.domain_policy)
            self.assertIn("If the tool itself is unavailable or unrecognized", current.agent.domain_policy)
            self.assertIn("before retrying with corrected arguments", current.agent.domain_policy)
            self.assertEqual(
                guided.agent.system_prompt, baseline.agent.system_prompt.replace(baseline.agent.domain_policy, policy)
            )
            self.assertEqual(guided.user.system_prompt, baseline.user.system_prompt)
            self.assertEqual(strict.user.system_prompt, baseline.user.system_prompt)
            self.assertEqual(current.user.system_prompt, baseline.user.system_prompt)
            self.assertEqual([t.name for t in guided.agent.tools], [t.name for t in baseline.agent.tools])
            self.assertEqual([t.name for t in strict.agent.tools], [t.name for t in baseline.agent.tools])
            self.assertEqual([t.name for t in current.agent.tools], [t.name for t in baseline.agent.tools])
            self.assertEqual([t.name for t in guided.user.tools or []], [t.name for t in baseline.user.tools or []])

    def test_payment_instructions_require_the_booking_tool(self):
        tools = [SimpleNamespace(name="get_user_details")]
        self.assertEqual(
            support_agent_policy("policy", tools, "airline", "v6"),
            support_agent_policy("policy", tools, "airline", "v5"),
        )

    def test_dev_support_uses_guided_native_agents_and_binds_trial_cache(self):
        dataset, _ = dev_dataset.load()
        panel = [next(row for row in dataset["rows"]["support"] if row["domain"] == domain) for domain in SUPPORT_DOMAINS]
        airline = next(r for r in lines(BASE / "support/tasks.jsonl") if r["subdomain"] == "airline")
        url = "http://localhost:8000/v1"
        training = orchestrator(
            airline, ("policy", url), ("customer", url), 42, support_role_guidance=SUPPORT_ROLE_GUIDANCE_VERSION
        )
        seen = set()

        def native_run_task(*, domain, task, agent, user, llm_args_agent, llm_args_user, **kwargs):
            env = registry.get_env_constructor(domain)()
            tools = env.get_tools()
            constructor = registry.get_agent_constructor(agent)
            actor = constructor(tools=tools, domain_policy=env.get_policy())
            rules = actor.domain_policy.removeprefix(env.get_policy())
            self.assertIn(f"agent tool list: {', '.join(t.name for t in tools)}.", rules)
            self.assertEqual("phone check" in rules, domain == "telecom")
            self.assertEqual("`payment_id` instead of `id`" in rules, domain == "airline")
            if domain == "airline":
                self.assertEqual(actor.system_prompt, training.agent.system_prompt)
            self.assertEqual([t.name for t in actor.tools], [t.name for t in tools])
            self.assertEqual(user, "halo_confirmation_user")
            self.assertEqual((llm_args_agent["temperature"], llm_args_user["temperature"]), (1.0, 0.0))
            self.assertEqual(kwargs["max_errors"], 10)
            seen.add(domain)
            return SimpleNamespace(
                termination_reason=SimpleNamespace(value="user_stop"),
                model_dump=lambda **_: {"task_id": task.id, "reward_info": {"reward": 1}},
            )

        with (
            TemporaryDirectory() as folder,
            patch.dict(os.environ, HALO_EVAL_CHECKPOINT_SHA256="test-weights"),
            patch.object(evaluation, "model_identity", return_value={}),
            patch("tau2.run.run_task", side_effect=native_run_task) as run_task,
        ):
            output = Path(folder)
            args = SimpleNamespace(model="e4b", base_url="http://localhost:8000/v1", workers=3, output=output)
            opts = {"panel": panel, "support_role_guidance": SUPPORT_ROLE_GUIDANCE_VERSION}
            evaluation.run(args, **opts)
            self.assertEqual(seen, set(SUPPORT_DOMAINS))
            self.assertEqual(evaluation.read(output / "support-protocol.json")["support_agent_prompt"], guidance_identity())
            evaluation.run(args, **opts)
            self.assertEqual(run_task.call_count, 3)
            with self.assertRaisesRegex(ValueError, "Support protocol or weights changed"):
                evaluation.run(args, panel=panel, support_role_guidance="v5")
            with self.assertRaisesRegex(ValueError, "Support protocol or weights changed"):
                evaluation.run(args, panel=panel)
            (output / "support-protocol.json").unlink()
            with self.assertRaisesRegex(ValueError, "require their original protocol"):
                evaluation.run(args, **opts)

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

    def test_empty_eval_customer_turn_retries_with_original_history_and_budget(self):
        dataset, _ = dev_dataset.load()
        panel = dataset["rows"]["support"][:1]

        def native_run_task(*, task, user, llm_args_user, **kwargs):
            customer = registry.get_user_constructor(user)(llm="openai/gemma-base", llm_args=llm_args_user)
            history = UserState(system_messages=[], messages=[])
            incoming = AssistantMessage(role="assistant", content="Can you confirm?")
            empty = AssistantMessage(role="assistant", raw_data={"finish_reason": "length"})
            reply = AssistantMessage(role="assistant", content="Yes.")
            with patch("tau2.user.user_simulator.generate", side_effect=[empty, reply, reply]) as generate:
                message, history = customer.generate_next_message(incoming, history)
                self.assertEqual(message.content, "Yes.")
                self.assertEqual(history.messages, [incoming, message])
                customer.generate_next_message(incoming, history)
            first, retry, following = [call.kwargs for call in generate.call_args_list]
            self.assertEqual(first["messages"], retry["messages"])
            self.assertEqual(first["max_tokens"], retry["max_tokens"])
            self.assertTrue(first["extra_body"]["chat_template_kwargs"]["enable_thinking"])
            self.assertFalse(retry["extra_body"]["chat_template_kwargs"]["enable_thinking"])
            self.assertTrue(following["extra_body"]["chat_template_kwargs"]["enable_thinking"])
            return SimpleNamespace(
                termination_reason=SimpleNamespace(value="user_stop"),
                model_dump=lambda **_: {"task_id": task.id, "reward_info": {"reward": 1}},
            )

        with (
            TemporaryDirectory() as folder,
            patch.dict(os.environ, HALO_EVAL_CHECKPOINT_SHA256="test-weights"),
            patch.object(evaluation, "model_identity", return_value={}),
            patch("tau2.run.run_task", side_effect=native_run_task),
        ):
            args = SimpleNamespace(model="e4b", base_url="http://localhost:8000/v1", workers=1, output=Path(folder))
            evaluation.run(args, panel=panel, customer_max_tokens=8192, support_role_guidance="v5")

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
