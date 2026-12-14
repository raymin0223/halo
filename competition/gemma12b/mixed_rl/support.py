"""Prepare and replay AReaL customer tasks using their original database snapshots."""

# ruff: noqa: E402, PLC0415, T201

import argparse
import hashlib
import importlib
import json
import multiprocessing
import os
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from competition.gemma12b.agents import support as frozen
from competition.gemma12b.mixed_rl.pool import canonical
from competition.gemma12b.mixed_rl.support_assets import SNAPSHOT_DIGESTS
from competition.gemma12b.mixed_rl.support_limits import check_customer_message
from competition.gemma12b.mixed_rl.support_prompt import (
    SUPPORT_ROLE_GUIDANCE_VERSION,
    guidance_evidence,
    support_agent_policy,
)
from competition.gemma12b.mixed_rl.support_prompt import TELECOM_TOOL_ROLE_GUIDANCE as TELECOM_TOOL_ROLE_GUIDANCE

OUT = frozen.PHASE / "mixed-rl/support"
SIERRA_SOURCE = "sierra-tau2"
os.environ.setdefault("TAU2_DATA_DIR", str(frozen.UPSTREAM / "data"))
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("PYTHON_DOTENV_DISABLED", "1")

from tau2.data_model.message import AssistantMessage, UserMessage
from tau2.data_model.simulation import SimulationRun, TerminationReason
from tau2.data_model.tasks import Task
from tau2.evaluator.evaluator_action import ActionEvaluator
from tau2.evaluator.evaluator_communicate import CommunicateEvaluator


@lru_cache(maxsize=1)
def source():
    data = (frozen.AREAL / "tau2_rl_train.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != frozen.RL_SHA:
        raise ValueError("AReaL source digest changed")
    return {r["id"]: r for r in map(json.loads, data.splitlines())}


def native_task(raw):
    criteria = raw["evaluation_criteria"]
    if isinstance(criteria, str):
        criteria = json.loads(criteria)
    if criteria.get("env_assertions") and "reward_basis" not in criteria:
        criteria = {**criteria, "reward_basis": ["ENV_ASSERTION"]}
    return Task.model_validate({**raw, "evaluation_criteria": criteria})


@lru_cache(maxsize=9)
def snapshot_path(relative):
    path = frozen.AREAL / relative
    if (
        Path(relative).parent != Path("tau2_rl_database")
        or hashlib.sha256(path.read_bytes()).hexdigest() != SNAPSHOT_DIGESTS[path.name]
    ):
        raise ValueError("Unrecognized AReaL database snapshot")
    return path


def environment(raw):
    domain = raw["id"].split("_")[0]
    module = importlib.import_module(f"tau2.domains.{domain}.environment")
    db_type = getattr(module, {"airline": "FlightDB", "retail": "RetailDB", "telecom": "TelecomDB"}[domain])
    snapshot = snapshot_path(raw["db_path"])
    return module.get_environment(db=db_type.load(str(snapshot)))


@lru_cache(maxsize=4)
def sierra_tasks(domain, split):
    if domain not in ("airline", "retail", "telecom") or (
        split != "train" and (domain, split) != ("telecom", "full")
    ):
        raise ValueError("Unexpected Sierra training split")
    folder = frozen.UPSTREAM / "data/tau2/domains" / domain
    splits = frozen.read(folder / "split_tasks.json")
    ids = set(splits[split]) - set(splits["test"])
    if split == "full":
        ids -= set(splits["train"])
    name = "tasks_full.json" if split == "full" else "tasks.json"
    rows = {raw["id"]: raw for raw in frozen.read(folder / name) if raw["id"] in ids}
    if rows.keys() != ids:
        raise ValueError(f"Sierra {domain}/{split} task data is incomplete")
    return rows


def sierra_task(row):
    raw = sierra_tasks(row["subdomain"], row["source_split"])[row["source_id"]]
    if row["revision"] != frozen.REV or row["private"]["task_sha256"] != frozen.sha(raw):
        raise ValueError("Sierra task differs from the prepared fixture")
    return native_task(raw)


def task_environment(row):
    if row.get("source") == SIERRA_SOURCE:
        module = importlib.import_module(f"tau2.domains.{row['subdomain']}.environment")
        return sierra_task(row), module.get_environment()
    raw = source()[row["source_id"]]
    return native_task(raw), environment(raw)


def initialize(env, task, messages=None):
    s = task.initial_state
    env.set_state(
        s.initialization_data if s else None,
        s.initialization_actions if s else None,
        (s.message_history or [] if s else []) if messages is None else messages,
    )


def start_support(row):
    """Return the private simulator task and initialized environment. Only expose agent tools/policy to the actor."""
    task, env = task_environment(row)
    initialize(env, task)
    return task, env


def orchestrator(
    row, student, customer, seed, *, customer_max_tokens=None, telecom_role_guidance=False, support_role_guidance=None
):
    """Construct an unevaluated training episode using the frozen evaluation customer's instructions.

    Each model argument is (served_name, local OpenAI-compatible base_url).
    The controller may run the returned episode and pass its SimulationRun to grade().
    """
    from urllib.parse import urlsplit

    from tau2.agent.llm_agent import LLMAgent
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.user.user_simulator import UserSimulator

    class EmptyStudentReply(Exception):
        """A completed student call supplied neither visible text nor a tool call."""

    class TrainingStudent(LLMAgent):
        def generate_next_message(self, message, state):
            response, state = super().generate_next_message(message, state)
            if not (response.has_text_content() or response.is_tool_call()):
                raise EmptyStudentReply
            return response, state

    class TrainingOrchestrator(Orchestrator):
        def step(self):
            try:
                super().step()
            except EmptyStudentReply:
                # The student made no further action. Grade the trajectory up to this call.
                self.done = True
                self.termination_reason = TerminationReason.AGENT_STOP

    class ConfirmationUser(UserSimulator):
        def generate_next_message(self, message, state):
            response, state = super().generate_next_message(message, state)
            check_customer_message(response, customer[0], customer_max_tokens=customer_max_tokens)
            return response, state

        @property
        def global_simulation_guidelines(self):
            return super().global_simulation_guidelines + "\n\n" + frozen.CUSTOMER_GUIDELINES_ADDITION

    for _, url in (student, customer):
        if urlsplit(url).hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Expected a local model server")
    task, env = task_environment(row)
    shared = {"api_key": "local", "max_tokens": frozen.MAX_TOKENS, "num_retries": 0}
    thinking = {"chat_template_kwargs": {"enable_thinking": True}}
    tools = env.get_tools()
    domain = row["subdomain"]
    if support_role_guidance is None:
        support_role_guidance = telecom_role_guidance if domain == "telecom" else False
    policy = support_agent_policy(env.get_policy(), tools, domain, support_role_guidance)
    student_agent = TrainingStudent(
        tools=tools,
        domain_policy=policy,
        llm=f"openai/{student[0]}",
        llm_args={
            **shared,
            "api_base": student[1],
            "temperature": 1.0,
            "top_p": 1.0,
            "extra_body": {**thinking, "top_k": -1},
        },
    )
    user = ConfirmationUser(
        tools=env.get_user_tools() if env.user_tools else None,
        instructions=str(task.user_scenario),
        llm=f"openai/{customer[0]}",
        llm_args={
            **shared,
            "api_base": customer[1],
            "max_tokens": frozen.MAX_TOKENS if customer_max_tokens is None else customer_max_tokens,
            "temperature": 0,
            "extra_body": thinking,
        },
    )
    return TrainingOrchestrator(
        domain=row["subdomain"],
        agent=student_agent,
        user=user,
        environment=env,
        task=task,
        max_steps=200,
        max_errors=10,
        seed=seed,
        solo_mode=False,
        validate_communication=False,
    )


def _tool_calls(messages):
    for message in messages:
        if isinstance(message, (AssistantMessage, UserMessage)):
            yield from message.tool_calls or ()


def simulation_evidence(simulation):
    # The receipt canonicalizes dict keys. Native tool errors can quote the original argument order.
    return {
        "simulation": simulation.model_dump(mode="json", exclude={"messages": {"__all__": {"raw_data"}}}),
        "tool_arguments_json": [json.dumps(call.arguments) for call in _tool_calls(simulation.messages)],
    }


def run_support(
    row,
    student,
    customer,
    seed,
    *,
    logprobs_mode,
    customer_max_tokens=None,
    support_role_guidance=SUPPORT_ROLE_GUIDANCE_VERSION,
):
    """Run the native support episode and capture only the student's actual vLLM responses.

    The student samples the full vocabulary and records the served policy probabilities.
    """
    from openai import DefaultHttpxClient, OpenAI

    from competition.gemma12b.mixed_rl.oprd_replay import capture_student_turn

    if logprobs_mode != "processed_logprobs":
        raise ValueError("Support rollout capture requires vLLM --logprobs-mode processed_logprobs")
    episode = orchestrator(
        row,
        student,
        customer,
        seed,
        customer_max_tokens=customer_max_tokens,
        support_role_guidance=support_role_guidance,
    )
    turns = []

    def capture(response):
        if response.is_success:
            response.read()
            payload = response.json()
            if payload["model"] != student[0]:
                raise ValueError("Student engine answered with an unexpected served policy")
            turns.append(
                capture_student_turn(
                    payload,
                    logprobs_mode=logprobs_mode,
                    top_k=args["extra_body"]["top_k"],
                    top_p=args["top_p"],
                    temperature=args["temperature"],
                )
            )

    # Tau's LiteLLM adapter keeps the choice but discards engine-level prompt IDs. Intercept the raw
    # response on this episode's student client, leaving the simulated customer and other episodes independent.
    with OpenAI(
        api_key="local",
        base_url=student[1],
        max_retries=0,
        http_client=DefaultHttpxClient(event_hooks={"response": [capture]}),
    ) as client:
        args = episode.agent.llm_args
        args.update(client=client, logprobs=True, top_logprobs=0, caching=False)
        args["extra_body"].update(return_token_ids=True, return_tokens_as_token_ids=True)
        simulation = episode.run()
    return {
        **simulation_evidence(simulation),
        "student_turns": turns,
        "assistant_output_tokens": [len(turn["token_ids"]) for turn in turns],
        "customer_max_tokens": customer_max_tokens,
        **guidance_evidence(support_role_guidance),
    }


# On Linux each child inherits this clean snapshot and handles precisely one task.
_clean_env = None
_clean_hash = None


def control(key):
    raw = source()[key]
    try:
        task = native_task(raw)
        env = _clean_env
        initialize(env, task)
        c = task.evaluation_criteria
        basis = {b.value for b in c.reward_basis}
        acts, assertions = c.actions or [], c.env_assertions or []
        communicate = [s for s in c.communicate_info or [] if s.strip()]
        needs_db = "DB" in basis
        initial_hash = (env.get_db_hash() if task.initial_state else _clean_hash) if needs_db else None
        initially_true = all(env.run_env_assertion(a, False) for a in assertions)
        for action in acts:
            response = env.make_tool_call(action.name, action.requestor, **action.arguments)
            if isinstance(response, str) and response.lstrip().lower().startswith(("error:", "error ")):
                return None, "reference_action_error"
        gold_hash = env.get_db_hash() if needs_db and acts else initial_hash
        if not communicate and not assertions and initial_hash == gold_hash:
            if not acts:
                return None, "empty_reward"
            basis.add("ACTION")
        if assertions and initially_true and not acts and not communicate:
            return None, "already_satisfied"
        if "ENV_ASSERTION" in basis and not assertions:
            return None, "missing_assertions"
        instructions = raw["user_scenario"]["instructions"]
        domain = key.split("_")[0]
        return {
            "domain": "support",
            "source": "areal-tau2",
            "id": f"areal:{key}",
            "source_id": key,
            "prompt": raw.get("ticket") or f"Assist the customer according to the {domain} policy.",
            "overlap_text": instructions["task_instructions"]
            if domain == "telecom"
            else instructions["reason_for_call"],
            "difficulty": raw["description"].get("difficulty"),
            "subdomain": domain,
            "private": {
                "snapshot": raw["db_path"],
                "basis": sorted(basis),
                "gold_db": gold_hash,
                "actions": len(acts),
                "assertions": len(assertions),
                "communicate": len(communicate),
            },
        }, None
    except (ValueError, TypeError, KeyError, AttributeError, AssertionError, IndexError) as exc:
        return None, f"reference_{type(exc).__name__}"


def grade(row, evidence):
    simulation = SimulationRun.model_validate(evidence["simulation"])
    if simulation.task_id != row["source_id"]:
        raise ValueError("Simulation belongs to another task")
    if "tool_arguments_json" in evidence:
        for call, encoded in zip(_tool_calls(simulation.messages), evidence["tool_arguments_json"], strict=True):
            original = json.loads(encoded)
            if canonical(original) != canonical(call.arguments):
                raise ValueError("Ordered tool arguments differ from the recorded call")
            call.arguments = original
    reason = simulation.termination_reason.value
    if reason in {"agent_error", "user_error"}:
        raise ValueError("Customer or model backend error")
    if reason not in {"agent_stop", "user_stop"}:
        return 0.0
    if row.get("source") == SIERRA_SOURCE:
        from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation

        reward = evaluate_simulation(
            simulation, sierra_task(row), EvaluationType.ALL, solo_mode=False, domain=row["subdomain"]
        ).reward
        return float(reward == 1.0)
    task, env = native_task(source()[row["source_id"]]), environment(source()[row["source_id"]])
    initialize(env, task, simulation.messages)
    spec = row["private"]
    if "DB" in spec["basis"] and env.get_db_hash() != spec["gold_db"]:
        return 0.0
    if "ENV_ASSERTION" in spec["basis"] and not all(
        env.run_env_assertion(a, False) for a in task.evaluation_criteria.env_assertions or []
    ):
        return 0.0
    for name, evaluator in (("ACTION", ActionEvaluator), ("COMMUNICATE", CommunicateEvaluator)):
        if name in spec["basis"] and not evaluator.calculate_reward(task, simulation.messages).reward:
            return 0.0
    return 1.0


def prepare(workers):
    global _clean_env, _clean_hash
    compare, blind = frozen.prepare()
    for name, rebuilt in (("compare", compare), ("blind_final", blind)):
        panel = frozen.read(frozen.PHASE / f"agent-panels/{name}.json")
        if {r["id"] for r in panel["support"]} != {r["id"] for r in rebuilt}:
            raise ValueError("Support evaluation panel changed")
    allowed = frozen.read(frozen.PHASE / "tau2-rl-reservation.json")["allowed_after_eval_filter"]
    by_snapshot = defaultdict(list)
    for key in allowed:
        by_snapshot[source()[key]["db_path"]].append(key)
    counts, rows, excluded = Counter(), [], {}
    OUT.mkdir(exist_ok=True, parents=True)
    for snapshot, keys in sorted(by_snapshot.items()):
        _clean_env = environment(source()[keys[0]])
        _clean_hash = _clean_env.get_db_hash()
        with multiprocessing.get_context("fork").Pool(workers, maxtasksperchild=1) as pool:
            for key, (row, error) in zip(keys, pool.imap(control, keys, chunksize=1), strict=True):
                if error:
                    counts[error] += 1
                    excluded[key] = error
                else:
                    rows.append(row)
        print(snapshot, len(rows), flush=True)
    tmp = OUT / "tasks.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in sorted(rows, key=lambda r: r["id"])))
    tmp.replace(OUT / "tasks.jsonl")
    frozen.write(
        OUT / "audit.json",
        {
            "revision": frozen.AREAL_REV,
            "eval_clean": len(allowed),
            "retained": len(rows),
            "exclusions": counts,
            "excluded_ids": excluded,
            "source_difficulty": Counter(r["difficulty"] or "unknown" for r in rows),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 17))
    prepare(parser.parse_args().workers)
