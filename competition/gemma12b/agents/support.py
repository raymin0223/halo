"""Prepare the two τ² text panels and run the official single-trial evaluator."""

# ruff: noqa: T201, PLC0415
import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[3]
PHASE = ROOT / "private_record/phase1"
UPSTREAM = PHASE / "agent-envs/tau2"
AREAL = ROOT / "private_record/sources/tau_sft"
REV = "0ed2fd8d830a20657d89ae9c2efcc94838aa7129"
AREAL_REV = "86971dc03da6e7c1a7933295e05b84aab8215386"
RL_SHA = "f7cd4c53c279819cf7c96da3986295f94bd613c0ee078715e8ac6238ad1e5cfb"
COUNTS = {"airline": 10, "retail": 19, "telecom": 19}
MAX_TOKENS = 32_768
CUSTOMER_GUIDELINES_ADDITION = (
    "When the agent asks you to approve a change, give your decision and wait for the agent’s next message. "
    "End the conversation only after the agent tells you what happened and your request has been resolved."
)
CUSTOMER_EMPTY_TURN_RECOVERY = "retry_same_turn_once_without_thinking"


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
        json.dump(value, handle, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    Path(handle.name).replace(path)


def normalized(text):
    return " ".join(re.findall(r"\w+", (text or "").casefold()))


def phrases(text):
    words = normalized(text).split()
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)} if len(words) >= 10 else set()


def same_request(a, b):
    return bool(a and b and len(a & b) >= 0.8 * len(a | b))


def keys(domain, row):
    """Match user requests and operational objectives independently of release-specific IDs."""
    instructions = row["user_scenario"]["instructions"]
    reason = normalized(instructions.get("reason_for_call"))
    fields = {("reason", reason)} if reason else set()
    task_text = normalized(instructions.get("task_instructions"))
    if len(task_text.split()) >= 10:
        fields.add(("instructions", task_text))
    if domain == "telecom":
        # The same broken-device state can appear with a different persona or task identifier.
        initialization = (row.get("initial_state") or {}).get("initialization_actions")
        if not initialization:
            raise ValueError("Missing telecom initial state during overlap audit")
        # The public user ticket intentionally repeats across unrelated fault combinations.
        faults = [(x["env_type"], x["func_name"]) for x in initialization if x["func_name"] != "set_user_info"]
        return {("device_faults", sha(sorted(faults)))}, set()
    else:
        criteria = row["evaluation_criteria"]
        if isinstance(criteria, str):
            criteria = json.loads(criteria)
        actions = [(a["name"], a.get("arguments")) for a in criteria.get("actions") or []]
        if actions:
            fields.add(("operation", sha(actions)))
        mutations = [
            (name, args)
            for name, args in actions
            if name.startswith(("cancel_", "modify_", "update_", "exchange_", "return_", "book_", "send_"))
        ]
        if mutations:
            fields.add(("state_change", sha(mutations)))
    return fields, phrases(reason)


def partitions(rows, signatures, count):
    # Keep transitive matches on the same side, including tasks with the same operational objective.
    families = []
    for row in rows:
        fields, phrase = signatures[row["id"]]
        family = [row]
        for other in families.copy():
            if any(fields & signatures[r["id"]][0] or same_request(phrase, signatures[r["id"]][1]) for r in other):
                family.extend(other)
                families.remove(other)
        families.append(family)
    allocations = {(0, 0): ([], [])}
    for family in families:
        size = len(family)
        for (a, b), (left, right) in list(allocations.items()):
            if a + size <= count:
                allocations.setdefault((a + size, b), (left + family, right))
            if b + size <= count:
                allocations.setdefault((a, b + size), (left, right + family))
        if (count, count) in allocations:
            return allocations[count, count]
    raise ValueError(f"Cannot construct two independent panels of {count} tasks from {len(rows)} candidates.")


def prepare():
    """Return redacted compare/blind IDs, and materialize the RL exclusion list locally."""
    revision = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if revision != REV or subprocess.run(["git", "-C", str(UPSTREAM), "diff", "--quiet", "HEAD"]).returncode:
        raise ValueError("Expected the clean pinned tau2 checkout; see SUPPORT.md.")
    data = UPSTREAM / "data/tau2/domains"
    selected_sft = {
        r["source_id"]: r["stratum"]
        for r in map(json.loads, (PHASE / "sft-provenance.jsonl").read_text().splitlines())
        if r["source"] == "tau_sft"
    }
    training = {d: [] for d in COUNTS}
    with (AREAL / "tau2_sft_train.jsonl").open() as stream:
        for line in stream:
            m = json.loads(line)["metadata"]
            domain = selected_sft.pop(f"{m['source_dialog_id']}/{m['turn_index']}", None)
            if domain:
                training[domain].append(
                    (m.get("task_id", "").split("[PERSONA:")[0], normalized(m.get("reason_for_call")))
                )
    if selected_sft:
        raise ValueError("AReaL pilot rows missing during overlap checks")
    compare, blind = [], []
    reserved = {d: [] for d in COUNTS}
    for domain, count in COUNTS.items():
        tasks = {r["id"]: r for r in read(data / domain / "tasks.json")}
        ids = read(data / domain / "split_tasks.json")["test"]
        groups = set()
        bucket = []
        signatures = {}
        for key in sorted(ids, key=lambda k: sha([42, domain, k])):
            parent = key.split("[PERSONA:")[0]
            fields, phrase = keys(domain, tasks[key])
            if parent in groups or any(
                train_parent == parent or ("reason", reason) in fields or same_request(phrases(reason), phrase)
                for train_parent, reason in training[domain]
            ):
                continue
            groups.add(parent)
            bucket.append(
                {
                    "benchmark": "support",
                    "domain": domain,
                    "id": f"support/{domain}/{key}",
                    "task_id": key,
                    "group": sha(["tau2", domain, parent]),
                    "official_split": "test",
                    "revision": REV,
                }
            )
            signatures[bucket[-1]["id"]] = (fields, phrase)
        left, right = partitions(bucket, signatures, count)
        compare.extend(left)
        blind.extend(right)
        reserved[domain] = [signatures[row["id"]] for row in left + right]
    raw = (AREAL / "tau2_rl_train.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != RL_SHA:
        raise ValueError("AReaL RL pool digest mismatch")
    allowed, excluded = [], []
    for row in map(json.loads, raw.splitlines()):
        domain = row["id"].split("_")[0]
        fields, phrase = keys(domain, row)
        overlaps = any(fields & other or same_request(phrase, p) for other, p in reserved[domain])
        (excluded if overlaps else allowed).append(row["id"])
    if len(set(allowed + excluded)) != 1982:
        raise ValueError("AReaL RL task IDs changed")
    write(
        PHASE / "tau2-rl-reservation.json",
        {
            "source_revision": AREAL_REV,
            "source_sha256": RL_SHA,
            "panel_digest": sha(compare + blind),
            "allowed_after_eval_filter": sorted(allowed),
            "excluded_for_eval_overlap": sorted(excluded),
        },
    )
    return compare, blind


def model_identity(url, model):
    parts = urlsplit(url)
    if (
        parts.scheme != "http"
        or parts.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parts.path.rstrip("/") != "/v1"
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
    ):
        raise ValueError("Use a loopback HTTP /v1 endpoint for both τ² participants.")
    with urlopen(url.rstrip("/") + "/models", timeout=10) as response:  # noqa: S310
        models = json.load(response)["data"]
    info = next((m for m in models if m["id"] == model), None)
    if info is None:
        raise ValueError(f"Endpoint does not serve {model}")
    if info.get("max_model_len") and info["max_model_len"] < 131072:
        raise ValueError(f"Serve {model} with a context window of at least 131072 tokens.")
    return {k: info[k] for k in ("id", "root", "max_model_len") if k in info}


def _guided_agents(registry, domains, version):
    from tau2.agent.llm_agent import LLMAgent

    if __package__ == "competition.gemma12b.agents":
        from ..mixed_rl import support_prompt
    else:
        from mixed_rl import support_prompt

    if version not in support_prompt.SUPPORT_ROLE_GUIDANCE_VERSIONS:
        raise ValueError(f"Unknown support evaluation prompt {version!r}")

    def register(domain):
        name = f"halo_support_{domain}_{version}"
        if name not in registry.get_agents():
            class GuidedAgent(LLMAgent):
                def __init__(self, tools, domain_policy, llm=None, llm_args=None):
                    policy = support_prompt.support_agent_policy(domain_policy, tools, domain, version)
                    super().__init__(tools=tools, domain_policy=policy, llm=llm, llm_args=llm_args)

            registry.register_agent(GuidedAgent, name=name)
        return name

    return {domain: register(domain) for domain in domains}, support_prompt.guidance_identity(version)


def run(args, *, panel=None, seed=42, customer_max_tokens=MAX_TOKENS, support_role_guidance=False):
    # Upstream normally reads the nearest .env and has provider defaults. Both actors have explicit local URLs.
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    os.environ["TAU2_DATA_DIR"] = str(UPSTREAM / "data")
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    from tau2.registry import registry
    from tau2.run import get_tasks, run_task
    from tau2.user.user_simulator import UserSimulator

    class ConfirmationUser(UserSimulator):
        def set_seed(self, seed):
            # The native harness forwards the candidate seed to both actors. Keep the customer fixed.
            super().set_seed(42)

        @property
        def global_simulation_guidelines(self):
            return super().global_simulation_guidelines + "\n\n" + CUSTOMER_GUIDELINES_ADDITION

        def generate_next_message(self, message, state):
            history_size = len(state.messages)
            response, state = super().generate_next_message(message, state)
            if response.has_text_content() or response.tool_calls:
                return response, state

            # The pinned simulator appends both the input and the blank response.
            # Retry from the original history with the same visible output budget.
            del state.messages[history_size:]
            finish_reason = (response.raw_data or {}).get("finish_reason")
            print(f"τ² customer returned an empty turn (finish_reason={finish_reason}); retrying without thinking.", flush=True)
            original_args = self.llm_args
            extra = original_args.get("extra_body", {})
            template = extra.get("chat_template_kwargs", {})
            self.llm_args = {
                **original_args,
                "extra_body": {**extra, "chat_template_kwargs": {**template, "enable_thinking": False}},
            }
            try:
                response, state = super().generate_next_message(message, state)
            finally:
                self.llm_args = original_args
            if not (response.has_text_content() or response.tool_calls):
                del state.messages[history_size:]
                finish_reason = (response.raw_data or {}).get("finish_reason")
                raise RuntimeError(f"τ² customer returned an empty turn after recovery (finish_reason={finish_reason})")
            return response, state

    customer_id = "halo_confirmation_user"
    if customer_id not in registry.get_users():
        registry.register_user(ConfirmationUser, name=customer_id)

    rows = prepare()[0] if panel is None else panel
    counts = COUNTS if panel is None else Counter(r["domain"] for r in rows)
    agents, prompt_identity = _guided_agents(registry, counts, support_role_guidance) if support_role_guidance else ({}, None)
    base_url = args.base_url.rstrip("/")
    user_url = os.environ.get("HALO_TAU2_USER_BASE_URL", "http://127.0.0.1:8001/v1").rstrip("/")
    user_model = os.environ.get("HALO_TAU2_USER_MODEL", "gemma-base")
    common = {"api_key": "local", "max_tokens": MAX_TOKENS, "num_retries": 0}
    settings = {
        "agent": {
            **common,
            "api_base": base_url,
            "temperature": 1.0,
            "top_p": 0.95,
            "extra_body": {"top_k": 64, "chat_template_kwargs": {"enable_thinking": True}},
        },
        "simulator": {
            **common,
            "max_tokens": customer_max_tokens,
            "api_base": user_url,
            "temperature": 0.0,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
        },
    }
    if panel is not None:
        settings["agent"]["caching"] = False
    protocol = {
        "panel_digest": sha(rows),
        "harness_sha": REV,
        "runner_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "agent": model_identity(base_url, args.model),
        "simulator": model_identity(user_url, user_model),
        "checkpoint_sha256": os.environ["HALO_EVAL_CHECKPOINT_SHA256"],
        "simulator_base_revision": "43c9d014b231474fa7212dbb48a762566c2b255d",
        "customer_guidelines_addition": CUSTOMER_GUIDELINES_ADDITION,
        "customer_empty_turn_recovery": CUSTOMER_EMPTY_TURN_RECOVERY,
        "llm_args": settings,
        "workers": args.workers,
        "max_steps": 200,
        "max_errors": 10,
        "trials": 1,
        "seed": seed,
    }
    if prompt_identity is not None:
        protocol["support_agent_prompt"] = prompt_identity
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "support.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = args.output / "support-protocol.json"
        if manifest.exists():
            if read(manifest) != protocol:
                raise ValueError("Support protocol or weights changed. Choose a new output directory.")
        elif prompt_identity is not None and (
            (args.output / "scores.json").exists() or any((args.output / "support-trials").glob("*.json"))
        ):
            raise ValueError("Existing support scores or trials require their original protocol.")
        write(manifest, protocol)

        def episode(domain, task, key):
            path = args.output / "support-trials" / f"{sha(key)}.json"
            if not path.exists():
                result = run_task(
                    domain=domain,
                    task=task,
                    agent=agents.get(domain, "llm_agent"),
                    user=customer_id,
                    llm_agent=f"openai/{args.model}",
                    llm_args_agent=dict(settings["agent"]),
                    llm_user=f"openai/{user_model}",
                    llm_args_user=dict(settings["simulator"]),
                    max_steps=200,
                    max_errors=10,
                    seed=seed,
                )
                if result.termination_reason.value == "user_error":
                    raise RuntimeError(f"Simulator failure on {key}; retry with a working simulator.")
                write(path, result.model_dump(mode="json"))
            trial = read(path)
            reward = trial["reward_info"]["reward"]
            if trial["task_id"] != task.id or reward not in (0, 1):
                raise ValueError(f"Invalid official reward for {key}")
            return key, domain, int(reward)

        scores, totals = {}, Counter()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = []
            for domain, count in counts.items():
                selected = [row for row in rows if row["domain"] == domain]
                expected = {row["task_id"]: row["id"] for row in selected}
                splits = {row.get("official_split", "test") for row in selected}
                if len(expected) != count:
                    raise ValueError("Unexpected τ² panel count")
                if len(splits) != 1:
                    raise ValueError(f"Mixed τ² evaluation splits for {domain}")
                jobs.extend(
                    pool.submit(episode, domain, task, expected[task.id])
                    for task in get_tasks(domain, splits.pop(), list(expected))
                )
            for job in as_completed(jobs):
                key, domain, outcome = job.result()
                scores[key] = outcome
                totals[domain] += outcome
                print(f"τ² {len(scores)}/{len(rows)} {key} score={outcome}", flush=True)
        if set(scores) != {r["id"] for r in rows}:
            raise ValueError("Incomplete τ² results")
        metrics = {d: totals[d] / n for d, n in counts.items()}
        metrics["macro_success_at_1"] = sum(metrics.values()) / len(counts)
        write(args.output / "scores.json", {"scores": scores, "metrics": metrics})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("prepare")
    cmd = subs.add_parser("run")
    cmd.add_argument("--workers", type=int, choices=range(1, 49), default=16, metavar="1..48")
    cmd.add_argument("--base-url", required=True)
    cmd.add_argument("--model", required=True)
    cmd.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    if options.action == "prepare":
        print("Prepared support compare/blind:", [len(part) for part in prepare()])
    else:
        run(options)
