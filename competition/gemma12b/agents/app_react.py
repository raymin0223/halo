"""Render the pinned AppWorld Python ReAct demonstration and run one local trajectory."""

import hashlib
import json
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
from urllib.request import urlopen

from app import STORE, generate
from jinja2 import Template

REVISION = "a072b7a86e7c1d5b1d7175659d750ebb9b79f10a"
PROMPT_SHA256 = "c41f7852217d46586047a38f68e88b827cb9dcbe624e9651f9db8301547a534b"
PROMPT_URL = f"https://raw.githubusercontent.com/StonyBrookNLP/appworld/{REVISION}/experiments/prompts/react_code_agent/instructions.txt"
MAX_STEPS = 50


def prepare_prompt():
    """Return the verified upstream prompt path; concurrent initial downloads are atomic."""
    location = STORE / "react-a072b7a" / "instructions.txt"
    if not location.exists():
        location.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(PROMPT_URL, timeout=30) as response:
            content = response.read(32_768)
        if hashlib.sha256(content).hexdigest() != PROMPT_SHA256:
            raise ValueError("Unexpected upstream AppWorld ReAct prompt bytes.")
        with TemporaryDirectory(dir=location.parent) as stage:
            temporary = Path(stage) / location.name
            temporary.write_bytes(content)
            temporary.replace(location)
    if hashlib.sha256(location.read_bytes()).hexdigest() != PROMPT_SHA256:
        raise ValueError(f"AppWorld ReAct prompt checksum mismatch: {location}")
    return location


def initial_messages(prompt, task):
    """Match upstream initialize() and text_to_messages(), preserving all demonstration turns."""
    apps = [{"name": name, "description": desc} for name, desc in task["app_descriptions"].items()]
    rendered = Template(prompt.lstrip()).render(
        instruction=task["instruction"], main_user=task["main_user"], app_descriptions=json.dumps(apps, indent=1)
    )
    parts = re.split(r"(USER|ASSISTANT|SYSTEM):\n", rendered + "\n\n", flags=re.I)
    if parts[0] or len(parts) < 3:
        raise ValueError("The ReAct prompt must start with a role marker.")
    return [{"role": role.lower(), "content": content} for role, content in zip(parts[1::2], parts[2::2], strict=True)]


def extract_action(text):
    """Upstream ignore_multiple_calls=True takes the first complete fence, or repairs a last partial fence."""
    complete = re.search(r"```python\n(.*?)```", text, re.S)
    if complete:
        return complete[1].strip(), text[: complete.end()]
    partial = re.match(r".*```python\n(.*)", text, re.S)
    if partial:
        return partial[1].strip(), text + ("" if text.endswith("\n") else "\n") + "```"
    return "", text


def feedback(observation):
    ending = "" if observation.endswith("\n") else "\n"
    return "Output:\n```\n" + observation + ending + "```\n\n"


def monotonic():
    # AppWorld freezes time.monotonic() to its simulated task clock.
    return time.clock_gettime(time.CLOCK_MONOTONIC)


def run_episode(world, args, session, task_id, *, max_steps=MAX_STEPS, on_step=None, stop_after_feedback=False):
    """Run a single trajectory with a sealed world. Transport errors propagate without a score."""
    endpoint = urlparse(args.base_url)
    if endpoint.scheme != "http" or endpoint.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("AppWorld ReAct expects a loopback HTTP model server.")
    if not 1 <= max_steps <= MAX_STEPS:
        raise ValueError(f"AppWorld ReAct accepts 1 to {MAX_STEPS} steps.")
    if stop_after_feedback and max_steps < 2:
        raise ValueError("A feedback smoke needs at least two model calls.")
    started = monotonic()
    messages = initial_messages(prepare_prompt().read_text(encoding="utf-8"), world.prompt_data)
    demo_count = len(messages)
    trace = []
    reason = "turn_limit"
    for step in range(max_steps):
        step_started = monotonic()
        previous = trace[-1] if trace else None
        replayed = previous is not None and messages[-1] == {
            "role": "user",
            "content": feedback(previous["observation"]),
        }
        request_digest = hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()
        completion = generate(session, args, messages, task_id, step)
        if completion is None:
            reason = "context_limit"
            break
        answer, finish, usage = completion
        code, history_answer = extract_action(answer)
        observation = world.execute(code)
        entry = {
            "step": step + 1,
            "answer": answer,
            "history_answer": history_answer + "\n\n",
            "finish_reason": finish,
            "usage": usage,
            "code": code,
            "executed": bool(code),
            "execution_error": observation.startswith("Execution failed."),
            "observation": observation,
            "previous_feedback_in_request": replayed,
            "observation_replayed": bool(replayed and previous["executed"] and not previous["execution_error"]),
            "request_messages": len(messages),
            "request_sha256": request_digest,
            "elapsed_seconds": round(monotonic() - step_started, 3),
        }
        trace.append(entry)
        if on_step is not None:
            on_step(entry)
        if world.task_completed():
            reason = "task_completed"
            break
        if stop_after_feedback and entry["observation_replayed"]:
            reason = "smoke_feedback_verified"
            break
        messages.extend(
            [
                {"role": "assistant", "content": entry["history_answer"]},
                {"role": "user", "content": feedback(observation)},
            ]
        )
    tracker = world.evaluate()
    if not tracker.num_tests or tracker.total_count != tracker.num_tests:
        raise RuntimeError(f"Incomplete official AppWorld evaluation for {task_id}.")
    return {
        "id": task_id,
        "stop_reason": reason,
        "score": int(tracker.success),
        "num_tests": tracker.num_tests,
        "passed_tests": tracker.pass_count,
        "official_requirements": {
            "passed": [test["requirement"] for test in tracker.passes],
            "failed": [test["requirement"] for test in tracker.failures],
        },
        "trace": trace,
        "steps": len(trace),
        "executed_blocks": sum(item["executed"] for item in trace),
        "empty_responses": sum(not item["answer"].strip() for item in trace),
        "length_stops": sum(item["finish_reason"] == "length" for item in trace),
        "initial_messages": demo_count,
        "elapsed_seconds": round(monotonic() - started, 3),
    }
