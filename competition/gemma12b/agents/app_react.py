"""Render the pinned AppWorld Python ReAct demonstration and run one local trajectory."""

import hashlib
import json
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
from urllib.request import urlopen

if __package__:
    from .app import OUTPUT, STORE, generate
else:
    from app import OUTPUT, STORE, generate

REVISION = "a072b7a86e7c1d5b1d7175659d750ebb9b79f10a"
PROMPT_SHA256 = "c41f7852217d46586047a38f68e88b827cb9dcbe624e9651f9db8301547a534b"
PROMPT_URL = f"https://raw.githubusercontent.com/StonyBrookNLP/appworld/{REVISION}/experiments/prompts/react_code_agent/instructions.txt"
MAX_STEPS = 50
APPWORLD_PROMPTS = {
    "fixed": "f348738877a8752042023a66771532b984e3f544b083d69be84cd13ceeb77cea",
    "original": PROMPT_SHA256,
}
DEFAULT_APPWORLD_MODE = "fixed"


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


def episode_prompt(mode=DEFAULT_APPWORLD_MODE):
    """Correct only the verified demonstration, before inserting any task-specific text."""
    if mode not in APPWORLD_PROMPTS:
        raise ValueError(f"Unknown AppWorld mode: {mode}")
    prompt = prepare_prompt().read_text(encoding="utf-8")
    if mode == "original":
        return prompt

    # The API examples in the upstream prompt predate the pinned AppWorld bundle.
    docs = json.loads((STORE / "data/api_docs/standard/spotify.json").read_bytes())
    for name in ("login", "show_playlist_library"):
        start = prompt.index('{\n "app_name": "spotify",\n "api_name": "' + name + '"')
        end = prompt.index("\n```", start)
        # show_api_doc exposes app-relative paths and only these public fields.
        example = {key: docs[name][key] for key in json.loads(prompt[start:end])}
        example["path"] = example["path"].removeprefix("/spotify")
        prompt = prompt[:start] + json.dumps(example, indent=1) + prompt[end:]

    replacements = (
        ('"login : Login to your account."', '{"name": "login", "description": "Login to your account."}'),
        ('"logout : Logout from your account."', '{"name": "logout", "description": "Logout from your account."}'),
        (
            '"show_account_passwords : Show your supervisor\'s account passwords."',
            '{"name": "show_account_passwords", "description": "Show your supervisor\'s app account passwords."}',
        ),
        ("Search or show a list of playlists in your playlist library.", docs["show_playlist_library"]["description"]),
        (
            '[account_password["account_name"] == "spotify" for account_password in passwords][0]["password"]',
            'next(account["password"] for account in passwords if account["account_name"] == "spotify")',
        ),
        ("print(login_result)", 'spotify_access_token = login_result["access_token"]\nprint(login_result)'),
        ("while page_index < 10:", "while True:"),
        ("`datetime.now()`", "`datetime.datetime.now()`"),
    )
    for old, new in replacements:
        if prompt.count(old) != 1:
            raise ValueError("Unexpected AppWorld demonstration format")
        prompt = prompt.replace(old, new)
    if hashlib.sha256(prompt.encode()).hexdigest() != APPWORLD_PROMPTS[mode]:
        raise ValueError("AppWorld demonstration or public Spotify API schema changed")
    return prompt


def initial_messages(prompt, task):
    """Match upstream initialize() and text_to_messages(), preserving all demonstration turns."""
    from jinja2 import Template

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


def run_episode(
    world,
    args,
    session,
    task_id,
    *,
    max_steps=MAX_STEPS,
    max_episode_output_tokens=None,
    on_step=None,
    stop_after_feedback=False,
    generate_fn=generate,
    appworld_mode=DEFAULT_APPWORLD_MODE,
):
    """Run a single trajectory with a sealed world. Transport errors propagate without a score."""
    endpoint = urlparse(args.base_url)
    if endpoint.scheme != "http" or endpoint.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("AppWorld ReAct expects a loopback HTTP model server.")
    if not 1 <= max_steps <= MAX_STEPS:
        raise ValueError(f"AppWorld ReAct accepts 1 to {MAX_STEPS} steps.")
    if stop_after_feedback and max_steps < 2:
        raise ValueError("A feedback smoke needs at least two model calls.")
    if max_episode_output_tokens is not None and (
        type(max_episode_output_tokens) is not int or max_episode_output_tokens < 1
    ):
        raise ValueError("AppWorld episode output budget must be a positive integer.")
    started = monotonic()
    prompt = episode_prompt(appworld_mode)
    messages = initial_messages(prompt, world.prompt_data)
    demo_count = len(messages)
    trace = []
    remaining = max_episode_output_tokens
    reason = "turn_limit"
    for step in range(max_steps):
        step_started = monotonic()
        previous = trace[-1] if trace else None
        replayed = previous is not None and messages[-1] == {
            "role": "user",
            "content": feedback(previous["observation"]),
        }
        request_digest = hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()
        generation_budget = {} if remaining is None else {"max_tokens": min(OUTPUT, remaining)}
        completion = generate_fn(session, args, messages, task_id, step, **generation_budget)
        if completion is None:
            reason = "context_limit"
            break
        answer, finish, usage = completion
        if remaining is not None:
            generated = (usage or {}).get("completion_tokens")
            if type(generated) is not int or not 0 <= generated <= generation_budget["max_tokens"]:
                raise ValueError("Invalid AppWorld completion-token usage for the requested budget.")
            remaining -= generated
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
        if remaining == 0:
            reason = "episode_token_limit"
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
    result = {
        "id": task_id,
        "appworld_mode": appworld_mode,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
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
    if remaining is not None:
        result["output_tokens"] = max_episode_output_tokens - remaining
    return result
