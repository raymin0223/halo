"""Local App and Research episodes with native Gemma tool use and exact policy replay."""

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from competition.gemma12b.mixed_rl.app_program import app_program
from competition.gemma12b.mixed_rl.app_reward import start_app
from competition.gemma12b.mixed_rl.length_reward import MAX_OUTPUT_TOKENS
from competition.gemma12b.mixed_rl.oprd_replay import capture_student_turn
from competition.gemma12b.mixed_rl.research import PaperSearch
from competition.gemma12b.mixed_rl.research_assets import OUT


def tool(name, description, key):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {key: {"type": "string"}},
                "required": [key],
                "additionalProperties": False,
            },
        },
    }


APP_TOOL = tool("python", "Run a Python cell against the simulated app. Print results to inspect them.", "code")
RESEARCH_TOOLS = [
    tool("search", "Search paper titles and abstracts. Returns paper IDs and titles.", "query"),
    tool("read", "Read the title and abstract of one paper by its ID.", "paper_id"),
]
APP_API = {
    "awm": "apis.list() lists HTTP routes. apis.describe(path, method) describes an operation. "
    "apis.request(method, path, params=None, body=None) returns status and body.",
    "tasksync": "apis.list() lists callable tools. apis.describe(name) describes a tool. "
    "apis.call(name, **arguments) executes it.",
}


def student_chat(client, student, messages, tools, seed):
    """Return the assistant's public message, finish reason and the untouched engine token evidence."""
    alias, url = student
    if urlsplit(url).scheme != "http" or urlsplit(url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("The rollout student must be a local HTTP endpoint")
    response = client.post(
        url.rstrip("/") + "/chat/completions",
        json={
            "model": alias,
            "messages": messages,
            "tools": tools,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "seed": seed,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "chat_template_kwargs": {"enable_thinking": True},
            "logprobs": True,
            "top_logprobs": 0,
            "return_token_ids": True,
            "return_tokens_as_token_ids": True,
        },
    )
    if response.status_code == 400:
        error = response.json().get("error", {})
        if (
            error.get("code") == "context_length_exceeded"
            or "maximum context length" in str(error.get("message", "")).lower()
        ):
            return None
    response.raise_for_status()
    data = response.json()
    if data["model"] != alias:
        raise ValueError("Unexpected student checkpoint or depth")
    native = capture_student_turn(data, top_k=-1, top_p=1.0, logprobs_mode="processed_logprobs")
    choice = data["choices"][0]
    if choice["finish_reason"] not in {"stop", "tool_calls", "length"}:
        raise RuntimeError(f"Student generation failed: {choice['finish_reason']}")
    message = {
        k: v
        for k, v in choice["message"].items()
        if k in {"role", "content", "reasoning", "reasoning_content", "tool_calls"} and v is not None
    }
    return message, choice["finish_reason"], native


def run_tool_domain(row, student, seed, episode_dir: Path):
    """Generate one complete on-policy trajectory; the native grader consumes the returned evidence."""
    path = Path(episode_dir).resolve()
    with ExitStack() as stack:
        if row["domain"] == "app":
            start_app(row, path)
            system = (
                "Complete the user's task in the simulated app using the python tool. "
                + APP_API[row["source"]]
                + " Each cell has a fresh Python namespace. Workspace files and app state persist. "
                "Inspect results, then return the requested answer as your final message."
            )
            tools = [APP_TOOL]
            actions = {"python": ("code", lambda code: app_program(row, path, code))}
            limit = 50
        elif row["domain"] == "research":
            papers = PaperSearch(OUT / "papers.sqlite3")
            stack.callback(papers.close)
            system = (
                "Use the local paper index to answer the user. Return only the requested answer as your final message."
            )
            tools = RESEARCH_TOOLS
            actions = {"search": ("query", papers.search), "read": ("paper_id", papers.read)}
            limit = 20
        else:
            raise ValueError("Expected an App or Research problem")
        client = stack.enter_context(httpx.Client(timeout=3600, trust_env=False))
        messages = [{"role": "system", "content": system}, {"role": "user", "content": row["prompt"]}]
        turns, answer = [], ""
        for step in range(limit):
            turn_seed = int.from_bytes(hashlib.sha256(f"{seed}/{step}".encode()).digest()[:4], "big")
            reply = student_chat(client, student, messages, tools, turn_seed)
            if reply is None:
                if not turns:
                    raise ValueError("Initial prompt exceeds the serving context")
                break
            message, finish, native = reply
            turns.append(native)
            if finish == "length":
                break
            calls = message.get("tool_calls") or []
            if not calls:
                answer = message.get("content", "").strip()
                break
            messages.append(message)
            for call in calls:
                fn = call["function"]
                name = fn["name"]
                action = actions.get(name)
                try:
                    args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
                except ValueError:
                    args = None
                if not isinstance(args, dict):
                    # Gemma's template requires mapping arguments even for rejected calls.
                    fn["arguments"] = "{}"
                    args = {}
                if action and set(args) == {action[0]} and isinstance(args[action[0]], str):
                    try:
                        result = action[1](args[action[0]])
                    except ValueError as exc:
                        # The broker rejects oversized cells and calls outside its public action interface.
                        result = {"error": str(exc)}
                else:
                    result = {"error": "Unknown tool or invalid arguments. Use the supplied function schema."}
                observation = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
                messages.append({"role": "tool", "tool_call_id": call["id"], "name": name, "content": observation})
    return {
        "episode_dir": str(path),
        "final_answer": answer,
        "assistant_output_tokens": [len(turn["token_ids"]) for turn in turns],
        "student_turns": turns,
    }
