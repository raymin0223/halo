"""Local App and Research episodes with native Gemma tool use and exact policy replay."""

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from competition.gemma12b.mixed_rl import appworld_native
from competition.gemma12b.mixed_rl.app_program import app_program
from competition.gemma12b.mixed_rl.app_reward import start_app
from competition.gemma12b.mixed_rl.length_reward import MAX_OUTPUT_TOKENS
from competition.gemma12b.mixed_rl.oprd_replay import capture_student_turn
from competition.gemma12b.mixed_rl.research import (
    CITATION_CALL_TOKENS,
    CITATION_EPISODE_TOKENS,
    GROUNDED_SPAN_MODE,
    CitationSearch,
    PaperSearch,
    uses_research_sections,
)
from competition.gemma12b.mixed_rl.research_assets import OUT

TASKSYNC_MAX_EPISODE_OUTPUT_TOKENS = 64_000


def tool(name, description, *keys):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {key: {"type": "string"} for key in keys},
                "required": list(keys),
                "additionalProperties": False,
            },
        },
    }


APP_TOOL = tool("python", "Run a Python cell against the simulated app. Print results to inspect them.", "code")
RESEARCH_TOOLS = [
    tool("search", "Search paper titles and abstracts. Returns paper IDs and titles.", "query"),
    tool("read", "Read the title and abstract of one paper by its ID.", "paper_id"),
]
CITATION_TOOLS = [
    RESEARCH_TOOLS[0],
    tool("get_references", "List the papers cited by this paper. Returns paper IDs and titles.", "paper_id"),
    tool("list_sections", "List the exact section names available to read for this paper.", "paper_id"),
    tool("read_section", "Read the named section of this paper.", "paper_id", "section"),
    tool("submit_answer", "Submit a single short answer. This ends the episode.", "answer"),
]
GROUNDED_SPAN_TOOLS = [
    tool("search", "Search the local collection and return document IDs and titles.", "query"),
    tool("list_sections", "List the sections of a document.", "paper_id"),
    tool("read_section", "Read the text of a section.", "paper_id", "section"),
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Submit a JSON array of exact answer spans. For one span, use a one-item array.",
            "parameters": {
                "type": "object",
                "properties": {"spans": {"type": "array", "items": {"type": "string"}, "minItems": 1}},
                "required": ["spans"],
                "additionalProperties": False,
            },
        },
    },
]
GROUNDED_SPAN_SYSTEM = (
    "Answer using the local document tools. Search or list sections to locate evidence, "
    "and read the relevant sections before submitting. Submit only the exact answer "
    "span or spans, in the order requested by the question. Use one array element per "
    "span, with no explanation. Call submit_answer when ready."
)
APP_API = {
    "awm": "apis.list() lists HTTP routes. apis.describe(path, method) describes an operation. "
    "apis.request(method, path, params=None, body=None) returns status and body.",
    "tasksync": "apis.list() lists callable tools. apis.describe(name) describes a tool. "
    "apis.call(name, **arguments) executes it.",
}


def student_chat(client, student, messages, tools, seed, *, max_tokens=MAX_OUTPUT_TOKENS, count_prompt_cache=False):
    """Return the assistant's public message, finish reason and the untouched engine token evidence."""
    alias, url = student
    if urlsplit(url).scheme != "http" or urlsplit(url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("The rollout student must be a local HTTP endpoint")
    payload = {
        "model": alias,
        "messages": messages,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": -1,
        "seed": seed,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": True},
        "logprobs": True,
        "top_logprobs": 0,
        "return_token_ids": True,
        "return_tokens_as_token_ids": True,
    }
    if tools:
        payload["tools"] = tools
    response = client.post(url.rstrip("/") + "/chat/completions", json=payload)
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
    if count_prompt_cache:
        usage = data["usage"]
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0
        if type(cached) is not int or cached < 0:
            raise ValueError("Invalid cached prompt token count")
        native["cached_prompt_tokens"] = min(cached, len(native["prompt_token_ids"]))
    choice = data["choices"][0]
    if choice["finish_reason"] not in {"stop", "tool_calls", "length"}:
        raise RuntimeError(f"Student generation failed: {choice['finish_reason']}")
    message = {
        k: v
        for k, v in choice["message"].items()
        if k in {"role", "content", "reasoning", "reasoning_content", "tool_calls"} and v is not None
    }
    return message, choice["finish_reason"], native


def research_submission(arguments, *, span_mode):
    if not isinstance(arguments, dict):
        return None
    if span_mode:
        spans = arguments.get("spans")
        if arguments.keys() == {"spans"} and isinstance(spans, list) and spans and all(
            isinstance(span, str) and span.strip() for span in spans
        ):
            return spans
    else:
        answer = arguments.get("answer")
        if arguments.keys() == {"answer"} and isinstance(answer, str) and answer.strip():
            return answer.strip()
    return None


def run_tool_domain(
    row,
    student,
    seed,
    episode_dir: Path,
    *,
    citation_total_tokens=None,
    appworld_max_episode_output_tokens=None,
    tasksync_max_episode_output_tokens=None,
):
    """Generate one complete on-policy trajectory; the native grader consumes the returned evidence."""
    if row["domain"] == "app" and row["source"] == appworld_native.SOURCE:
        return appworld_native.run(
            row, student, seed, episode_dir, max_episode_output_tokens=appworld_max_episode_output_tokens
        )
    tasksync_limit = tasksync_max_episode_output_tokens if row.get("source") == "tasksync" else None
    path = Path(episode_dir).resolve()
    citation = None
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
            actions = {"python": (("code",), lambda code: app_program(row, path, code))}
            limit = 50
        elif uses_research_sections(row):
            citation = CitationSearch(row["private"]["citation_fixture"])
            actions = {
                "search": (("query",), citation.search),
                "list_sections": (("paper_id",), citation.sections),
                "read_section": (("paper_id", "section"), citation.read_section),
            }
            if row["metadata"]["reward_mode"] == GROUNDED_SPAN_MODE:
                system, tools = GROUNDED_SPAN_SYSTEM, GROUNDED_SPAN_TOOLS
            else:
                system = (
                    "Answer the question using the local paper collection. Follow citations and read the evidence. "
                    "When ready, call submit_answer with only the requested value or name."
                )
                tools = CITATION_TOOLS
                actions["get_references"] = (("paper_id",), citation.references)
            limit = 20
        elif row["domain"] == "research":
            papers = PaperSearch(OUT / "papers.sqlite3")
            stack.callback(papers.close)
            system = (
                "Use the local paper index to answer the user. Return only the requested answer as your final message."
            )
            tools = RESEARCH_TOOLS
            actions = {"search": (("query",), papers.search), "read": (("paper_id",), papers.read)}
            limit = 20
        else:
            raise ValueError("Expected an App or Research problem")
        client = stack.enter_context(httpx.Client(timeout=3600, trust_env=False))
        messages = [{"role": "system", "content": system}, {"role": "user", "content": row["prompt"]}]
        turns, answer, generated = [], "", 0
        span_mode = row.get("metadata", {}).get("reward_mode") == GROUNDED_SPAN_MODE
        count_total = citation is not None and citation_total_tokens is not None
        total_tokens = 0
        stop = "turn_limit"
        for step in range(limit):
            turn_seed = int.from_bytes(hashlib.sha256(f"{seed}/{step}".encode()).digest()[:4], "big")
            budget = MAX_OUTPUT_TOKENS
            if tasksync_limit is not None:
                budget = min(budget, tasksync_limit - generated)
            elif citation is not None and not count_total:
                budget = min(CITATION_CALL_TOKENS, CITATION_EPISODE_TOKENS - generated)
                if budget <= 0:
                    stop = "episode_token_limit"
                    break
            reply = student_chat(
                client, student, messages, tools, turn_seed, max_tokens=budget, count_prompt_cache=count_total
            )
            if reply is None:
                if not turns:
                    raise ValueError("Initial prompt exceeds the serving context")
                stop = "context_limit"
                break
            message, finish, native = reply
            turns.append(native)
            output_tokens = len(native["token_ids"])
            if tasksync_limit is not None and output_tokens > budget:
                raise ValueError("TaskSync student exceeded its requested output budget")
            generated += output_tokens
            if count_total:
                total_tokens += len(native["prompt_token_ids"]) - native["cached_prompt_tokens"] + output_tokens
                # AgentHop accounts for the full reply before processing its tool calls.
                if total_tokens > citation_total_tokens:
                    stop = "episode_token_limit"
                    break
            if finish == "length":
                stop = "episode_token_limit" if generated == tasksync_limit else "call_token_limit"
                break
            calls = message.get("tool_calls") or []
            if not calls:
                if citation is None:
                    answer = message.get("content", "").strip()
                    stop = "answered"
                    break
                reminder = (
                    "Use the tools to read evidence, then call submit_answer with the exact spans."
                    if span_mode else "Submit the short answer with submit_answer."
                )
                messages.extend([message, {"role": "user", "content": reminder}])
                continue
            messages.append(message)
            for call in calls:
                fn = call["function"]
                name = fn["name"]
                action = actions.get(name)
                try:
                    args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
                except (TypeError, ValueError):
                    args = None
                if not isinstance(args, dict):
                    # Gemma's template requires mapping arguments even for rejected calls.
                    fn["arguments"] = "{}"
                    args = {}
                if citation is not None and name == "submit_answer" and len(calls) == 1:
                    submission = research_submission(args, span_mode=span_mode)
                    if submission is not None:
                        answer = submission
                        stop = "submitted"
                        break
                if action and set(args) == set(action[0]) and all(isinstance(args[key], str) for key in action[0]):
                    try:
                        result = action[1](*(args[key] for key in action[0]))
                    except ValueError as exc:
                        # The broker rejects oversized cells and calls outside its public action interface.
                        result = {"error": str(exc)}
                else:
                    result = {"error": "Unknown tool or invalid arguments. Use the supplied function schema."}
                observation = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
                messages.append({"role": "tool", "tool_call_id": call["id"], "name": name, "content": observation})
            if stop == "submitted":
                break
            if generated == tasksync_limit:
                stop = "episode_token_limit"
                break
    return {
        "episode_dir": str(path),
        "final_answer": answer,
        "assistant_output_tokens": [len(turn["token_ids"]) for turn in turns],
        "student_turns": turns,
        **({"section_reads": citation.section_reads, "stop_reason": stop} if citation is not None else {}),
        **({"citation_total_tokens": citation_total_tokens, "total_tokens_used": total_tokens} if count_total else {}),
        **({"max_episode_output_tokens": tasksync_limit, "stop_reason": stop} if tasksync_limit is not None else {}),
    }
