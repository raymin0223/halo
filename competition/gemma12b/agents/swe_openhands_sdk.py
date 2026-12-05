"""Run one OpenHands conversation against a sealed SWE repository fixture.

run_issue returns turns (SDK iterations entered), stop_reason, status, read_files
(successful explicit reads only), and the path to the recorded events. The caller
owns the guest and derives the authoritative edited files from its final diff.
"""

import asyncio
import json
import math
import os
import shlex
import time
from contextlib import closing
from importlib.metadata import version
from inspect import getfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import urlparse
from uuid import uuid4

import requests
from pydantic import Field, PrivateAttr, SecretStr

# LiteLLM ships its price table. Avoid remote lookups for the local model alias.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
from openhands.sdk import LLM, Action, Agent, Conversation, Observation, ToolDefinition  # noqa: E402
from openhands.sdk.tool import Tool, ToolExecutor, register_tool  # noqa: E402

SDK_VERSION = "1.66.0"
CONTEXT = 262144
OUTPUT = 32768
MAX_ITERATIONS = 50
WALL_SECONDS = 4 * 3600
MAX_OBSERVATION_CHARS = 24000
_BINDINGS = {}
_LOCK = Lock()


class TerminalAction(Action):
    command: str = Field(min_length=1, description="Shell command in the isolated repository.")
    timeout: int = Field(default=120, ge=1, le=120, description="Maximum command runtime in seconds.")


class ReadFileAction(Action):
    path: str = Field(min_length=1, description="A file path relative to the repository root.")
    start_line: int = Field(default=1, ge=1, description="First line to read, inclusive.")
    end_line: int | None = Field(default=None, ge=1, description="Last line, inclusive. Defaults to 200 lines.")


class GuestObservation(Observation):
    """A tool result from the isolated checkout."""


class TracedAgent(Agent):
    """Use the SDK's agent policy unchanged while counting actual controller iterations."""

    _turns: int = PrivateAttr(default=0)

    @property
    def prompt_dir(self):
        return str(Path(getfile(Agent)).parent / "prompts")

    async def astep(self, *args, **kwargs):
        self._turns += 1
        return await super().astep(*args, **kwargs)


def bounded_text(text):
    if len(text) <= MAX_OBSERVATION_CHARS:
        return text
    half = MAX_OBSERVATION_CHARS // 2
    return text[:half] + "\n...[output truncated]...\n" + text[-half:]


class GuestExecutor(ToolExecutor):
    def __init__(self, run):
        self.run = run

    def __call__(self, action, conversation=None):
        read = isinstance(action, ReadFileAction)
        if read:
            path = PurePosixPath(action.path)
            end = action.end_line if action.end_line is not None else action.start_line + 199
            if path.is_absolute() or ".." in path.parts or not path.parts or "\0" in action.path:
                return GuestObservation.from_text("Use a repository-relative file path.", is_error=True)
            if end < action.start_line or end - action.start_line >= 1000:
                return GuestObservation.from_text("Request 1 to 1,000 consecutive lines.", is_error=True)
            # Both realpath and sed execute in the guest. The boundary check also rejects
            # symlinks resolving outside the repository and directories or special files.
            command = (
                f"p=$(realpath -e -- {shlex.quote(str(path))}) || exit 1; "
                'case "$p" in "$(pwd -P)"/*) ;; *) exit 1 ;; esac; '
                f'test -f "$p" && sed -n \'{action.start_line},{end}p\' -- "$p"'
            )
            timeout = 120
        else:
            command, timeout = action.command, action.timeout
        remaining = math.ceil(self.run.deadline - time.monotonic())
        if remaining <= 0 or self.run.guest_error:
            return GuestObservation.from_text("The fixture session is unavailable.", is_error=True)
        try:
            code, output = self.run.workspace.execute(command, timeout=min(timeout, remaining))
        except Exception as exc:
            self.run.guest_error = type(exc).__name__
            self.run.log({"kind": "guest_error", "exception": self.run.guest_error})
            if conversation is not None:
                conversation.pause()
            return GuestObservation.from_text("The fixture stopped responding.", is_error=True)
        if read and code == 0:
            self.run.read_files.add(str(path))
        output = bounded_text(str(output))
        self.run.log(
            {
                "kind": "guest_result",
                "tool": "read_file" if read else "terminal",
                "action": action.model_dump(mode="json"),
                "exit_code": code,
                "output": output,
            }
        )
        return GuestObservation.from_text(f"Exit code: {code}\n{output}", is_error=code != 0)


class TerminalTool(ToolDefinition):
    @classmethod
    def create(cls, conv_state, binding):
        with _LOCK:
            executor = GuestExecutor(_BINDINGS[binding])
        return [
            cls(
                description="Execute one shell command at the sealed repository root. Use for searching, edits and tests.",
                action_type=TerminalAction,
                observation_type=GuestObservation,
                executor=executor,
            )
        ]


class ReadFileTool(ToolDefinition):
    @classmethod
    def create(cls, conv_state, binding):
        with _LOCK:
            executor = GuestExecutor(_BINDINGS[binding])
        return [
            cls(
                description="Read repository file contents. Use this for file inspection so the exact path is recorded.",
                action_type=ReadFileAction,
                observation_type=GuestObservation,
                executor=executor,
            )
        ]


register_tool("HaloSWETerminal", TerminalTool)
register_tool("HaloSWEReadFile", ReadFileTool)


class Episode:
    def __init__(self, workspace, file):
        self.workspace = workspace
        self.file = file
        self.lock = Lock()
        self.started = time.monotonic()
        self.deadline = self.started + WALL_SECONDS
        self.read_files = set()
        self.errors = []
        self.guest_error = None
        self.finished = False

    def log(self, entry):
        with self.lock:
            self.file.write(json.dumps({"seconds": round(time.monotonic() - self.started, 3), **entry}) + "\n")
            self.file.flush()

    def event(self, event):
        data = event.model_dump(mode="json")
        entry = {k: data[k] for k in ("id", "source", "tool_name", "tool_call_id", "llm_response_id") if k in data}
        kind = type(event).__name__
        if kind == "ConversationErrorEvent":
            self.errors.append((event.code, event.detail))
            entry.update(code=event.code, detail=event.detail)
        elif kind == "ActionEvent":
            entry["tool_call"] = data.get("tool_call")
        elif kind == "ObservationEvent":
            observation = data.get("observation") or {}
            entry["is_error"] = observation.get("is_error")
            self.finished |= data.get("tool_name") == "finish" and not entry["is_error"]
        elif kind == "MessageEvent":
            message = data["llm_message"]
            entry.update(role=message["role"], content=message["content"])
        self.log({"kind": kind, **entry})


async def execute(conversation, deadline):
    timer = asyncio.timeout(max(0, deadline - time.monotonic()))
    try:
        async with timer:
            await conversation.arun()
    except TimeoutError:
        if not timer.expired():
            raise
    return timer.expired()


def stop_reason(run, state, expired, exc):
    if run.guest_error:
        return "infrastructure_error", "guest_error"
    if expired:
        return "completed", "wall_time_limit"
    codes = {code for code, _ in run.errors}
    if "MaxIterationsReached" in codes:
        return "completed", "iteration_limit"
    if run.finished and state == "finished":
        return "completed", "finish_tool"
    if state == "finished":
        return "completed", "assistant_message"
    if state == "stuck":
        return "completed", "sdk_stuck"
    detail = " ".join(f"{code} {msg}" for code, msg in run.errors).lower()
    if "context_length_exceeded" in detail or "contextwindowexceeded" in detail:
        return "completed", "context_limit"
    if "llmnoresponse" in detail or "llmemptyresponse" in detail:
        return "completed", "empty_model_response"
    if exc is not None or run.errors:
        return "infrastructure_error", "endpoint_or_sdk_error"
    return "infrastructure_error", "unexpected_sdk_state"


def run_issue(row, workspace, base_url, model, seed, trace_dir, *, training_llm=None, context_tokens=CONTEXT):
    """Run exactly once. The caller grades completed episodes and retains infra failures as pending."""
    url = urlparse(base_url)
    if url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"} or url.path.rstrip("/") != "/v1":
        raise ValueError("Expected a loopback OpenAI-compatible /v1 endpoint.")
    if url.username or url.password or url.query or url.fragment or version("openhands-sdk") != SDK_VERSION:
        raise ValueError("Unexpected endpoint or OpenHands SDK version.")
    key = row.get("instance_id") or row["id"]
    issue = row["problem_statement"]
    trace_dir = Path(trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)
    result_path = trace_dir / "sdk-result.json"
    with (trace_dir / "sdk-events.jsonl").open("x", encoding="utf-8") as evidence:
        run = Episode(workspace, evidence)
        binding = uuid4().hex
        top_p, top_k = (1.0, -1) if training_llm is not None else (0.95, 64)
        settings = {"temperature": 1.0, "top_p": top_p, "top_k": top_k, "thinking": True, "seed": seed}
        with _LOCK:
            _BINDINGS[binding] = run
        agent, state, expired, error = None, None, False, None
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.get(base_url.rstrip("/") + "/models", timeout=15, allow_redirects=False)
                response.raise_for_status()
                served_context = next(
                    (m.get("max_model_len") for m in response.json()["data"] if m["id"] == model), None
                )
                if type(served_context) is not int or served_context <= OUTPUT:
                    raise ValueError("Loopback endpoint does not serve the requested model with a usable context.")
                if context_tokens is not None and served_context != context_tokens:
                    raise ValueError(
                        f"Expected {context_tokens} context tokens from the student, got {served_context}."
                    )
            run.log(
                {
                    "kind": "protocol",
                    "instance": key,
                    "sdk": SDK_VERSION,
                    "context": served_context,
                    "max_new": OUTPUT,
                    "model": model,
                    "base_url": base_url,
                    "max_iterations": MAX_ITERATIONS,
                    "wall_seconds": WALL_SECONDS,
                    **settings,
                }
            )
            llm = (training_llm or LLM)(
                model="openai/" + model,
                base_url=base_url,
                api_key=SecretStr("local"),
                usage_id="agent",
                temperature=1.0,
                top_p=top_p,
                seed=seed,
                max_input_tokens=served_context - OUTPUT,
                max_output_tokens=OUTPUT,
                litellm_extra_body={"top_k": top_k, "chat_template_kwargs": {"enable_thinking": True}},
                native_tool_calling=True,
                stream=False,
                num_retries=0,
                timeout=3600,
            )
            agent = TracedAgent(
                llm=llm,
                tools=[Tool(name=n, params={"binding": binding}) for n in ("HaloSWEReadFile", "HaloSWETerminal")],
                include_default_tools=["FinishTool"],
                condenser=None,
                tool_concurrency_limit=1,
            )
            # Empty scratch contains no checkout, plugins, secrets, or agent-accessible host tool.
            with (
                TemporaryDirectory(prefix="halo-sdk-") as scratch,
                closing(
                    Conversation(
                        agent=agent,
                        workspace=scratch,
                        callbacks=[run.event],
                        visualizer=None,
                        max_iteration_per_run=MAX_ITERATIONS,
                        stuck_detection=True,
                    )
                ) as conversation,
            ):
                conversation.send_message(
                    "Fix the following issue in the isolated repository. Use read_file for inspecting file contents "
                    "and terminal for searches, edits and public tests. Each tool starts at the repository root. "
                    "Leave the fix in the working tree, then call finish.\n\n" + issue
                )
                try:
                    expired = asyncio.run(execute(conversation, run.deadline))
                finally:
                    state = conversation.state.execution_status.value.lower()
                    agent = conversation.agent
        except Exception as exc:
            error = type(exc).__name__
            run.log({"kind": "controller_exception", "type": error, "detail": bounded_text(str(exc))})
        finally:
            with _LOCK:
                _BINDINGS.pop(binding)
        status, reason = stop_reason(run, state, expired, error)
        result = {
            "instance_id": key,
            "status": status,
            "turns": agent._turns if agent is not None else 0,
            "stop_reason": reason,
            "sdk_state": state,
            "error_type": error,
            "error_codes": [c for c, _ in run.errors],
            "read_files": sorted(run.read_files),
            "events": str(evidence.name),
            "elapsed_seconds": round(time.monotonic() - run.started, 3),
        }
        run.log({"kind": "result", **result})
        temporary = result_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(result_path)
        return result
