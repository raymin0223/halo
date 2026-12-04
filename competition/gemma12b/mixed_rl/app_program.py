"""Execute an agent's Python cell with brokered local application APIs."""

import json
import os
import socket
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from threading import Timer
from time import monotonic

try:
    from .app_reward import POOL, WORKER, app_action, app_tools
except ImportError:
    from app_reward import POOL, WORKER, app_action, app_tools

FRAME_BYTES = 1024 * 1024


def app_program(row, episode_dir, code, *, max_calls=32, wall_seconds=90):
    """Run one Python cell; only its workspace files and public application calls persist.

    AWM exposes apis.request(method, path, params=None, body=None). TaskSync
    exposes apis.call(name, **arguments). Only the broker can access private DBs.
    """
    episode_dir = Path(episode_dir).resolve()
    if not isinstance(code, str) or len(code.encode()) > 256 * 1024:
        raise ValueError("app cell exceeds size limit")
    endpoint = row["source"]
    (episode_dir / "workspace").mkdir(mode=0o700, exist_ok=True)
    python = os.environ.get("HALO_APP_RL_PYTHON", str(POOL / "venv/bin/python"))
    stop = monotonic() + wall_seconds
    with tempfile.TemporaryDirectory() as tmp, _channel() as pair:
        host, guest = pair
        with subprocess.Popen(
            [python, "-I", "-B", str(WORKER), "--cell"],
            cwd=tmp,
            env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1"},
            stdin=guest,
            stdout=guest,
            stderr=subprocess.DEVNULL,
        ) as proc:
            guest.close()
            # The controller alone owns the row, native sources and reward state.
            initial = {
                "op": "policy_program",
                "work": str(episode_dir),
                "scratch": tmp,
                "fixture": tmp,
                "python": code,
            }
            deadline = Timer(wall_seconds, proc.kill)
            deadline.daemon = True
            deadline.start()
            try:
                with host.makefile("rwb") as channel:

                    def send(value):
                        buf = json.dumps(value, allow_nan=False).encode() + b"\n"
                        if len(buf) > FRAME_BYTES:
                            raise ValueError("oversize application frame")
                        channel.write(buf)
                        channel.flush()

                    send(initial)
                    calls = 0
                    docs = None
                    while True:
                        remaining = stop - monotonic()
                        if remaining <= 0:
                            raise TimeoutError("app cell exceeded its wall budget")
                        host.settimeout(remaining)
                        buf = channel.readline(FRAME_BYTES + 1)
                        if not buf or len(buf) > FRAME_BYTES:
                            raise RuntimeError("invalid app cell response")
                        msg = json.loads(buf)
                        if msg[0] == "done" and len(msg) == 2 and isinstance(msg[1], str):
                            return msg[1][:16384]
                        if len(msg) != 3 or msg[0] != "api" or not isinstance(msg[2], dict):
                            raise ValueError("invalid app cell request")
                        calls += 1
                        if calls > max_calls:
                            raise ValueError("app cell exceeded its API call limit")
                        action, args = msg[1], msg[2]
                        if action in {"list", "describe"}:
                            if docs is None:
                                docs = app_tools(row, episode_dir)
                            if action == "list":
                                result = (
                                    {path: list(methods) for path, methods in docs["paths"].items()}
                                    if endpoint == "awm"
                                    else list(docs)
                                )
                            elif endpoint == "tasksync":
                                result = docs.get(args.get("name"), {"error": "unknown tool"})
                            else:
                                method = str(args.get("method", "get")).lower()
                                operation = docs["paths"].get(args.get("name"), {}).get(method, {})
                                result = {"operation": operation}
                                # Include referenced request/response definitions for this
                                # endpoint without sending the full API on every turn.
                                pending = [operation]
                                schemas = {}
                                components = docs.get("components", {}).get("schemas", {})
                                while pending:
                                    item = pending.pop()
                                    if isinstance(item, dict):
                                        ref = item.get("$ref", "").removeprefix("#/components/schemas/")
                                        if ref in components and ref not in schemas:
                                            schemas[ref] = components[ref]
                                            pending.append(schemas[ref])
                                        pending.extend(item.values())
                                    elif isinstance(item, list):
                                        pending.extend(item)
                                result["schemas"] = schemas
                        elif action == "http" and endpoint == "awm":
                            response = app_action(row, episode_dir, **args)
                            try:
                                body = json.loads(response["body"])
                            except ValueError:
                                body = response["body"]
                            result = {"status": response["status"], "body": body}
                        elif action == "tool" and endpoint == "tasksync" and args.get("name") != "workspace_python":
                            result = app_action(row, episode_dir, name=args["name"], arguments=args["arguments"])
                        else:
                            raise ValueError("unknown public app API")
                        send(result)
            finally:
                deadline.cancel()
                proc.kill()


@contextmanager
def _channel():
    host, guest = socket.socketpair()
    with host, guest:
        yield host, guest
