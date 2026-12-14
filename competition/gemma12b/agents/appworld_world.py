"""AppWorld's official API and evaluator with a separate confined stateful Python kernel."""

# ruff: noqa: PLC0415
from __future__ import annotations

import builtins
import contextlib
import ctypes
import errno
import importlib
import importlib.util
import io
import json
import math
import os
import random
import resource
import select
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time
import traceback
import types
from pathlib import Path

FRAME_LIMIT = 8 * 1024 * 1024
OUTPUT_LIMIT = 1024 * 1024


def _confine():
    """Deny filesystem rights with Landlock, then permit only local computation and pipe I/O."""
    if os.uname().machine != "x86_64":
        raise RuntimeError("The AppWorld kernel requires x86-64 Linux")
    libc = ctypes.CDLL(None, use_errno=True)
    sec = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(4, 0, 0, 0, 0):  # NO_NEW_PRIVS, DUMPABLE
        raise RuntimeError("Could not lock process privileges")
    abi = libc.syscall(444, 0, 0, 1)  # landlock_create_ruleset(..., VERSION)
    if abi < 3:
        raise RuntimeError("Landlock ABI >= 3 is required")
    rights = ctypes.c_uint64((1 << 15) - 1)
    rules = libc.syscall(444, ctypes.byref(rights), ctypes.sizeof(rights), 0)
    if rules < 0 or libc.syscall(446, rules, 0):  # landlock_restrict_self
        raise RuntimeError("Could not apply the empty Landlock ruleset")
    os.close(rules)
    os.closerange(3, resource.getrlimit(resource.RLIMIT_NOFILE)[0])
    resource.setrlimit(resource.RLIMIT_NOFILE, (3, 3))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024,) * 2)
    sec.seccomp_init.argtypes = [ctypes.c_uint32]
    sec.seccomp_init.restype = ctypes.c_void_p
    sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    sec.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    sec.seccomp_load.argtypes = [ctypes.c_void_p]
    sec.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = sec.seccomp_init(0x00050000 | errno.EPERM)  # SCMP_ACT_ERRNO
    if not ctx:
        raise RuntimeError("Could not initialize seccomp")
    try:
        # No open/stat/exec, socket, clone, tracing, namespace, IPC setup or fd transfer.
        # fds 0/1 are bounded JSON pipes; fd 2 points to /dev/null.
        for name in (
            "read",
            "write",
            "close",
            "brk",
            "mmap",
            "munmap",
            "mprotect",
            "mremap",
            "madvise",
            "clock_gettime",
            "gettimeofday",
            "time",
            "getrandom",
            "getpid",
            "gettid",
            "futex",
            "rt_sigaction",
            "rt_sigprocmask",
            "rt_sigreturn",
            "sigaltstack",
            "setitimer",
            "exit",
            "exit_group",
            "restart_syscall",
        ):
            nr = sec.seccomp_syscall_resolve_name(name.encode())
            if nr < 0 or sec.seccomp_rule_add(ctx, 0x7FFF0000, nr, 0):  # SCMP_ACT_ALLOW
                raise RuntimeError(f"Could not install syscall rule for {name}")
        if sec.seccomp_load(ctx):
            raise RuntimeError("Could not enable seccomp")
    finally:
        sec.seccomp_release(ctx)


def _kernel():
    import socket
    from functools import partial
    from zoneinfo import ZoneInfo, available_timezones

    # -I -S bypasses every site hook, .pth file and user configuration file. Load only
    # library code used by this kernel; never import AppWorld's evaluator or any task data.
    site = Path(sys.argv[2])
    sys.path.append(str(site))
    import pendulum
    from freezegun import freeze_time

    public_datetime = None
    for pkg in ("appworld", "appworld.common"):
        sys.modules[pkg] = types.ModuleType(pkg)
        sys.modules[pkg].__path__ = []
    for name in ("copy", "datetime"):
        qualified = f"appworld.common.{name}"
        spec = importlib.util.spec_from_file_location(qualified, site / f"appworld/common/{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified] = module
        spec.loader.exec_module(module)
        public_datetime = module
    # Populate common optional imports and timezone data before all FS access is disabled.
    for name in (
        "base64",
        "bisect",
        "calendar",
        "collections",
        "collections.abc",
        "copy",
        "csv",
        "datetime",
        "decimal",
        "fractions",
        "functools",
        "hashlib",
        "heapq",
        "html",
        "html.parser",
        "itertools",
        "math",
        "operator",
        "pprint",
        "re",
        "statistics",
        "string",
        "textwrap",
        "unicodedata",
        "urllib.parse",
        "uuid",
        "zoneinfo",
        "pendulum.parsing",
    ):
        importlib.import_module(name)
    zones = [ZoneInfo(z) for z in available_timezones()]
    source = sys.stdin.buffer
    sink = sys.stdout.buffer
    first = json.loads(source.readline(FRAME_LIMIT + 1))
    freeze_time(first["datetime"]).start()
    if first["preload_strptime"]:
        # datetime loads _strptime lazily, after filesystem access has been closed.
        importlib.import_module("_strptime")
    pendulum.now()
    pendulum.parse("2023-01-01")
    random.seed(first["seed"])
    os.environ.clear()

    def send(message):
        data = json.dumps(message, allow_nan=False).encode() + b"\n"
        if len(data) > FRAME_LIMIT:
            raise ValueError("AppWorld IPC message is too large")
        sink.write(data)
        sink.flush()

    ticket = None

    def request(app, api, **arguments):
        send(["api", ticket, app, api, arguments])
        reply = json.loads(source.readline(FRAME_LIMIT + 1))
        if reply[:2] != ["reply", ticket]:
            raise RuntimeError("AppWorld API reply did not match this cell")
        if not reply[2]:
            raise Exception(reply[3])
        return reply[3]

    class PublicAPIs(dict):
        def __getattr__(self, key):
            try:
                return self[key]
            except KeyError as e:
                raise AttributeError(f"No public AppWorld API named {key!r}") from e

    apis = PublicAPIs(
        {app: PublicAPIs({api: partial(request, app, api) for api in names}) for app, names in first["apis"].items()}
    )

    def display(*args, **kwargs):
        if not kwargs and len(args) == 1 and isinstance(args[0], (dict, list, tuple)):
            text = json.dumps(args[0])
            builtins.print(json.dumps(args[0], indent=1) if len(text) >= 100 else text)  # noqa: T201
        else:
            builtins.print(*args, **kwargs)  # noqa: T201

    def no_input(*args, **kwargs):
        raise RuntimeError("input(..) is not allowed. All decisions must be made autonomously.")

    ns = {"__name__": "__main__", "apis": apis, "input": no_input, "print": display, "pendulum": pendulum}
    for name in ("builtins", "calendar", "datetime", "itertools", "json", "math", "random", "re"):
        ns[name] = sys.modules[name]
    for name in ("MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY"):
        ns[name] = getattr(pendulum, name)
    ns.update(
        Counter=sys.modules["collections"].Counter,
        defaultdict=sys.modules["collections"].defaultdict,
        Iterator=sys.modules["collections.abc"].Iterator,
        deepcopy=sys.modules["copy"].deepcopy,
        reduce=sys.modules["functools"].reduce,
        Date=public_datetime.VanillaDate,
        Time=public_datetime.VanillaTime,
        DateTime=public_datetime.VanillaDateTime,
    )

    def alarm(_sig, _frame):
        raise TimeoutError("Execution timed out")

    signal.signal(signal.SIGALRM, alarm)
    _confine()
    # Fail closed if either disallowed route is unexpectedly usable; emit only public status.
    for probe in (lambda: open("/etc/hostname", "rb"), socket.socket):  # noqa: SIM115 - closed below
        try:
            resource_handle = probe()
        except PermissionError:
            continue
        resource_handle.close()
        raise RuntimeError("AppWorld kernel confinement check failed")
    send(["ready", bool(zones)])
    while data := source.readline(FRAME_LIMIT + 1):
        kind, ticket, code, timeout = json.loads(data)
        if kind != "cell":
            raise RuntimeError("Invalid AppWorld cell")
        buffer = io.StringIO()
        try:
            compiled = compile(code, "<python-input>", "exec")
            signal.setitimer(signal.ITIMER_REAL, timeout)
            with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
                exec(compiled, ns)
        except SyntaxError as exc:
            message = (
                f"Execution failed. Traceback:\nSyntax error in line:\n{(exc.text or '').rstrip()}\nMessage: {exc.msg}"
            )
        except BaseException as exc:
            # Match official traceback framing without exposing internal broker or host paths.
            tb = traceback.extract_tb(exc.__traceback__)
            lines = code.splitlines()
            frames = "".join(
                f'  File "<python-input>", line {f.lineno}, in {f.name}\n    {lines[f.lineno - 1].strip()}\n'
                for f in tb
                if f.filename == "<python-input>" and 0 < f.lineno <= len(lines)
            )
            message = "Execution failed. Traceback:\n" + frames + type(exc).__name__ + ": " + str(exc)
        else:
            message = buffer.getvalue()
            if not message.strip():
                message = "Execution successful."
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        if len(message) > OUTPUT_LIMIT:
            message = message[:OUTPUT_LIMIT] + "\n[AppWorld kernel output clipped at 1 MiB]"
        send(["output", ticket, message])


def _clock():
    # AppWorld freezes datetime, time.time and time.monotonic in the trusted process.
    return time.clock_gettime(time.CLOCK_MONOTONIC)


class IsolatedWorld:
    def __init__(self, world, directory, *, preload_strptime=True):
        self._world = world
        self.prompt_data = {
            "instruction": world.task.instruction,
            "main_user": {
                k: getattr(world.task.supervisor, k) for k in ("first_name", "last_name", "email", "phone_number")
            },
            "app_descriptions": dict(world.task.app_descriptions),
        }
        self._docs = {
            app: dict(apis)
            for app, apis in world.task.api_docs.items()
            if app in world.apis and app != "admin" and not app.startswith("_")
        }
        self._buf = bytearray()
        self._child = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-S",
                "-X",
                "utf8",
                str(Path(__file__).resolve()),
                "--kernel",
                sysconfig.get_path("purelib"),
            ],
            cwd=directory,
            env={},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            bufsize=0,
            start_new_session=True,
        )
        os.set_blocking(self._child.stdin.fileno(), False)
        os.set_blocking(self._child.stdout.fileno(), False)
        try:
            deadline = _clock() + 45
            self._write(
                {
                    "datetime": world.task.datetime.isoformat(),
                    "preload_strptime": preload_strptime,
                    "seed": world.random_seed,
                    "apis": {app: list(apis) for app, apis in self._docs.items()},
                },
                deadline,
            )
            if self._read(deadline) != ["ready", True]:
                raise RuntimeError("AppWorld Python kernel did not confirm isolation")
        except BaseException:
            self.close()
            raise

    def _write(self, frame, deadline):
        line = json.dumps(frame, allow_nan=False).encode() + b"\n"
        if len(line) > FRAME_LIMIT:
            raise RuntimeError("AppWorld IPC response exceeded the frame limit")
        data = memoryview(line)
        fd = self._child.stdin.fileno()
        while data:
            if not select.select([], [fd], [], max(0, deadline - _clock()))[1]:
                raise TimeoutError("AppWorld kernel stopped receiving")
            data = data[os.write(fd, data) :]

    def _read(self, deadline):
        fd = self._child.stdout.fileno()
        while b"\n" not in self._buf:
            if not select.select([fd], [], [], max(0, deadline - _clock()))[0]:
                raise TimeoutError("AppWorld kernel exceeded its wall-clock deadline")
            chunk = os.read(fd, 65536)
            if not chunk:
                raise RuntimeError(f"AppWorld kernel disconnected (status {self._child.poll()})")
            self._buf.extend(chunk)
            if len(self._buf) > FRAME_LIMIT:
                raise RuntimeError("AppWorld IPC frame exceeded its limit")
        line, _, rest = self._buf.partition(b"\n")
        self._buf = rest
        return json.loads(line)

    def _request(self, app, api, params):
        if not isinstance(app, str) or not isinstance(api, str) or not isinstance(params, dict):
            return False, "Invalid public API call"
        doc = self._docs.get(app, {}).get(api)
        if not doc:
            return False, "Unknown public AppWorld API"
        declared = {p["name"] for p in doc["parameters"]}
        if not params.keys() <= declared:
            return False, "Unknown API parameter. Check the public API documentation."
        # The phone endpoint accepts an omitted email in its request schema,
        # but the contact model requires it before inserting a record.
        if app == "phone" and api == "add_contact" and params.get("email") is None:
            return False, "An email address is required to add a phone contact."
        if app == "splitwise" and api == "record_expense" and params.get("access_token"):
            # The pinned API saves the expense before validating each share.
            # Let incomplete requests reach the usual API validation first.
            amounts = params.get("debt_amounts")
            debtors = params.get("debtor_emails")
            if isinstance(amounts, list) and isinstance(debtors, list) and len(amounts) == len(debtors):
                try:
                    shares = [float(amount) for amount in amounts]
                    paid = round(float(params.get("paid_amount")), 2)
                except (TypeError, ValueError, OverflowError):
                    pass  # Let the upstream request schema report malformed types.
                else:
                    if math.isclose(sum(shares), paid, abs_tol=0.1) and any(round(share, 2) <= 0 for share in shares):
                        return False, "Each debt amount must be greater than zero."
        for name, value in params.items():
            if "{" + name + "}" in doc["path"]:
                segment = str(value)
                if segment in {".", ".."} or any(c in segment for c in "/\\%?#\r\n\x00"):
                    return False, "Invalid API path segment"
        if app == "api_docs" and "app_name" in params:
            target = params["app_name"]
            if not isinstance(target, str) or target not in self._docs:
                return False, "Unknown public AppWorld app"
            if "api_name" in params and (
                not isinstance(params["api_name"], str) or params["api_name"] not in self._docs[target]
            ):
                return False, "Unknown public AppWorld API"
        try:
            return True, self._world.apis[app][api](**params)
        except Exception as error:
            # The official requester raises a plain Exception containing the simulated
            # HTTP response. Internal backend faults belong to the controller.
            if type(error) is Exception or type(error).__name__ == "NumRequestsLimitError":
                return False, str(error)
            raise

    def execute(self, code: str) -> str:
        world = self._world
        code = code.strip()
        if world.raise_on_unsafe_syntax:
            safe, reason = world.safety_guard.is_syntax_safe(code)
            if not safe:
                message = "Execution failed. Traceback:\n" + reason
                world.environment_io.append({"input": code, "output": message})
                return message
        if not code:
            message = "No code available to execute."
            world.environment_io.append({"input": code, "output": message})
            return message
        if world.num_interactions >= world.max_interactions:
            raise RuntimeError("AppWorld maximum interaction count reached")
        world.requester.reset_request_count()
        ticket = os.urandom(16).hex()
        timeout = world.timeout_seconds or 100
        deadline = _clock() + timeout + 5
        self._write(["cell", ticket, code, timeout], deadline)
        calls = 0
        while True:
            frame = self._read(deadline)
            if not isinstance(frame, list) or len(frame) < 3 or frame[1] != ticket:
                raise RuntimeError("AppWorld kernel sent an invalid or stale frame")
            if frame[0] == "output" and len(frame) == 3 and isinstance(frame[2], str):
                message = frame[2]
                break
            if frame[0] != "api" or len(frame) != 5:
                raise RuntimeError("Unrecognized AppWorld kernel frame")
            calls += 1
            if calls > world.max_api_calls_per_interaction:
                ok, result = False, "Maximum API calls per interaction reached"
            else:
                ok, result = self._request(*frame[2:])
            self._write(["reply", ticket, ok, result], deadline)
        world.environment_io.append({"input": code, "output": message.rstrip()})
        world.num_interactions += 1
        world._save_state(world.output_db_home_path_on_disk)
        world.save_logs()
        world.requester.reset_request_count()
        return message

    def task_completed(self):
        return self._world.task_completed()

    def evaluate(self):
        return self._world.evaluate()

    def close(self):
        child = self._child
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5)
        child.stdin.close()
        child.stdout.close()


@contextlib.contextmanager
def begin(task_id, root, *, preload_strptime=True):
    """Start one official task and its independent, stateful Python kernel in this process."""
    if __package__:
        from .app import world_runtime
    else:
        from app import world_runtime

    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    factory = world_runtime(root)
    with factory(task_id, experiment_name="halo") as official, tempfile.TemporaryDirectory() as empty:
        adapter = IsolatedWorld(official, empty, preload_strptime=preload_strptime)
        try:
            yield adapter
        finally:
            adapter.close()


if __name__ == "__main__" and sys.argv[1:2] == ["--kernel"]:
    _kernel()
