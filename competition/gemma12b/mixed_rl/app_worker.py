"""Isolated native App reward, fixture and tool worker (Linux x86-64)."""

# ruff: noqa: PLC0415, T201

import asyncio
import contextlib
import ctypes
import errno
import inspect
import io
import json
import os
import random
import resource
import sqlite3
import sys
import sysconfig
import types
from pathlib import Path

TASKSYNC_ARGUMENT_TYPES = {
    "array": (list,),
    "boolean": (bool,),
    "integer": (int,),
    "null": (type(None),),
    "number": (int, float),
    "object": (dict,),
    "string": (str,),
}


def confine(readonly, writable):
    libc = ctypes.CDLL(None, use_errno=True)
    sec = ctypes.CDLL("libseccomp.so.2")
    if os.uname().machine != "x86_64" or libc.syscall(444, 0, 0, 1) < 3:
        raise RuntimeError("Landlock ABI 3+ on x86-64 Linux required")
    if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(4, 0, 0, 0, 0):
        raise OSError("could not lock privileges")
    mask = ctypes.c_uint64((1 << 15) - 1)
    rules = libc.syscall(444, ctypes.byref(mask), 8, 0)
    if rules < 0:
        raise OSError("could not create Landlock ruleset")

    class Rule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("access", ctypes.c_uint64), ("fd", ctypes.c_int32)]

    read = (1 << 2) | (1 << 3)
    write = sum(1 << bit for bit in (1, 4, 5, 7, 8, 13, 14))
    for path, rights in [*((p, read) for p in readonly), (writable, read | write)]:
        path = Path(path)
        if not path.exists():
            continue
        fd = os.open(path, os.O_PATH)
        try:
            if not path.is_dir():
                rights &= (1 << 2) | (1 << 1) | (1 << 14)
            rule = Rule(rights, fd)
            if libc.syscall(445, rules, 1, ctypes.byref(rule), 0):
                raise OSError("could not add Landlock rule")
        finally:
            os.close(fd)
    if libc.syscall(446, rules, 0):
        raise OSError("could not restrict worker")
    os.close(rules)
    sec.seccomp_init.argtypes = [ctypes.c_uint32]
    sec.seccomp_init.restype = ctypes.c_void_p
    sec.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    sec.seccomp_load.argtypes = sec.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = sec.seccomp_init(0x00050000 | errno.EPERM)
    if not ctx:
        raise RuntimeError("seccomp_init failed")
    allow = """read write readv writev pread64 pwrite64 open openat close lseek getdents64
    newfstatat fstat stat lstat statx statfs fstatfs access faccessat faccessat2 readlink
    readlinkat getcwd chdir mkdir mkdirat rmdir unlink unlinkat rename renameat renameat2
    ftruncate truncate fsync fdatasync fcntl flock ioctl dup dup2 dup3
    brk mmap munmap mprotect mremap madvise futex getrandom uname sysinfo getpid getppid
    gettid getuid geteuid getgid getegid sched_getaffinity getcpu arch_prctl getrusage
    rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack clock_gettime gettimeofday time
    clock_nanosleep nanosleep restart_syscall exit exit_group epoll_create1 epoll_ctl
    epoll_wait epoll_pwait poll ppoll select pselect6 getrlimit""".split()
    try:
        for name in allow:
            nr = sec.seccomp_syscall_resolve_name(name.encode())
            if nr >= 0 and sec.seccomp_rule_add(ctx, 0x7FFF0000, nr, 0):
                raise RuntimeError("could not add syscall rule")
        if sec.seccomp_load(ctx):
            raise RuntimeError("could not apply seccomp")
    finally:
        sec.seccomp_release(ctx)


def load_source(code, name):
    mod = types.ModuleType(name)
    mod.__file__ = name + ".py"
    sys.modules[name] = mod
    exec(compile(code, mod.__file__, "exec"), mod.__dict__)
    return mod


def run(request):
    op = request["op"]
    work = Path(request["work"])
    fixture = Path(request["fixture"])
    code = Path(request["code"]).read_text() if "code" in request else ""
    loop = asyncio.new_event_loop() if op.startswith("http") else None
    paths = [
        sysconfig.get_path("stdlib"),
        sysconfig.get_path("purelib"),
        "/usr/lib/x86_64-linux-gnu",
        "/usr/share/zoneinfo",
        "/etc/localtime",
        "/dev/urandom",
        "/dev/null",
    ]
    if op == "awm_grade":
        paths += [fixture / "initial.db", work / "state.db"]
    # AWM graders receive read-only snapshots. Native graders may write temporary
    # files, but have no access to other episodes or the original source files.
    scratch = Path(request["scratch"])
    writable = scratch if op == "awm_grade" else work
    if op in {"workspace_python", "policy_program"}:
        writable = work / "workspace"
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # Distinguish a cell exhausting CPU from an unrelated SIGKILL while retaining the hard limit.
    resource.setrlimit(resource.RLIMIT_CPU, (49, 50) if op == "policy_program" else (50, 50))
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30,) * 2)
    resource.setrlimit(resource.RLIMIT_FSIZE, (128 << 20,) * 2)
    resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
    confine(paths, writable)
    os.chdir(writable)
    db = work / "state.db"
    ws = work / "workspace"
    random.seed(42)
    if op == "policy_program":

        def request_api(kind, args):
            print(json.dumps(["api", kind, args], allow_nan=False), file=sys.__stdout__, flush=True)
            return json.loads(sys.stdin.buffer.readline(1024 * 1024 + 1))

        class APIs:
            @staticmethod
            def request(method, path, params=None, body=None):
                return request_api("http", {"method": method, "path": path, "params": params, "body": body})

            @staticmethod
            def call(name, **arguments):
                return request_api("tool", {"name": name, "arguments": arguments})

            @staticmethod
            def list():
                return request_api("list", {})

            @staticmethod
            def describe(name, method="get"):
                return request_api("describe", {"name": name, "method": method})

        with contextlib.redirect_stdout(io.StringIO()) as output:
            try:
                exec(compile(request["python"], "<app-cell>", "exec"), {"__name__": "__main__", "apis": APIs})
            except (Exception, SystemExit) as exc:
                print(type(exc).__name__ + ": " + str(exc)[:2048])
        return ["done", output.getvalue()[:16384]]
    if op == "workspace_python":
        with contextlib.redirect_stdout(io.StringIO()) as output:
            exec(compile(request["python"], "<app-workspace>", "exec"), {"__name__": "__main__"})
        return output.getvalue()[:16384]
    if op == "awm_build":
        with sqlite3.connect(db) as c:
            for stmt in request["statements"]:
                c.execute(stmt)
            if not c.execute("select count(*) from sqlite_master where type='table'").fetchone()[0]:
                raise ValueError("empty database")
        return True
    if op == "awm_grade":
        if fixture.name == "booking_and_scheduling_13" and Path(request["code"]).name == "verify-2.py":
            # SQLite stores the booking API's datetimes with fractional seconds.
            for field in ("start_time", "end_time"):
                parser = f'datetime.strptime({field}, "%Y-%m-%d %H:%M:%S")'
                if code.count(parser) != 1:
                    raise ValueError("Unexpected source for the AWM appointment verifier")
                code = code.replace(parser, f"datetime.fromisoformat({field})")
        if fixture.name == "task_management_15" and Path(request["code"]).name == "verify-5.py":
            # The API stores JSON strings. A rule with a non-object config cannot match these predicates.
            for config, comparison in (
                ("trigger_config", ".get('list_id') != hired_list_id"),
                ("action_config", ".get('add_label_id') != employee_label_id"),
            ):
                predicate = f"if {config}{comparison}:"
                if code.count(predicate) != 1:
                    raise ValueError("Unexpected source for the AWM automation verifier")
                code = code.replace(predicate, f"if not isinstance({config}, dict) or {config}{comparison}:", 1)
        mod = load_source(code, "grader")
        result = mod.verify_task_completion(str(fixture / "initial.db"), str(db), request["answer"])
        verdict = result["result"]
        if verdict not in ("complete", "others"):
            raise ValueError("unrecognized verifier result")
        return float(verdict == "complete")
    if op.startswith("http"):
        import anyio
        import httpx

        async def local_call(fn, *args, **kwargs):
            return fn(*args)

        anyio.to_thread.run_sync = local_call
        os.environ["DATABASE_PATH"] = "sqlite:///" + str(db)
        server = load_source(code, "application")
        from sqlalchemy.engine import Engine

        engines = [e for e in vars(server).values() if isinstance(e, Engine)]
        if not engines or any(Path(e.url.database).resolve() != db for e in engines):
            raise ValueError("application is not bound to the private episode database")
        if op == "http_validate":
            return True
        if op == "http_tools":
            return server.app.openapi()

        async def dispatch():
            transport = httpx.ASGITransport(app=server.app, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url="http://local") as client:
                r = await client.request(
                    request["method"], request["path"], params=request.get("params"), json=request.get("body")
                )
                return {"status": r.status_code, "body": r.text[:16384]}

        return loop.run_until_complete(dispatch())
    if op == "sync_build":
        import numpy as np
        from faker import Faker

        np.random.seed(42)
        Faker.seed(42)
        ws.mkdir(exist_ok=True)
        sys.argv = ["data.py", "--db_path", str(db), "--workspace", str(ws)]
        exec(compile(code, "data.py", "exec"), {"__name__": "__main__", "__file__": "data.py"})
        if not db.is_file():
            raise ValueError("missing native fixture")
        return True
    # The source is supplied by the controller. An actor cannot name a script.
    mod = load_source(code, "task_environment")
    env = mod.Task_Env(str(db), str(ws))
    if op == "sync_grade":
        return float(env.step(request["answer"])[0])
    if op == "sync_positive_control":
        return float(env.verify()[0])
    tools = {
        name: getattr(env, name)
        for name in dir(type(env))
        if not name.startswith("_") and getattr(getattr(type(env), name), "_tool_info", None)
    }
    if op == "sync_tools":
        return {k: v._tool_info for k, v in tools.items()}
    if op == "sync_tool":
        name, arguments = request["name"], request["arguments"]
        if not isinstance(name, str) or name not in tools:
            return {"error": "Unknown public TaskSync tool"}
        if not isinstance(arguments, dict):
            return {"error": "TaskSync tool arguments must be an object."}
        tool = tools[name]
        signature = inspect.signature(tool)
        try:
            signature.bind(**arguments)
        except TypeError as exc:
            return {"error": f"Invalid arguments for {name}: {exc}. Use apis.describe() to see the tool schema."}
        properties = (tool._tool_info.get("parameters") or {}).get("properties") or {}
        for argument, value in arguments.items():
            schema = properties.get(argument)
            kind = schema.get("type") if isinstance(schema, dict) else None
            types_for_kind = TASKSYNC_ARGUMENT_TYPES.get(kind) if isinstance(kind, str) else None
            if types_for_kind is None or type(value) in types_for_kind:
                continue
            parameter = signature.parameters.get(argument)
            if value is None and parameter is not None and parameter.default is None:
                continue
            if kind == "integer" and isinstance(value, str):
                try:
                    int(value)
                except ValueError:
                    pass
                else:
                    continue
            article = "an" if kind[0] in "aeiou" else "a"
            return {"error": f"Invalid arguments for {name}: {argument!r} must be {article} {kind}."}
        return tool(**arguments)
    raise ValueError("unknown operation")


if __name__ == "__main__":
    request = json.loads(sys.stdin.buffer.readline(1024 * 1024 + 1)) if "--cell" in sys.argv else json.load(sys.stdin)
    with contextlib.redirect_stdout(io.StringIO()):
        result = run(request)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, default=str))
