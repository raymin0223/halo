"""Record actual call-phase exception types without changing collection, order, or outcomes."""

import ast
import dis
import doctest
import errno
import hashlib
import json
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path
from types import ModuleType

import pytest


def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def missing_local_import(node, exc):
    # Pytest wraps a module import error while collecting an existing test file.
    cause = exc.__cause__
    if not isinstance(exc, pytest.Collector.CollectError) or type(cause) is not ImportError:
        return None
    if cause.__cause__ is not None or cause.__context__ is not None or not cause.path or not cause.name:
        return None
    match = re.fullmatch(r"cannot import name '([A-Za-z_]\w*)' from '([^']+)' \((.+)\)", str(cause))
    if not match or (match[2], match[3]) != (cause.name, cause.path):
        return None
    source, test = Path(cause.path), Path(node.path)
    root = Path(node.config.rootpath)
    relative = cause.name.replace(".", "/") + ".py"
    if source != root / relative or test != root / node.nodeid or not source.is_file() or not test.is_file():
        return None
    if source.is_symlink() or test.is_symlink() or traceback.extract_tb(cause.__traceback__)[-1].filename != str(test):
        return None
    try:
        if max(source.stat().st_size, test.stat().st_size) > 2 * 1024**2:
            return None
        body = source.read_bytes()
        if any(isinstance(stmt, ast.ClassDef) and stmt.name == match[1] for stmt in ast.parse(body).body):
            return None
        return {
            "source": relative,
            "symbol": match[1],
            "source_blob": git_blob(body),
            "test_blob": git_blob(test.read_bytes()),
        }
    except (OSError, SyntaxError, ValueError):
        return None


def path_inside(path, root):
    # The plugin also runs inside upstream Python 3.8 test images.
    try:
        return path.relative_to(root)
    except ValueError:
        return None


def missing_module_attribute(node, exc):
    if type(exc) is not AttributeError:
        return None
    obj, name = getattr(exc, "obj", None), getattr(exc, "name", None)
    if type(obj) is not ModuleType or not isinstance(name, str):
        return None
    root = Path(node.config.rootpath)
    location = vars(obj).get("__file__")
    if not isinstance(location, str):
        return None
    path = Path(location)
    relative = path_inside(path, root)
    if relative is None or path.suffix != ".py" or not path.is_file() or path.is_symlink():
        return None
    if path.stat().st_size > 2 * 1024**2:
        return None
    return {"source": str(relative), "symbol": name, "blob": git_blob(path.read_bytes())}


def is_callable_frame(frame, callback):
    code = getattr(callback, "__code__", None)
    if code is not None:
        return frame.f_code is code
    return (
        frame.f_code is getattr(type(callback).__call__, "__code__", None)
        and frame.f_locals.get("self") is callback
    )


def missing_expectation_kind(exc):
    if type(exc) is not pytest.fail.Exception or exc.__cause__ is not None or exc.__context__ is not None:
        return None
    if str(exc).startswith("DID NOT RAISE "):
        kind, checker = "exception", pytest.raises(Exception)
    elif str(exc).startswith("DID NOT WARN. "):
        kind, checker = "warning", pytest.warns(Warning)
    else:
        return None
    frames = [frame for frame, _ in traceback.walk_tb(exc.__traceback__)]
    if len(frames) < 2 or not is_callable_frame(frames[-1], pytest.fail):
        return None
    check_frame = frames[-2]
    if kind == "exception" and is_callable_frame(check_frame, pytest.raises):
        return kind
    if check_frame.f_code is type(checker).__exit__.__code__ and check_frame.f_locals.get("exc_type", False) is None:
        return kind
    return None


def is_qrcode_import_guard_failure(exc):
    if (
        type(exc) is not ImportError
        or exc.__cause__ is not None
        or exc.__context__ is not None
        or str(exc) != "PyPNG library not installed."
    ):
        return False
    frames = [frame for frame, _ in traceback.walk_tb(exc.__traceback__)]
    png = sys.modules.get("png")
    writer = getattr(png, "Writer", None)
    if not frames or writer is None:
        return False
    frame = frames[-1]
    image = frame.f_globals.get("PyPNGImage")
    return (
        frame.f_globals.get("__name__") == "qrcode.image.pure"
        and frame.f_code is getattr(getattr(image, "new_image", None), "__code__", None)
        and frame.f_globals.get("PngWriter") is writer
    )


def runtime_failure_witness(item, exc, sections):
    if exc.__cause__ is not None or exc.__context__ is not None:
        return None
    if type(exc) is subprocess.CalledProcessError:
        argv = exc.cmd
        if (
            exc.returncode == 2
            and isinstance(argv, list)
            and len(argv) == 5
            and argv[:2] == [sys.executable, "examples/tutorials/basic/your_first_hydra_app/5_defaults/my_app.py"]
            and isinstance(argv[2], str)
            and argv[2].startswith("hydra.run.dir=/")
            and argv[3:] == ["--cfg=job", "--package=db.driver"]
            and any(
                title == "Captured stderr call"
                and "my_app.py: error: unrecognized arguments: --package=db.driver" in output.splitlines()
                for title, output in sections
            )
        ):
            frames = [frame for frame, _ in traceback.walk_tb(exc.__traceback__)]
            if frames and is_callable_frame(frames[-1], subprocess.run):
                return "hydra_cli_package_option"
    if type(exc) is FileNotFoundError and exc.errno == errno.ENOENT and exc.filename == ".gitignore":
        frames = [frame.f_code for frame, _ in traceback.walk_tb(exc.__traceback__)]
        root = Path(item.config.rootpath)
        if (
            len(frames) >= 2
            and frames[-2].co_filename == str(root / "tests/func/test_import_url.py")
            and frames[-2].co_name == "test_import_url_to_remote_absolute"
            and frames[-1].co_filename == str(root / "tests/utils/__init__.py")
            and frames[-1].co_name == "get_gitignore_content"
        ):
            return "dvc_import_gitignore"
    return None


def is_autograd_unbound_result(item, exc):
    if type(exc) is not UnboundLocalError or exc.__cause__ is not None or exc.__context__ is not None:
        return False
    fault = exc.__traceback__
    if fault is None:
        return False
    while fault.tb_next is not None:
        fault = fault.tb_next
    frame = fault.tb_frame
    code = frame.f_code
    if (
        code.co_filename != str(Path(item.config.rootpath) / "autograd/numpy/numpy_jvps.py")
        or code.co_name != "fwd_grad_concatenate_args"
        or frame.f_globals.get("__name__") != "autograd.numpy.numpy_jvps"
    ):
        return False
    return any(
        instr.offset == fault.tb_lasti and instr.opname in {"LOAD_FAST", "LOAD_FAST_CHECK"} and instr.argval == "result"
        for instr in dis.get_instructions(code)
    )


class AutogradXdistFailures:
    def __init__(self, required, fingerprint):
        self.required = required
        self.fingerprint = fingerprint
        self.failed = set()

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        outcome = yield
        if (
            item.nodeid in self.required
            and call.when == "call"
            and call.excinfo is not None
            and outcome.get_result().failed
            and is_autograd_unbound_result(item, call.excinfo.value)
        ):
            self.failed.add(item.nodeid)

    def pytest_sessionfinish(self, session):
        session.config.workeroutput["halo_swe_autograd"] = {
            "spec_sha256": self.fingerprint,
            "failures": sorted(self.failed),
        }


class RequiredFailures:
    def __init__(self, required, fingerprint, *, autograd_xdist=()):
        self.required = required
        self.fingerprint = fingerprint
        self.exceptions = {}
        self.local_errors = {}
        self.runtime_witnesses = {}
        self.phases = {}
        self.collection_faults = {}
        self.import_faults = {}
        self.syntax_faults = {}
        self.module_attribute_faults = {}
        self.new_test_type_errors = {}
        self.new_test_trio_warnings = {}
        self.output_mismatches = {}
        self.missing_expected_exceptions = set()
        self.missing_expected_warnings = set()
        self.autograd_xdist = frozenset(autograd_xdist)
        self.autograd_worker_failures = set()
        self.autograd_worker_error = False

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        # pytest fills in unittest case exceptions while building the report.
        outcome = yield
        if item.nodeid in self.required and call.when == "call" and call.excinfo is not None:
            exc = call.excinfo.value
            self.exceptions[item.nodeid] = type(exc).__name__
            if type(exc) in (subprocess.CalledProcessError, FileNotFoundError) and (
                witness := runtime_failure_witness(item, exc, outcome.get_result().sections)
            ):
                self.runtime_witnesses[item.nodeid] = witness
            if type(exc) is doctest.DocTestFailure and {exc.example.want, exc.got} == {"True\n", "False\n"}:
                self.output_mismatches[item.nodeid] = {"expected": exc.example.want, "actual": exc.got}
            missing = missing_expectation_kind(exc)
            if missing == "exception":
                self.missing_expected_exceptions.add(item.nodeid)
            elif missing == "warning":
                self.missing_expected_warnings.add(item.nodeid)
            if is_qrcode_import_guard_failure(exc):
                self.local_errors[item.nodeid] = "builtins.ImportError"
            cause = exc
            seen = set()
            while isinstance(cause, Exception) and id(cause) not in seen:
                seen.add(id(cause))
                if isinstance(cause, (OSError, ImportError, MemoryError, EOFError, subprocess.SubprocessError)):
                    break
                package = type(cause).__module__.split(".")[0]
                if package in {"aiohttp", "doctest", "http", "httpx", "httpcore", "requests", "urllib", "urllib3"}:
                    break
                cause = cause.__cause__ or cause.__context__
                if cause is None:
                    self.local_errors[item.nodeid] = type(exc).__module__ + "." + type(exc).__qualname__
                    break

    def pytest_exception_interact(self, node, call, report):
        if not isinstance(report, pytest.CollectReport) or not report.failed or call.excinfo is None:
            return
        exc = call.excinfo.value
        cause = exc.__cause__ if isinstance(exc, pytest.Collector.CollectError) else exc
        if type(cause) in (SyntaxError, IndentationError) and isinstance(cause.filename, str):
            source, root = Path(cause.filename), Path(node.config.rootpath)
            relative = path_inside(source, root)
            if (
                relative is not None
                and source.is_file()
                and not source.is_symlink()
                and source.stat().st_size <= 2 * 1024**2
            ):
                self.syntax_faults[node.nodeid] = {
                    "source": str(relative),
                    "blob": git_blob(source.read_bytes()),
                    "kind": type(cause).__name__,
                    "line": cause.lineno,
                    "reason": cause.msg,
                }
        missing = missing_local_import(node, exc)
        if missing:
            self.import_faults[node.nodeid] = missing
        if exc.__cause__ is not None or exc.__context__ is not None:
            return
        attribute = missing_module_attribute(node, exc)
        if attribute:
            self.module_attribute_faults[node.nodeid] = attribute
            return
        exception_type = type(exc)
        exception_module = sys.modules.get(exception_type.__module__)
        # Trio re-exports this warning publicly and rewrites the qualified module name.
        trio_warning = (
            isinstance(exc, FutureWarning)
            and exception_type.__module__ in {"trio", "trio._deprecate", "src.trio._deprecate"}
            and exception_module is not None
            and vars(exception_module).get("TrioDeprecationWarning") is exception_type
        )
        if not trio_warning and type(exc) not in (AttributeError, TypeError):
            return
        # Tie a module-level failure directly to the exact file pytest tried to collect.
        path = Path(node.path)
        if path.is_symlink() or not path.is_file():
            return
        if trio_warning:
            # A warning promoted to an exception ends in Trio; pytest was importing the test above it.
            frames = traceback.extract_tb(exc.__traceback__)
            if not any(frame.filename == str(path) and frame.name == "<module>" for frame in frames):
                return
        elif Path(call.excinfo.traceback[-1].path) != path:
            return
        if path.stat().st_size > 1024 * 1024:
            return
        data = path.read_bytes()
        if trio_warning:
            self.new_test_trio_warnings[node.nodeid] = git_blob(data)
        elif type(exc) is AttributeError:
            self.collection_faults[node.nodeid] = git_blob(data)
        else:
            self.new_test_type_errors[node.nodeid] = git_blob(data)

    def pytest_runtest_logreport(self, report):
        if report.nodeid in self.required:
            self.phases.setdefault(report.nodeid, {})[report.when] = report.outcome

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node, error):
        if not self.autograd_xdist:
            return
        output = getattr(node, "workeroutput", {})
        record = output.get("halo_swe_autograd") if isinstance(output, dict) else None
        nodes = record.get("failures") if isinstance(record, dict) else None
        if (
            error is not None
            or not isinstance(record, dict)
            or record.get("spec_sha256") != self.fingerprint
            or not isinstance(nodes, list)
            or any(not isinstance(name, str) or name not in self.autograd_xdist for name in nodes)
            or len(nodes) != len(set(nodes))
            or self.autograd_worker_failures.intersection(nodes)
            or output.get("exitstatus") not in ((1,) if nodes else (0, 1))
        ):
            self.autograd_worker_error = True
            return
        self.autograd_worker_failures.update(nodes)

    def pytest_sessionfinish(self, session, exitstatus):
        if exitstatus == 1 and not self.autograd_worker_error:
            self.exceptions.update(dict.fromkeys(self.autograd_worker_failures, "UnboundLocalError"))
        failures = {
            k: kind
            for k, kind in self.exceptions.items()
            if self.phases.get(k) == {"setup": "passed", "call": "failed", "teardown": "passed"}
        }
        body = {"spec_sha256": self.fingerprint, "exitstatus": int(exitstatus), "call_failures": failures}
        body["local_error_types"] = {k: self.local_errors[k] for k in failures if k in self.local_errors}
        if self.runtime_witnesses:
            body["runtime_failure_witnesses"] = {k: v for k, v in self.runtime_witnesses.items() if k in failures}
        if self.output_mismatches:
            body["doctest_mismatches"] = {k: v for k, v in self.output_mismatches.items() if k in failures}
        if missing := self.missing_expected_exceptions.intersection(failures):
            body["missing_expected_exceptions"] = sorted(missing)
        if missing := self.missing_expected_warnings.intersection(failures):
            body["missing_expected_warnings"] = sorted(missing)
        if self.syntax_faults and len(self.syntax_faults) == session.testsfailed:
            body["collection_syntax_errors"] = self.syntax_faults
        if self.collection_faults and len(self.collection_faults) == session.testsfailed:
            body["collection_attribute_errors"] = self.collection_faults
        if self.import_faults and len(self.import_faults) == session.testsfailed:
            body["collection_missing_classes"] = self.import_faults
        if self.module_attribute_faults and len(self.module_attribute_faults) == session.testsfailed:
            body["collection_missing_module_attributes"] = self.module_attribute_faults
        if self.new_test_type_errors and len(self.new_test_type_errors) == session.testsfailed:
            body["collection_new_test_type_errors"] = self.new_test_type_errors
        if self.new_test_trio_warnings and len(self.new_test_trio_warnings) == session.testsfailed:
            body["collection_new_test_trio_warnings"] = self.new_test_trio_warnings
        with Path("/tmp/halo-swe-actual-exceptions.json").open("x") as receipt:
            json.dump(body, receipt)


def pytest_configure(config):
    spec = os.environ.get("HALO_SWE_GATE_SPEC")
    if not spec:
        return
    data = Path(spec).read_bytes()
    record = json.loads(data)
    fingerprint = hashlib.sha256(data).hexdigest()
    autograd = set(record["fail_to_pass"]) if record.get("observe_autograd_xdist") is True else set()
    if hasattr(config, "workerinput"):
        if autograd:
            config.pluginmanager.register(AutogradXdistFailures(autograd, fingerprint))
    else:
        required = set(record["fail_to_pass"] + record["pass_to_pass"])
        config.pluginmanager.register(RequiredFailures(required, fingerprint, autograd_xdist=autograd))
