"""Record actual call-phase exception types without changing collection, order, or outcomes."""

import ast
import doctest
import hashlib
import json
import os
import re
import subprocess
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


def missing_module_attribute(node, exc):
    if type(exc) is not AttributeError or type(exc.obj) is not ModuleType or not isinstance(exc.name, str):
        return None
    root = Path(node.config.rootpath)
    location = vars(exc.obj).get("__file__")
    if not isinstance(location, str):
        return None
    path = Path(location)
    if not path.is_relative_to(root) or path.suffix != ".py" or not path.is_file() or path.is_symlink():
        return None
    if path.stat().st_size > 2 * 1024**2:
        return None
    return {"source": str(path.relative_to(root)), "symbol": exc.name, "blob": git_blob(path.read_bytes())}


class RequiredFailures:
    def __init__(self, required, fingerprint):
        self.required = required
        self.fingerprint = fingerprint
        self.exceptions = {}
        self.local_errors = {}
        self.phases = {}
        self.collection_faults = {}
        self.import_faults = {}
        self.syntax_faults = {}
        self.module_attribute_faults = {}
        self.new_test_type_errors = {}
        self.output_mismatches = {}

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        # pytest fills in unittest case exceptions while building the report.
        yield
        if item.nodeid in self.required and call.when == "call" and call.excinfo is not None:
            exc = call.excinfo.value
            self.exceptions[item.nodeid] = type(exc).__name__
            if type(exc) is doctest.DocTestFailure and {exc.example.want, exc.got} == {"True\n", "False\n"}:
                self.output_mismatches[item.nodeid] = {"expected": exc.example.want, "actual": exc.got}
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
            if (
                source.is_relative_to(root)
                and source.is_file()
                and not source.is_symlink()
                and source.stat().st_size <= 2 * 1024**2
            ):
                self.syntax_faults[node.nodeid] = {
                    "source": str(source.relative_to(root)),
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
        if type(exc) not in (AttributeError, TypeError):
            return
        # Tie a module-level failure directly to the exact file pytest tried to collect.
        path = Path(node.path)
        if path.is_symlink() or not path.is_file() or Path(call.excinfo.traceback[-1].path) != path:
            return
        if path.stat().st_size > 1024 * 1024:
            return
        data = path.read_bytes()
        if type(exc) is AttributeError:
            self.collection_faults[node.nodeid] = git_blob(data)
        else:
            self.new_test_type_errors[node.nodeid] = git_blob(data)

    def pytest_runtest_logreport(self, report):
        if report.nodeid in self.required:
            self.phases.setdefault(report.nodeid, {})[report.when] = report.outcome

    def pytest_sessionfinish(self, session, exitstatus):
        failures = {
            k: kind
            for k, kind in self.exceptions.items()
            if self.phases.get(k) == {"setup": "passed", "call": "failed", "teardown": "passed"}
        }
        body = {"spec_sha256": self.fingerprint, "exitstatus": int(exitstatus), "call_failures": failures}
        body["local_error_types"] = {k: self.local_errors[k] for k in failures if k in self.local_errors}
        if self.output_mismatches:
            body["doctest_mismatches"] = {k: v for k, v in self.output_mismatches.items() if k in failures}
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
        with Path("/tmp/halo-swe-actual-exceptions.json").open("x") as receipt:
            json.dump(body, receipt)


def pytest_configure(config):
    spec = os.environ.get("HALO_SWE_GATE_SPEC")
    if spec and not hasattr(config, "workerinput"):
        data = Path(spec).read_bytes()
        record = json.loads(data)
        config.pluginmanager.register(
            RequiredFailures(set(record["fail_to_pass"] + record["pass_to_pass"]), hashlib.sha256(data).hexdigest())
        )
