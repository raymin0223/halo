"""Opt-in training-only pytest plugin for a source-native suite with prevalidated order independence.

Load with -p swe_rl_pytest_gate, setting HALO_SWE_GATE_SPEC and a fresh HALO_SWE_GATE_REPORT.
Corroborate an early assertion against independent named native output. The official grader owns positive outcomes.
"""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import pytest


class RequiredTests:
    def __init__(self, config, output):
        self.output = output
        self.spec_hash = None
        self.required = {}
        self.observed = {}
        self.assertions = set()
        self.first_failure = None
        self.expected_order = []
        self.fallback = None
        self.session = None
        try:
            raw = Path(os.environ["HALO_SWE_GATE_SPEC"]).read_bytes()
            self.spec_hash = hashlib.sha256(raw).hexdigest()
            spec = json.loads(raw)
            if spec["order_verified"] is not True:
                self.fallback = "unverified_order"
                return
            for group in ("fail_to_pass", "pass_to_pass"):
                ids = spec[group]
                if not isinstance(ids, list):
                    raise ValueError("Invalid required IDs")
                for key in ids:
                    if not isinstance(key, str) or not key or key in self.required:
                        raise ValueError("Invalid or duplicate required ID")
                    self.required[key] = len(self.required)
        except (KeyError, OSError, ValueError, TypeError):
            self.fallback = "invalid_spec"
            return
        if not self.required:
            self.fallback = "no_required_tests"
        elif (
            getattr(config.option, "numprocesses", 0)
            or config.option.maxfail
            or config.pluginmanager.hasplugin("rerunfailures")
            or config.pluginmanager.hasplugin("flaky")
        ):
            self.fallback = "incompatible_pytest_execution"

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, session, items):
        self.session = session
        if self.fallback:
            return
        counts = Counter(item.nodeid for item in items)
        if session.testsfailed or any(counts[key] != 1 for key in self.required):
            self.fallback = "required_collection_incomplete_or_ambiguous"
            return
        # The trusted fixture manifest can freeze its fastest F2P tests first. Other items retain native order.
        items.sort(key=lambda item: self.required.get(item.nodeid, len(self.required)))
        self.expected_order = [item.nodeid for item in items]

    def pytest_collection_finish(self, session):
        if not self.fallback and self.expected_order != [item.nodeid for item in session.items]:
            self.fallback = "collection_order_changed"

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_makereport(self, item, call):
        # Record the real exception independently of assertion text embedded in a pytest report.
        if (
            call.when == "call"
            and item.nodeid in self.required
            and call.excinfo is not None
            and call.excinfo.errisinstance(AssertionError)
        ):
            self.assertions.add(item.nodeid)

    def pytest_runtest_logreport(self, report):
        if not self.expected_order or report.nodeid not in self.required:
            return
        self.observed.setdefault(report.nodeid, {})[report.when] = report.outcome
        if self.fallback or not report.failed:
            return
        if report.when != "call" or report.nodeid not in self.assertions or hasattr(report, "wasxfail"):
            self.fallback = "required_failure_without_comparable_assertion"
            return
        self.first_failure = report.nodeid
        self.session.shouldfail = f"Observed required assertion failure: {report.nodeid}"

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session, exitstatus):
        failure = (
            self.first_failure if not self.fallback and int(exitstatus) == int(pytest.ExitCode.TESTS_FAILED) else None
        )
        proof = {
            "decision": "required_failure" if failure else "native_full_suite",
            "first_failure": failure,
            "failure_exception": "AssertionError" if failure else None,
            "observed": self.observed,
            "fallback_reason": self.fallback,
            "exitstatus": int(exitstatus),
            "spec_sha256": self.spec_hash,
        }
        # Exclusive creation prevents reuse of a stale proof across candidates or controls.
        with self.output.open("x") as handle:
            json.dump(proof, handle, sort_keys=True)


def pytest_configure(config):
    path = os.environ.get("HALO_SWE_GATE_REPORT")
    if path and not hasattr(config, "workerinput"):
        output = Path(path)
        if output.exists():
            raise pytest.UsageError(f"Choose a fresh HALO_SWE_GATE_REPORT: {output}")
        config.pluginmanager.register(RequiredTests(config, output))
