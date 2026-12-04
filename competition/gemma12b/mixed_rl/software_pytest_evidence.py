"""Record actual call-phase exception types without changing collection, order, or outcomes."""

import hashlib
import json
import os
from pathlib import Path

import pytest


class RequiredFailures:
    def __init__(self, required, fingerprint):
        self.required = required
        self.fingerprint = fingerprint
        self.exceptions = {}
        self.phases = {}

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_makereport(self, item, call):
        if item.nodeid in self.required and call.when == "call" and call.excinfo is not None:
            self.exceptions[item.nodeid] = call.excinfo.type.__name__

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
