"""Stop on a required assertion while preserving the original pytest collection and execution order."""

import json
import os
from collections import Counter
from pathlib import Path

import pytest
from swe_rl_pytest_gate import RequiredTests


class VerifiedTests(RequiredTests):
    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, session, items):
        native = list(items)
        self.native_ids = [item.nodeid for item in native]
        self.executed = []
        self.session = session
        counts = Counter(self.native_ids)
        if session.testsfailed or any(counts[k] != 1 for k in self.required):
            self.fallback = "required_collection_incomplete_or_ambiguous"
        if not self.fallback:
            self.expected_order = self.native_ids

    def pytest_runtest_logstart(self, nodeid, location):
        self.executed.append(nodeid)

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session, exitstatus):
        super().pytest_sessionfinish(session, exitstatus)
        proof = json.loads(self.output.read_text())
        native = getattr(self, "native_ids", [])
        ran = getattr(self, "executed", [])
        proof.update(
            order="native",
            collection_count=len(native),
            executed_count=len(ran),
            native_prefix=bool(ran) and ran == native[: len(ran)],
            all_executed=bool(ran) and len(set(ran)) == len(ran) and (ran == native or ran == self.expected_order),
        )
        self.output.write_text(json.dumps(proof))


def pytest_configure(config):
    output = Path(os.environ["HALO_SWE_GATE_REPORT"])
    if output.exists():
        raise pytest.UsageError("The Verified sidecar already exists")
    config.pluginmanager.register(VerifiedTests(config, output))
