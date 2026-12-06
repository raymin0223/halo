"""A Django unittest witness may stop only on a unique required test's own failure."""

import importlib
import io
import unittest
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("mode", "expected_count", "early"),
    [("target", 2, True), ("setup", 3, False), ("unrelated", 3, False), ("pass", 3, False)],
)
def test_native_prefix_and_failed_phase(monkeypatch, mode, expected_count, early):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "competition/gemma12b/agents"))
    witness = importlib.import_module("swe_verified_unittest")

    class NativeChecks(unittest.TestCase):
        def setUp(self):
            if mode == "setup" and self._testMethodName == "test_required":
                self.fail("Setup assertion")

        def test_first(self):
            self.assertNotEqual(mode, "unrelated")

        def test_required(self):
            """required display name"""
            self.assertNotEqual(mode, "target")

        def test_last(self):
            pass

    suite = unittest.TestSuite(NativeChecks(name) for name in ("test_first", "test_required", "test_last"))
    runner = unittest.TextTestRunner(stream=io.StringIO())
    proof = {"observed": {}, "first_failure": None}
    name = "required display name"
    plan, started, finished = witness.observe(runner, suite, {name}, proof)
    result = runner.run(suite)
    assert result.testsRun == expected_count
    assert started == finished == plan[:expected_count]
    assert result.shouldStop is early
    assert proof["first_failure"] == (name if early else None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
