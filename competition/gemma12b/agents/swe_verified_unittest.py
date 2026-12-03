"""Run the original serial Django test command and witness natural-order unittest outcomes.

This file also runs in old benchmark Python environments. Use only the standard library.
"""

import hashlib
import json
import os
import runpy
import sys
import unittest
from collections import Counter


def native_label(test, required):
    # Verbose unittest emits the first docstring line immediately before " ... ok/FAIL" when present.
    description = test.shortDescription()
    return description if description and description in required else str(test)


def suite_names(suite, required):
    """Inspect standard, repeatable suite lists without invoking another test discovery pass."""
    if isinstance(suite, unittest.TestCase):
        return [native_label(suite, required)]
    if not isinstance(suite, unittest.TestSuite) or not isinstance(suite._tests, (list, tuple)):
        raise ValueError("Uninspectable suite")
    names = []
    for item in suite._tests:
        names.extend(suite_names(item, required))
    return names


def test_assertion(test, error):
    if error[0] is not AssertionError:
        return False
    frame = error[2]
    while frame is not None:
        method = frame.tb_frame.f_code.co_name
        if method in ("setUp", "tearDown", "setUpClass", "tearDownClass", "doCleanups", "_callCleanup"):
            return False
        if method == test._testMethodName and frame.tb_frame.f_locals.get("self") is test:
            return True
        frame = frame.tb_next
    return False


def observe(runner, suite, required, proof):
    plan = suite_names(suite, required)
    counts = Counter(plan)
    proof["collection_complete"] = bool(plan) and all(counts[k] == 1 for k in required)
    proof["collected_count"] = len(plan)
    started = []
    stopped = []
    make_result = runner._makeResult

    def create():
        result = make_result()
        start, stop, success, failure, error = (
            result.startTest,
            result.stopTest,
            result.addSuccess,
            result.addFailure,
            result.addError,
        )

        def start_test(test):
            started.append(native_label(test, required))
            return start(test)

        def stop_test(test):
            stopped.append(native_label(test, required))
            return stop(test)

        def add_success(test):
            name = native_label(test, required)
            if name in required:
                proof["observed"][name] = {"call": "passed"}
            return success(test)

        def add_error(test, exc):
            name = native_label(test, required)
            if name in required:
                proof["observed"][name] = {"outcome": "error"}
            return error(test, exc)

        def add_failure(test, exc):
            failure(test, exc)
            name = native_label(test, required)
            if (
                name in required
                and counts[name] == 1
                and not proof["first_failure"]
                and not result.shouldStop
                and started == plan[: len(started)]
                and started[-1:] == [name]
                and test_assertion(test, exc)
            ):
                proof["first_failure"] = name
                proof["failure_display"] = str(test)
                proof["failure_unique"] = True
                proof["failure_exception"] = "AssertionError"
                proof["observed"][name] = {"call": "failed"}
                result.stop()

        result.startTest, result.stopTest, result.addSuccess = start_test, stop_test, add_success
        result.addFailure, result.addError = add_failure, add_error
        return result

    runner._makeResult = create
    return plan, started, stopped


def main():
    config, out, script, *args = sys.argv[1:]
    with open(config, "rb") as f:
        data = f.read()
    required = set(json.loads(data.decode("utf-8"))["required"])
    proof = {
        "decision": "inconclusive",
        "spec_sha256": hashlib.sha256(data).hexdigest(),
        "first_failure": None,
        "failure_exception": None,
        "observed": {},
        "runs": 0,
    }
    native_run = unittest.TextTestRunner.run

    def run(runner, suite):
        proof["runs"] += 1
        try:
            plan, started, stopped = observe(runner, suite, required, proof)
        except (AttributeError, TypeError, ValueError):
            return native_run(runner, suite)
        result = native_run(runner, suite)
        proof["started_count"] = len(started)
        proof["finished_count"] = len(stopped)
        natural = started == plan[: len(started)] and stopped == started and result.testsRun == len(started)
        proof["natural_order"] = natural
        if natural and proof["runs"] == 1:
            key = proof["first_failure"]
            if key and result.shouldStop and not result.errors and proof["observed"].get(key) == {"call": "failed"}:
                proof["decision"] = "required_failure"
            elif not key and started == plan and not result.shouldStop:
                proof["decision"] = "native_full_suite"
        return result

    unittest.TextTestRunner.run = run
    sys.argv = [script] + args
    sys.path[0] = os.path.dirname(os.path.abspath(script))
    try:
        runpy.run_path(script, run_name="__main__")
        proof["exitstatus"] = 0
    except SystemExit as exc:
        proof["exitstatus"] = exc.code or 0
        raise
    finally:
        with open(out, "x") as f:
            json.dump(proof, f, sort_keys=True)


if __name__ == "__main__":
    main()
