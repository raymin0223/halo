"""Collect isolated native test evidence and retain unsuccessful controls for diagnosis."""

import hashlib
import io
import json
import os
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from competition.gemma12b.mixed_rl.pool import atomic, canonical
from competition.gemma12b.mixed_rl.software_limits import NATIVE_TEST_SECONDS

PLUGIN = Path(__file__).with_name("software_pytest_evidence.py")
TEST_RUNTIME = re.compile(r"(?im)^\S.*? - INFO - Test Runtime: ([0-9]+(?:\.[0-9]+)?) seconds\s*$")
CURRENT_PLUGIN_SHA256 = hashlib.sha256(PLUGIN.read_bytes()).hexdigest()
LEGACY_PLUGIN_SHA256 = "c11fc1c8f7cc9771345facae724b9549d8b5e921786a3c479bc514a69a65aca2"
MODULE_ATTRIBUTE_PLUGIN_SHA256 = "7b25fc9002a42e91d59e3563edb009879c4b403a784d3cc0873f7e56eb162916"
EXPECTED_EXCEPTION_PLUGIN_SHA256 = "325f67b5732431e5769c98e3d8bd9ad68c58f2ae1321622c56fdd6ab54138a3a"
EXPECTED_WARNING_PLUGIN_SHA256 = "de3e996bef6ab89e5a6b40e8c0fde4459c2f67baffeb0a4331dd2a31792c0765"
CALLABLE_EXPECTATION_PLUGIN_SHA256 = "12d7a966da5b5be795de793eb8ecf5ac70f5a232fdb5a5daee119975bc4bfe86"
QRCODE_GUARD_PLUGIN_SHA256 = "b2d200faa10444949194a9ebc4ba5d04c114d84d8332e875d076ea7bbbd07ba2"
RUNTIME_WITNESS_PLUGIN_HASHES = {
    CURRENT_PLUGIN_SHA256,
    "9ffe12cdad4c2ea5adb7c3a149a89440955f3edaa25b275353c3744af3a8d738",
}
WARNING_EXPECTATION_PLUGIN_HASHES = {
    *RUNTIME_WITNESS_PLUGIN_HASHES,
    EXPECTED_WARNING_PLUGIN_SHA256,
    CALLABLE_EXPECTATION_PLUGIN_SHA256,
    QRCODE_GUARD_PLUGIN_SHA256,
    "ebc65f5dc9c8addf6392ad48d91b9cca7347676b2d374ba10801929546002d96",
}
TRIO_COLLECTION_PLUGIN_HASHES = {
    *WARNING_EXPECTATION_PLUGIN_HASHES,
    EXPECTED_EXCEPTION_PLUGIN_SHA256,
    "7f46db38ba89e4f3ab3623eda15074600b7f39ce31384d54b22fa21c64b856c6",
    "8d083d8a1fe2e543af2115d075cc12f507bb0dc5f9f11ef4b95ed349d114a5c1",
}
SYNTAX_PLUGIN_HASHES = {
    *TRIO_COLLECTION_PLUGIN_HASHES,
    MODULE_ATTRIBUTE_PLUGIN_SHA256,
    "e59e2614b8a479e13a88da807aaedbee432bb6f2a1c5835e6b03d21a033371ec",
    "ad4be98860a34f094183932e44c0fb9d00d48a137a16546d3870245ac82a3d99",
}
IMPORT_PLUGIN_SHA256 = "a9e5fd7e6eea29612011274698028b7f8f0ae1b83c6e3023e7ac8b386c0e916c"
COLLECTION_PLUGIN_SHA256 = "384270cfecd0d355d54c000abb42fb06b8251a876d4e328775d5a479eec52c0f"
UNITTEST_PLUGIN_SHA256 = "3191ca6317898479d41b189a59266f6caa40386ef568863316379d22b810890b"
TYPED_PLUGIN_SHA256 = "caa034dfa55e7b9abb29f247547b21a1ae99314c6dc6255f92b025fbd0a1b315"
GO_START = re.compile(r"^\s*=== RUN\s+(\S+)$")
GO_END = re.compile(r"^\s*--- (PASS|FAIL|SKIP): (\S+) \([0-9]+(?:\.[0-9]+)?s\)$")


def typed_observer(digest):
    return digest in (
        TYPED_PLUGIN_SHA256,
        UNITTEST_PLUGIN_SHA256,
        COLLECTION_PLUGIN_SHA256,
        IMPORT_PLUGIN_SHA256,
        *SYNTAX_PLUGIN_HASHES,
    )


BUG_EXCEPTIONS = {
    "AssertionError",
    "TypeError",
    "UnboundLocalError",
    "ValueError",
    "KeyError",
    "IndexError",
    "AttributeError",
    "NotImplementedError",
    "ZeroDivisionError",
}


def archive(files):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w") as tar:
        for name, data in files:
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    return output.getvalue()


def get_json(container, path):
    from docker.errors import NotFound  # noqa: PLC0415

    try:
        stream, _ = container.get_archive(path)
    except NotFound:
        # A deadline or failed pytest startup can leave no plugin output. The native
        # runner owns timeout/error classification; the verifier still requires its proofs.
        return {}
    chunks = bytearray()
    for chunk in stream:
        chunks.extend(chunk)
        if len(chunks) > 2 * 1024**2:
            raise ValueError("Native test evidence exceeds the two-MiB limit")
    with tarfile.open(fileobj=io.BytesIO(chunks)) as tar:
        member = tar.next()
        if member is None or not member.isfile():
            raise ValueError("Missing required test evidence")
        return json.load(tar.extractfile(member))


def failures(record, spec_hash):
    if (
        not record
        or (record.get("plugin_sha256") != LEGACY_PLUGIN_SHA256 and not typed_observer(record.get("plugin_sha256")))
        or record.get("spec_sha256") != spec_hash
        or record.get("exitstatus") != 1
    ):
        return set()
    failures = {k for k, reason in record["call_failures"].items() if reason in BUG_EXCEPTIONS}
    failures.update(typed_failures(record, spec_hash, ("NameError", "builtins.NameError")))
    if record.get("plugin_sha256") in (*WARNING_EXPECTATION_PLUGIN_HASHES, EXPECTED_EXCEPTION_PLUGIN_SHA256):
        failures.update(
            node
            for node in record.get("missing_expected_exceptions", ())
            if record["call_failures"].get(node) == "Failed"
        )
    if record.get("plugin_sha256") in WARNING_EXPECTATION_PLUGIN_HASHES:
        failures.update(
            node
            for node in record.get("missing_expected_warnings", ())
            if record["call_failures"].get(node) == "Failed"
        )
    if record.get("plugin_sha256") in SYNTAX_PLUGIN_HASHES:
        for k, comparison in record.get("doctest_mismatches", {}).items():
            if record["call_failures"].get(k) == "DocTestFailure" and {
                comparison["expected"],
                comparison["actual"],
            } == {"True\n", "False\n"}:
                failures.add(k)
    return failures


def typed_failures(record, spec_hash, expected):
    """Return call failures of the pinned exception type from the verified observer."""
    if (
        not typed_observer(record.get("plugin_sha256"))
        or record.get("spec_sha256") != spec_hash
        or record.get("exitstatus") != 1
    ):
        return set()
    return {
        node
        for node, kind in record.get("call_failures", {}).items()
        if (kind, record.get("local_error_types", {}).get(node)) == expected
    }


def go_test_outcomes(text, required):
    """Read completed stock Go tests and omit names with conflicting package outcomes."""
    starts = Counter()
    ends = defaultdict(Counter)
    for line in text.splitlines():
        if (started := GO_START.fullmatch(line)) and started[1] in required:
            starts[started[1]] += 1
        elif (finished := GO_END.fullmatch(line)) and finished[2] in required:
            ends[finished[2]][finished[1]] += 1
    return {
        node: next(iter(outcomes))
        for node, outcomes in ends.items()
        if len(outcomes) == 1 and sum(outcomes.values()) == starts[node]
    }


def actual(container, deployed_digest):
    record = get_json(container, "/tmp/halo-swe-actual-exceptions.json")
    record["plugin_sha256"] = deployed_digest
    return record


def test_runtime_seconds(log):
    try:
        matches = TEST_RUNTIME.findall(log.read_text(errors="replace"))
    except FileNotFoundError:
        return None
    return float(matches[0]) if len(matches) == 1 else None


def completed_within_test_limit(report, log):
    """Reuse a control with measured runtime or a recorded deadline at most 240 seconds."""
    seconds = test_runtime_seconds(log)
    if seconds is not None:
        return seconds <= NATIVE_TEST_SECONDS
    limit = report.get("source_timeout")
    return type(limit) is int and 0 < limit <= NATIVE_TEST_SECONDS


def recover_control_evidence(task, folder, gold_patch, binding, score):
    """Rebuild receipts from completed, bound native runs without rerunning either patch."""
    saved = {}
    for name, expected in (("negative", 0.0), ("positive", 1.0)):
        logs = folder / f"logs-{name}"
        path = logs / "native-receipt.json"
        if not path.is_file():
            return {}
        report = json.loads(path.read_bytes())
        if (
            report.get("status") != "completed"
            or report.get("binding") != binding
            or not completed_within_test_limit(report, logs / "run_instance.log")
        ):
            return {}
        patch = b"" if name == "negative" else gold_patch.read_bytes()
        patch_sha = hashlib.sha256(patch).hexdigest()
        if name == "positive" and patch_sha != binding["positive_diff_sha256"]:
            return {}
        evidence = {"patch": patch.decode(), "patch_sha256": patch_sha, "report": report}
        try:
            if score(task, evidence) != expected:
                return {}
        except (KeyError, ValueError):
            return {}
        saved[name] = canonical(evidence)
    return saved


def preserve(folder, destination, report):
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("test_output.txt", "run_instance.log", "report.json"):
        path = folder / name
        target = destination / name
        if path.is_file():
            atomic(target, path.read_bytes())
        else:
            target.unlink(missing_ok=True)
    if guest_memory := os.environ.get("HALO_SWE_CONTROL_GUEST_MEMORY_GIB"):
        report = {**report, "guest_memory_gib": int(guest_memory)}
    atomic(destination / "native-receipt.json", (json.dumps(report, indent=2) + "\n").encode())


def preserve_case_deadline(run_id, folder, dest, binding, patch_bytes, *, source_timed_out=False):
    """Record a deadline for a bound native run, preserving an earlier source timeout."""
    limits = json.loads(Path(run_id + "-limits.json").read_bytes())
    if limits.get("status") == "deadline" and limits.get("actual_container_limits") and (folder / "eval.sh").is_file():
        preserve(
            folder,
            dest,
            {
                "status": "timeout",
                "source_timeout": (
                    limits["source_test_script_timeout_seconds"]
                    if source_timed_out
                    else limits.get("whole_case_timeout_seconds", 300)
                ),
                "deadline": "source_test" if source_timed_out else "whole_case",
                "binding": binding,
                "patch_sha256": hashlib.sha256(patch_bytes).hexdigest(),
            },
        )
