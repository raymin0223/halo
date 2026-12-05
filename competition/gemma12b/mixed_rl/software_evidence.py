"""Collect isolated native test evidence and retain unsuccessful controls for diagnosis."""

import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path

PLUGIN = Path(__file__).with_name("software_pytest_evidence.py")
CURRENT_PLUGIN_SHA256 = hashlib.sha256(PLUGIN.read_bytes()).hexdigest()
LEGACY_PLUGIN_SHA256 = "c11fc1c8f7cc9771345facae724b9549d8b5e921786a3c479bc514a69a65aca2"
MODULE_ATTRIBUTE_PLUGIN_SHA256 = "7b25fc9002a42e91d59e3563edb009879c4b403a784d3cc0873f7e56eb162916"
TRIO_COLLECTION_PLUGIN_HASHES = {
    CURRENT_PLUGIN_SHA256,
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
    if record.get("plugin_sha256") in SYNTAX_PLUGIN_HASHES:
        for k, comparison in record.get("doctest_mismatches", {}).items():
            if record["call_failures"].get(k) == "DocTestFailure" and {
                comparison["expected"],
                comparison["actual"],
            } == {"True\n", "False\n"}:
                failures.add(k)
    return failures


def actual(container, deployed_digest):
    record = get_json(container, "/tmp/halo-swe-actual-exceptions.json")
    record["plugin_sha256"] = deployed_digest
    return record


def preserve(folder, destination, report):
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "native-receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    for name in ("test_output.txt", "run_instance.log", "report.json"):
        path = folder / name
        if path.is_file():
            shutil.copyfile(path, destination / name)


def preserve_control_deadline(run_id, folder, dest, binding, patch_bytes):
    """Bind a grader deadline to a real, resource-limited native control container."""
    limits = json.loads(Path(run_id + "-limits.json").read_bytes())
    if limits.get("status") == "deadline" and limits.get("actual_container_limits") and (folder / "eval.sh").is_file():
        preserve(
            folder,
            dest,
            {
                "status": "timeout",
                "source_timeout": limits.get("whole_case_timeout_seconds", 300),
                "deadline": "whole_case",
                "binding": binding,
                "patch_sha256": hashlib.sha256(patch_bytes).hexdigest(),
            },
        )
