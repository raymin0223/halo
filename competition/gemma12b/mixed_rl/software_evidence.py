"""Collect isolated native test evidence and retain unsuccessful controls for diagnosis."""

import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path

PLUGIN = Path(__file__).with_name("software_pytest_evidence.py")
BUG_EXCEPTIONS = {
    "AssertionError",
    "TypeError",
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
    stream, _ = container.get_archive(path)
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
        or record.get("plugin_sha256") != hashlib.sha256(PLUGIN.read_bytes()).hexdigest()
        or record.get("spec_sha256") != spec_hash
        or record.get("exitstatus") != 1
    ):
        return set()
    return {k for k, reason in record["call_failures"].items() if reason in BUG_EXCEPTIONS}


def actual(container):
    record = get_json(container, "/tmp/halo-swe-actual-exceptions.json")
    record["plugin_sha256"] = hashlib.sha256(PLUGIN.read_bytes()).hexdigest()
    return record


def preserve(folder, destination, report):
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "native-receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    for name in ("test_output.txt", "run_instance.log", "report.json"):
        path = folder / name
        if path.is_file():
            shutil.copyfile(path, destination / name)
