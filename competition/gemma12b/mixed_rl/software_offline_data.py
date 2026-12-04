"""Prepare the upstream, hash-verified pydicom download fixtures for networkless grading."""

import hashlib
import io
import json
import re
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare(directory, binding):
    if binding["upstream_repo"].lower() != "pydicom/pydicom" or not binding["public_image"].endswith(".7d361b3d"):
        return
    plugin = Path(__file__).with_name("software_pytest_offline.py").read_bytes()
    target = directory / "offline-data.tar"
    if (
        binding.get("offline_plugin_sha256") == hashlib.sha256(plugin).hexdigest()
        and target.is_file()
        and binding.get("offline_data_sha256") == file_digest(target)
    ):
        return

    def source(name):
        return json.loads(
            subprocess.check_output(
                [
                    "git",
                    "--git-dir=" + str(directory / "branches.git"),
                    "show",
                    f"{binding['base_commit']}:src/pydicom/data/{name}.json",
                ]
            )
        )

    urls, hashes = source("urls"), source("hashes")
    if urls.keys() != hashes.keys():
        raise ValueError("Incomplete upstream pydicom file hashes")
    entries = {}
    for name, url in sorted(urls.items()):
        match = re.fullmatch(
            r"https://github\.com/pydicom/pydicom-data/raw/([0-9a-f]{40})/((?:data_store/)?data/[^/]+)", url
        )
        if not match or not re.fullmatch(r"[\w.-]+\.dcm", name) or not re.fullmatch(r"[0-9a-f]{64}", hashes[name]):
            raise ValueError("Expected a pinned upstream medical imaging fixture and digest")
        entries[url] = (name, "https://raw.githubusercontent.com/pydicom/pydicom-data/" + match[1] + "/" + match[2])

    def fetch(item):
        name, raw = item
        with requests.get(raw, timeout=45) as resp:
            resp.raise_for_status()
            body = resp.content
        if hashlib.sha256(body).hexdigest() != hashes[name]:
            raise ValueError(f"Official test data hash mismatch for {name}")
        return "halo-offline-data/" + name, body

    with NamedTemporaryFile(dir=directory, delete=False) as temp:
        path = Path(temp.name)
    try:
        with tarfile.open(path, "w") as tar:

            def add(name, body):
                info = tarfile.TarInfo(name)
                info.size = len(body)
                info.mode = 0o444
                tar.addfile(info, io.BytesIO(body))

            manifest = {url: pair[0] for url, pair in entries.items()}
            add("halo-offline-data/urls.json", json.dumps(manifest, sort_keys=True).encode())
            add("software_pytest_offline.py", plugin)
            with ThreadPoolExecutor(max_workers=4) as pool:
                for name, body in pool.map(fetch, entries.values()):
                    add(name, body)
        binding.update(offline_data_sha256=file_digest(path), offline_plugin_sha256=hashlib.sha256(plugin).hexdigest())
        path.replace(target)
    finally:
        path.unlink(missing_ok=True)
