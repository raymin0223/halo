"""Prepare hash-verified upstream download fixtures for networkless grading."""

import hashlib
import io
import json
import re
import subprocess
import tarfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote, unquote

import requests

from competition.gemma12b.mixed_rl import software_evidence
from competition.gemma12b.mixed_rl.pool import atomic

FEEDPARSER_CHARDET_WHEEL = "chardet-5.2.0-py3-none-any.whl"
FEEDPARSER_CHARDET_URL = (
    "https://files.pythonhosted.org/packages/38/6f/f5fbc992a329ee4e0f288c1fe0e2ad9485ed064cac731ed2fe47dcc38cbf/"
    + FEEDPARSER_CHARDET_WHEEL
)
FEEDPARSER_CHARDET_SHA256 = "e1cf59446890a00105fe7b7912492ea04b6e6f06d4b742b2c788469e34c82970"
SMITH_MONAI_PYTEST_IMAGE = (
    "jyangballin/swesmith.x86_64.project-monai_1776_monai.a09c1f08",
    "sha256:ada19e0d27dadb991c5b6112e00f116b26359067d5298650eb2eeff7d8385af2",
)
SMITH_MONAI_PYTEST_WHEELS = (
    (
        "pytest_wheel_sha256",
        "pytest-8.3.4-py3-none-any.whl",
        "11/92/76a1c94d3afee238333bc0a42b82935dd8f9cf8ce9e336ff87ee14d9e1cf",
        "50e16d954148559c9a74109af1eaf0c945ba2d8f30f0a3d3335edde19788b6f6",
    ),
    (
        "iniconfig_wheel_sha256",
        "iniconfig-2.0.0-py3-none-any.whl",
        "ef/a6/62565a6e1cf69e10f5727360368e451d4b7f58beeac6173dc9db836a5b46",
        "b6a85871a79d2e3b22d2d1b94ac2824226a63c6b741c88f7ae975f18b6778374",
    ),
    (
        "pluggy_wheel_sha256",
        "pluggy-1.5.0-py3-none-any.whl",
        "88/5f/e351af9a41f866ac3f1fac4ca0613908d9a41741cfcf2228f4ad853b697d",
        "44e1ad92c8ca002de6377e165f3e0f1be63266ab4d554740532335b9d75ea669",
    ),
)
FVCORE_HTTP_IMAGE = (
    "jyangballin/swesmith.x86_64.facebookresearch_1776_fvcore.a491d5b9",
    "sha256:2e35005df8560abd2d1c7797f3d9d6d0e98ef12a3b2e18a05d7d5720364f3902",
)
FVCORE_HTTP_CASES = {
    ("facebookresearch__fvcore.a491d5b9.combine_file__s4s6z0sh", "52a7f78edca84ff0694b080487b037a7f5d01dbb"),
    ("facebookresearch__fvcore.a491d5b9.lm_rewrite__1df9kxnf", "33ad5f3622bd85c7147407a4fb570f6feabad99d"),
}
FVCORE_HTTP_URL = "https://www.facebook.com"
FVCORE_HTTP_SHA256 = "886327fcf66b6671af8f9fbcdf10ff67b43002501a7029cb9bd7d5ddc592af2a"
MONAI_DATA_URL = "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/"
MONAI_NGC_CASE = ("Project-MONAI__MONAI-5771", "8037fcdfb81a578b59966497f1184b8bc3215761")
MONAI_TORCH_CASE = ("Project-MONAI__MONAI-648", "cd1e7f3fb4a77a9958d71de7b326323c2f33336b")
MONAI_TORCH_WHEEL = "torch-1.4.0+cpu-cp38-cp38-linux_x86_64.whl"
MONAI_GYM_DOWNLOADS = {
    MONAI_NGC_CASE: {
        "https://api.ngc.nvidia.com/v2/models/nvidia/monaitoolkit/monai_spleen_ct_segmentation/versions/0.3.7/zip": "5aa01cc69272754f3126b764a2cd9e0d9095ced6e5a4ae23504a41ee77e5fbcb",
    },
    ("Project-MONAI__MONAI-6405", "79723cace5dbf3a7e9db55997e51629d08bed0ed"): {
        MONAI_DATA_URL
        + "ProstateX-0000_t2_tse_tra_4.nii.gz": "79202b407a54c61d446777718415845c278c0e28b12a940466c16cd5faf3603a",
        MONAI_DATA_URL
        + "ProstateX-0000_ep2d_diff_tra_7.nii.gz": "a61b2994426dc4fc1cb5192d7aee287446d3c4a57ee8802732fffb74e48bba0c",
    },
    ("Project-MONAI__MONAI-7000", "5a644e4edcc37e5c963e52fda6fab4c85b3ff02e"): {
        MONAI_DATA_URL + "CT_2D_head_fixed.mha": "06f2ce6fbf6a59f0874c735555fcf71717f631156b1b0697c1752442f7fc1cc5",
        MONAI_DATA_URL + "CT_2D_head_moving.mha": "a37c5fe388c38b3f4ac564f456277d09d3982eda58c4da05ead8ee2332360f47",
        MONAI_DATA_URL + "CT_IMAGE_cropped.nrrd": "66971ad17f0bac50e6082ed6a4dc1ae7093c30517137e53327b15a752327a1c0",
        "https://data.kitware.com/api/v1/file/62a0f067bddec9d0c4175c5a/download": "9c10df5829d0ea682cd51d42b8646e2e9cbe89ce42582fb5aa819f3be6716ccf",
        "https://data.kitware.com/api/v1/item/62a0f045bddec9d0c4175c44/download": "fb911fe9b5caa9f41750dfccd914f54dadf951f6d4f8b83d498e0480807f4903",
    },
    MONAI_TORCH_CASE: {
        "https://download.pytorch.org/whl/cpu/"
        + quote(MONAI_TORCH_WHEEL): "62c7c77916cc291ec021491c1a79758ec07e127e57ea6010ede35a520a91d037",
    },
}


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare_gym(directory, binding):
    """Stage the exact public files requested by the pinned MONAI tests."""
    downloads = MONAI_GYM_DOWNLOADS.get((binding["instance_id"], binding["base_commit"]))
    if downloads is None:
        return False
    plugin = Path(__file__).with_name("software_pytest_offline.py").read_bytes()
    plugin_hash = hashlib.sha256(plugin).hexdigest()
    target = directory / "offline-data.tar"
    if (
        binding.get("offline_plugin_sha256") == plugin_hash
        and target.is_file()
        and binding.get("offline_data_sha256") == file_digest(target)
    ):
        return False
    names = {url: unquote(url.rsplit("/", 1)[1]) for url in downloads}
    counts = Counter(names.values())
    manifest = {url: name if counts[name] == 1 else downloads[url] for url, name in names.items()}
    files = [
        ("software_pytest_offline.py", plugin),
        ("halo-offline-data/urls.json", json.dumps(manifest, sort_keys=True).encode()),
    ]
    for url, expected in downloads.items():
        with requests.get(url, timeout=60) as response:
            response.raise_for_status()
            data = response.content
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Official MONAI fixture hash mismatch for {manifest[url]}")
        files.append(("halo-offline-data/" + manifest[url], data))
    archive = software_evidence.archive(files)
    atomic(target, archive)
    binding.update(offline_data_sha256=hashlib.sha256(archive).hexdigest(), offline_plugin_sha256=plugin_hash)
    return True


def smith_wheels(directory, binding):
    cache = directory.parent.parent / "smith-dependencies"
    if binding.get("upstream_repo", "").lower() == "kurtmckee/feedparser" and binding["public_image"].endswith(
        ".cad965a3"
    ):
        return (
            (
                cache / FEEDPARSER_CHARDET_WHEEL,
                "chardet_wheel_sha256",
                FEEDPARSER_CHARDET_URL,
                FEEDPARSER_CHARDET_SHA256,
            ),
        )
    if (binding.get("public_image"), binding.get("image_id")) == SMITH_MONAI_PYTEST_IMAGE:
        # The stock environment switches to Python 3.10 after installing these in Python 3.12.
        return tuple(
            (cache / name, field, f"https://files.pythonhosted.org/packages/{path}/{name}", digest)
            for field, name, path, digest in SMITH_MONAI_PYTEST_WHEELS
        )
    return ()


def prepare_fvcore_http(directory, binding):
    """Stage the captured public response used by the stock HTTP I/O test."""
    plugin = Path(__file__).with_name("software_pytest_offline.py").read_bytes()
    plugin_hash = hashlib.sha256(plugin).hexdigest()
    target = directory / "offline-data.tar"
    if (
        binding.get("offline_plugin_sha256") == plugin_hash
        and target.is_file()
        and binding.get("offline_data_sha256") == file_digest(target)
    ):
        return
    name = "fvcore-facebook.html"
    body = (directory.parent.parent / "smith-dependencies" / name).read_bytes()
    if hashlib.sha256(body).hexdigest() != FVCORE_HTTP_SHA256:
        raise ValueError("Pinned fvcore HTTP response changed")
    archive = software_evidence.archive(
        [
            ("software_pytest_offline.py", plugin),
            ("halo-offline-data/urls.json", json.dumps({FVCORE_HTTP_URL: name}).encode()),
            ("halo-offline-data/" + name, body),
        ]
    )
    atomic(target, archive)
    binding.update(offline_data_sha256=hashlib.sha256(archive).hexdigest(), offline_plugin_sha256=plugin_hash)


def prepare(directory, binding):
    if (
        (binding.get("public_image"), binding.get("image_id")) == FVCORE_HTTP_IMAGE
        and (binding.get("instance_id"), binding.get("base_commit")) in FVCORE_HTTP_CASES
    ):
        prepare_fvcore_http(directory, binding)
        return
    if wheels := smith_wheels(directory, binding):
        for wheel, field, url, expected in wheels:
            if not wheel.is_file() or file_digest(wheel) != expected:
                with requests.get(url, timeout=45) as response:
                    response.raise_for_status()
                    body = response.content
                if hashlib.sha256(body).hexdigest() != expected:
                    raise ValueError(f"Hash mismatch for {wheel.name}")
                atomic(wheel, body)
            binding[field] = expected
        return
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
