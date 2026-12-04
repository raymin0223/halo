"""Fetch the fixed AReaL database snapshots and check each Hub object before publication."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "private_record/sources/tau_sft"
REV = "86971dc03da6e7c1a7933295e05b84aab8215386"
HUB = "https://huggingface.co"
REPO = "inclusionAI/AReaL-tau2-data"


SNAPSHOT_DIGESTS = {
    "tau2_airline_db.json": "1af9fea6e03ca7ca15a22bb3fcaf3e351393e3fc9070b6777947da8996f7531b",
    "tau2_airline_new_db_1.json": "b69dbaee93456de6a612bd2ea5174225afe746be4e109c075a9f4db15aaa56c3",
    "tau2_airline_new_db_2.json": "a8a5201ee4f4959bd38787089957029846f79760bf26a9756f996aab166cf1ad",
    "tau2_airline_new_db_3.json": "82255bf2b6c92de4328b401c1a7d8b844d4bdd15746fe00575ee36b2044732b1",
    "tau2_retail_new_db_1.json": "785b3fe40f8f9e9ac033bf3071c3f3bd27da4108ce68532fb4170be5d3a1c07e",
    "tau2_retail_new_db_2.json": "4cfa2f845239052f0e062328dbfb2b41477639079c123e957a473f9e192c0e4a",
    "tau2_retail_new_db_3.json": "2d872f166fa11da78df4dba12905e8dcf2e71d1873ec2a8f0c26c7d2a686e6e7",
    "tau2_retail_new_db_4.json": "00b2095d6351c958b546561f791663c413e83346b1becf59cd55a1c3a49b749b",
    "tau2_telecom_db.toml": "562d647ef9d7df8df91eafd8ee76036e707c8f9e32aaedc4a7fde06975aea2c0",
}


def fetch_snapshots():
    with urlopen(f"{HUB}/api/datasets/{REPO}/tree/{REV}/tau2_rl_database", timeout=45) as response:
        objects = json.load(response)

    def download(obj):
        remote = Path(obj["path"])
        if remote.parent != Path("tau2_rl_database") or obj["type"] != "file":
            raise ValueError(f"Unexpected snapshot {remote}")
        target = SOURCE / remote
        target.parent.mkdir(parents=True, exist_ok=True)
        data = target.read_bytes() if target.exists() else None
        if data is None:
            with urlopen(f"{HUB}/datasets/{REPO}/resolve/{REV}/{quote(str(remote))}", timeout=120) as response:
                data = response.read()
        if "lfs" in obj:
            valid = hashlib.sha256(data).hexdigest() == obj["lfs"]["oid"]
        else:
            valid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == obj["oid"]
        if not valid or len(data) != obj["size"] or hashlib.sha256(data).hexdigest() != SNAPSHOT_DIGESTS[remote.name]:
            raise ValueError(f"Corrupt snapshot: {remote}")
        if not target.exists():
            with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                handle.write(data)
            Path(handle.name).replace(target)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, objects))


if __name__ == "__main__":
    fetch_snapshots()
