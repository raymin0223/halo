#!/usr/bin/env bash
# Install the official AppWorld runtime and verify the protected data bundle.
set -euo pipefail
cd "$(dirname "$0")/../../.."
umask 077
runtime="$PWD/private_record/.venv-appworld"
export APPWORLD_ROOT="$PWD/private_record/sources/appworld"
export APPWORLD_CACHE="$PWD/private_record/cache/appworld"
export UV_CACHE_DIR="$PWD/private_record/cache/uv-appworld"
export PYTHON_DOTENV_DISABLED=1
mkdir -p "$APPWORLD_ROOT" "$APPWORLD_CACHE"
if [[ ! -x "$runtime/bin/python" ]]; then
    uv --no-config venv --python python3.12 "$runtime"
fi
uv --no-config pip install --python "$runtime/bin/python" 'appworld==0.1.3.post1' 'Jinja2==3.1.6'
if [[ ! -f "$runtime/lib/python3.12/site-packages/appworld/apps/spotify/models.py" ]]; then
    "$runtime/bin/appworld" install
fi
PYTHONPATH="$PWD/competition/gemma12b/agents" "$runtime/bin/python" - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from shutil import copyfileobj

from app import AWM_REVISION, AWM_TASKS, BUNDLE, STORE, checksum
from appworld.common.constants import PASSWORD, SALT
from appworld.common.utils import unpack_bundle

files = (
    ("data-0.1.0.bundle", "https://s3.us-west-2.amazonaws.com/appworld.dev/data-0.1.0.bundle", BUNDLE),
    ("gen_tasks.jsonl",
     f"https://huggingface.co/datasets/Snowflake/AgentWorldModel-1K/resolve/{AWM_REVISION}/gen_tasks.jsonl", AWM_TASKS),
)
for name, url, expected in files:
    target = STORE / name
    if not target.exists():
        with TemporaryDirectory(dir=STORE) as stage:
            temp = Path(stage) / name
            with urlopen(url, timeout=90) as response, temp.open("wb") as dst:
                copyfileobj(response, dst)
            if checksum(temp) != expected:
                raise ValueError(f"Upstream checksum mismatch for {name}")
            temp.replace(target)
    if checksum(target) != expected:
        raise ValueError(f"Local checksum mismatch for {name}")
if not (STORE / "data").exists():
    with TemporaryDirectory(dir=STORE) as stage:
        unpack_bundle(bundle_file_path=str(STORE / "data-0.1.0.bundle"), base_directory=stage, password=PASSWORD, salt=SALT)
        (Path(stage) / "data").rename(STORE / "data")
PY
"$runtime/bin/python" competition/gemma12b/agents/app.py verify
