#!/usr/bin/env bash
# Install the OpenHands controller without adding tools to the graded guest.
set -euo pipefail
cd "$(dirname "$0")/../../.."
runtime="$PWD/private_record/.venv-openhands"
export UV_CACHE_DIR="$PWD/private_record/cache/uv"
mkdir -p "$UV_CACHE_DIR"
if [[ ! -x "$runtime/bin/python" ]]; then
    uv --no-config venv --python python3.12 "$runtime"
fi
uv --no-config pip install --python "$runtime/bin/python" 'openhands-sdk==1.66.0' \
    'docker==7.2.0' 'pyarrow==26.0.1' 'huggingface-hub==1.33.0' 'pillow==13.0.0'
