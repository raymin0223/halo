#!/usr/bin/env bash
# Install the loopback Gemma serving stack into the persistent evaluation workspace.
set -euo pipefail
cd "$(dirname "$0")/../../.."
runtime="$PWD/private_record/.venv-agent-serve"
export UV_CACHE_DIR="$PWD/private_record/cache/uv"
mkdir -p "$UV_CACHE_DIR"
if [[ ! -x "$runtime/bin/python" ]]; then
    uv --no-config venv --python python3.12 "$runtime"
fi
torch_url='https://download.pytorch.org/whl/cu130/torch-2.11.0%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=96911323dcfcd42028c7e8edde7bdf25bb187753234e8775f0f3f112e86a22db'
uv --no-config pip install --python "$runtime/bin/python" "torch @ $torch_url" \
    'vllm==0.26.0' 'transformers==5.12.1' 'torchaudio==2.11.0' 'torchvision==0.26.0'
