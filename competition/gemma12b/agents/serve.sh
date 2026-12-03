#!/usr/bin/env bash
# Serve the local Gemma checkpoint for interactive text and tool-use benchmarks.
set -euo pipefail
if [[ $# != 4 ]]; then
    echo "Usage: bash serve.sh CHECKPOINT_PATH MODEL_ALIAS PORT GPU_LIST" >&2
    exit 2
fi
if [[ ! $4 =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "GPU_LIST must contain comma-separated GPU indices." >&2
    exit 2
fi
model=$(realpath -e "$1")
alias_name=$2
port=$3
gpus=$4
cd "$(dirname "$0")/../../.."
runtime="$PWD/private_record/.venv-agent-serve"
base="$PWD/private_record/models/gemma-4-12B-it"
if [[ ! -x "$runtime/bin/vllm" ]]; then
    echo "Run bash competition/gemma12b/agents/setup_serve.sh first." >&2
    exit 1
fi
site="$runtime/lib/python3.12/site-packages"
for lib in "$site"/nvidia/*/lib "$site/torch/lib"; do
    export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done
export PATH="$runtime/bin:$PATH" PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="$gpus" VLLM_HOST_IP=127.0.0.1
export HF_HOME="$PWD/private_record/cache/huggingface" HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export VLLM_CACHE_ROOT="$PWD/private_record/cache/vllm-agent"
export TRITON_CACHE_DIR="$PWD/private_record/cache/triton-agent"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
# Transformers 5.24 saves full-attention shapes per layer. vLLM 0.26 reads the
# earlier two scalar fields, so derive those fields from the checkpoint itself.
overrides=$("$runtime/bin/python" - "$model/config.json" <<'PYCONFIG'
import json
import sys
from pathlib import Path
config = json.loads(Path(sys.argv[1]).read_text())["text_config"]
updates = {}
if config.get("per_layer_config"):
    overrides = {int(i): values for i, values in config["per_layer_config"].items()}
    full = [i for i, kind in enumerate(config["layer_types"]) if kind == "full_attention"]
    if set(overrides) != set(full):
        raise ValueError("The serving runtime supports uniform full-attention overrides.")
    for name, legacy in (("num_key_value_heads", "num_global_key_value_heads"), ("head_dim", "global_head_dim")):
        values = {overrides[i][name] for i in full}
        if len(values) != 1:
            raise ValueError(f"Heterogeneous full-attention {name} cannot be represented by vLLM 0.26.")
        updates[legacy] = values.pop()
print(json.dumps({"text_config": updates} if updates else {}))
PYCONFIG
)
IFS=, read -r -a devices <<< "$gpus"
replicas=${HALO_EVAL_REPLICAS:-1}
if ! [[ $replicas =~ ^[1-9][0-9]*$ ]] || (( ${#devices[@]} % replicas != 0 )); then
    echo "The replica count must divide the number of GPUs." >&2
    exit 2
fi
images=${HALO_EVAL_IMAGES:-0}
exec "$runtime/bin/vllm" serve "$model" --tokenizer "$base" --chat-template "$base/chat_template.jinja" \
    --hf-overrides "$overrides" --generation-config "$base" --override-generation-config '{"max_new_tokens":32768}' \
    --host 127.0.0.1 --port "$port" --served-model-name "$alias_name" \
    --default-chat-template-kwargs '{"enable_thinking":true}' --tool-call-parser gemma4 \
    --enable-auto-tool-choice --reasoning-parser gemma4 --dtype bfloat16 \
    --tensor-parallel-size "$(( ${#devices[@]} / replicas ))" --data-parallel-size "$replicas" --api-server-count 1 \
    --max-model-len "${HALO_EVAL_CONTEXT:-131072}" --max-num-seqs "${HALO_EVAL_BATCH:-4}" \
    --gpu-memory-utilization 0.80 --enforce-eager --enable-prefix-caching --disable-uvicorn-access-log \
    --limit-mm-per-prompt "{\"image\":$images,\"audio\":0,\"video\":0}"
