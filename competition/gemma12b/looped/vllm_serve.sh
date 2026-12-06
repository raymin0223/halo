#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 5 || ! $4 =~ ^[0-9]+(,[0-9]+)*$ || ! $5 =~ ^[123]$ ]]; then
    echo "Usage: vllm_serve.sh CHECKPOINT ALIAS PORT GPU_LIST PASSES" >&2
    exit 2
fi
checkpoint=$(realpath -e "$1")
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
runtime="$PWD/private_record/.venv-agent-serve"
site="$runtime/lib/python3.12/site-packages"
for lib in "$site"/nvidia/*/lib "$site/torch/lib"; do
    export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done
plugin="$here/vllm_plugin"
metadata="$PWD/private_record/cache/looped-gemma-vllm-plugin"
mkdir -p "$metadata"
(
    flock -x 9
    cd "$plugin"
    "$runtime/bin/python" setup.py egg_info --egg-base "$metadata" >/dev/null
) 9>"$metadata/.lock"
export PYTHONPATH="$here:$plugin:$metadata${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_PLUGINS=halo_looped_gemma PATH="$runtime/bin:$PATH" PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="$4" VLLM_HOST_IP=127.0.0.1
export HF_HOME="$PWD/private_record/cache/huggingface" HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export VLLM_CACHE_ROOT="$PWD/private_record/cache/vllm-agent" TRITON_CACHE_DIR="$PWD/private_record/cache/triton-agent"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
IFS=, read -ra devices <<< "$4"
overrides=$("$runtime/bin/python" - "$checkpoint/config.json" "$5" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_bytes())
if config.get("architectures") not in (["LoopedGemmaForConditionalGeneration"], ["LoopedGemma4E4BForConditionalGeneration"]):
    raise ValueError("Expected a converted Gemma 4 12B or E4B checkpoint")
variant = config.get("loop_variant", "inkling")
if variant not in {"inkling", "dory"}:
    raise ValueError(f"Unsupported loop variant {variant!r}")
options = dict(architectures=config["architectures"], loop_variant=variant, loop_num_passes=int(sys.argv[2]))
if variant == "inkling":
    options["loop_gate_rank"] = config["loop_gate_rank"]
    options["loop_reader_layout"] = config.get("loop_reader_layout", "shared")
else:
    options["loop_boundary"] = config.get("loop_boundary", "anchor_scale_v1")
print(json.dumps(options))
PY
)
if [[ "$overrides" == *'"LoopedGemma4E4BForConditionalGeneration"'* ]]; then
    base="$PWD/private_record/models/gemma-4-E4B-it"
    context=131072
else
    base="$PWD/private_record/models/gemma-4-12B-it"
    context=262144
fi
served_names=("$2")
batch=${HALO_EVAL_BATCH:-32}
generation_options=(--generation-config "$base" --override-generation-config '{"max_new_tokens":32768}')
if [[ ${HALO_OPRD_ROLLOUT:-0} == 1 ]]; then
    if [[ $5 == 3 && $batch == 16 && $overrides == *'"loop_variant": "dory"'* ]]; then
        batch=24
    fi
    generation_options=(--generation-config vllm --override-generation-config '{"max_new_tokens":32768,"temperature":1.0,"top_p":1.0,"top_k":-1,"suppress_tokens":[]}' --logprobs-mode processed_logprobs)
    alias=$("$runtime/bin/python" - "$checkpoint" "$5" <<'PYTHON'
import sys
from pathlib import Path
from competition.gemma12b.mixed_rl.oprd_replay import actor_alias, policy_revision

print(actor_alias(policy_revision(Path(sys.argv[1])), int(sys.argv[2])))
PYTHON
)
    served_names=("$alias")
    if [[ "$2" != sha256:* ]]; then
        served_names+=("$2")
    fi
fi
exec "$runtime/bin/vllm" serve "$checkpoint" --tokenizer "$base" --chat-template "$base/chat_template.jinja" \
    --hf-config-path "$base" --hf-overrides "$overrides" \
    "${generation_options[@]}" \
    --host 127.0.0.1 --port "$3" --served-model-name "${served_names[@]}" \
    --default-chat-template-kwargs '{"enable_thinking":true}' --tool-call-parser gemma4 \
    --enable-auto-tool-choice --reasoning-parser gemma4 --dtype bfloat16 \
    --tensor-parallel-size 1 --data-parallel-size "${#devices[@]}" --api-server-count 1 \
    --max-model-len "${HALO_EVAL_CONTEXT:-$context}" --max-num-seqs "$batch" \
    --gpu-memory-utilization 0.80 --enforce-eager --enable-prefix-caching --disable-uvicorn-access-log \
    --limit-mm-per-prompt "{\"image\":${HALO_EVAL_IMAGES:-0},\"audio\":0,\"video\":0}"
