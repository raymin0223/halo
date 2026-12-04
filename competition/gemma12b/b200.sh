#!/usr/bin/env bash
# Launch the Phase 1 recipe in the private NHN GPU environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
runtime="$PWD/private_record/.venv-b200"
if [[ ! -x "$runtime/bin/python" ]]; then
  echo "Run bash competition/gemma12b/setup_gpu.sh first." >&2
  exit 1
fi
site="$runtime/lib/python3.12/site-packages"
# The host exports an older libtorch. Put the matching PyTorch and CUDA wheels first.
for lib in "$site"/nvidia/*/lib "$site/torch/lib"; do
  export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done
export PATH="$runtime/bin:$PATH" PYTHONPATH="$PWD" PYTHONNOUSERSITE=1
export HF_HOME="$PWD/private_record/cache/huggingface"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
recipe=competition/gemma12b
export HALO_SWE_IMAGE_MANIFEST="${HALO_SWE_IMAGE_MANIFEST:-$PWD/$recipe/agents/swe_images.txt}"
export HALO_SWE_GRADE_WORKERS="${HALO_SWE_GRADE_WORKERS:-8}"
action=${1:-}
if (( $# )); then shift; fi
case "$action" in
  prepare-native-sft) exec "$runtime/bin/python" -m competition.gemma12b.assemble_native_sft "$@" ;;
  prepare-thought-sft) exec "$runtime/bin/python" -m competition.gemma12b.select_thought_sft "$@" ;;
  selected-eval) exec "$runtime/bin/python" "$recipe/run_selected_evals.py" "$@" ;;
  eval) exec "$runtime/bin/python" "$recipe/agent_eval.py" eval "$@" ;;
  prepare-agents) exec "$runtime/bin/python" "$recipe/agent_eval.py" prepare "$@" ;;
  collect|progress) exec "$runtime/bin/python" "$recipe/agent_eval.py" "$action" "$@" ;;
  agent-eval) exec "$runtime/bin/python" "$recipe/agent_eval.py" agents "$@" ;;
  swe-openhands) exec "$runtime/bin/python" "$recipe/agent_eval.py" agents --domains swe "$@" ;;
  app-react) exec "$runtime/bin/python" "$recipe/app_react_eval.py" "$@" ;;
  compare) exec "$runtime/bin/python" "$recipe/evaluate.py" compare "$@" ;;
  sft|sft-main)
    if [[ $action == sft-main ]]; then
      config=$recipe/sft-main.yaml
    else
      config=$recipe/sft.yaml
    fi
    if [[ ${1:-} == *.yaml ]]; then config=$1; shift; fi
    entrypoint=scripts/training/sft.py
    if [[ $action == sft-main || $config -ef $recipe/sft-main.yaml ]]; then
      entrypoint=$recipe/sft_thinking.py
    fi
    export HALO_DATASET_NUM_PROC="${HALO_DATASET_NUM_PROC:-8}"
    export CUDA_DEVICE_MAX_CONNECTIONS=1
    exec "$runtime/bin/python" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 \
      "$entrypoint" "$config" "$@" ;;
  *) echo "Usage: bash $recipe/b200.sh {prepare-agents|prepare-thought-sft|prepare-native-sft|selected-eval|eval|agent-eval|swe-openhands|app-react|collect|progress|sft|sft-main|compare} [arguments]" >&2; exit 2 ;;
esac
