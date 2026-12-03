#!/usr/bin/env bash
# Run the fixed SFT experiment, then evaluate only its final checkpoint.
set -euo pipefail
cd "$(dirname "$0")/../.."
run=private_record/phase1/jobs/main-sft-dec04
outputs=private_record/phase1/checkpoints-main
mkdir -p "$run"
exec 9>"$run/workflow.lock"
flock -n 9 || { echo "The main SFT workflow already has an active process." >&2; exit 1; }
exec >>"$run/workflow.log" 2>&1
stage() { echo "$(date -Is) $*" | tee "$run/stage"; }
trap 'stage "Failed during $phase (line $LINENO)"' ERR
export PYTHONPATH="$PWD" HF_HOME="$PWD/private_record/cache/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
py=private_record/.venv-b200/bin/python
phase=assembly
stage "Assembling and verifying the selected training data"
"$py" -m competition.gemma12b.assemble_sft --workers 10
phase=training
finished() {
    "$py" - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
p=Path(sys.argv[1])
try:
    state=json.loads((p/'trainer_state.json').read_text())
    mapping=json.loads((p/'model.safetensors.index.json').read_text())['weight_map']
    ok=(state['global_step']==int(sys.argv[2]) and mapping and all((p/key).is_file() for key in set(mapping.values()))
        and (p/'scheduler.pt').is_file())
except (FileNotFoundError, KeyError, ValueError):
    ok=False
raise SystemExit(0 if ok else 1)
PY
}
if ! finished "$outputs/checkpoint-125" 125; then
    stage "Training Gemma on four B200 GPUs through optimizer update 125"
    bash competition/gemma12b/b200.sh sft-main
fi
finished "$outputs/checkpoint-112" 112
finished "$outputs/checkpoint-125" 125
phase=evaluation
stage "Evaluating checkpoint-125 on 414 development tasks across seven benchmarks"
bash competition/gemma12b/b200.sh selected-eval --checkpoint "$outputs/checkpoint-125" --name sft-main-step125
stage "Completed training and seven-benchmark evaluation"
