#!/usr/bin/env bash
# Run the three-epoch Gemma SFT and evaluate its final checkpoint.
set -euo pipefail
cd "$(dirname "$0")/../.."
run=private_record/phase1/jobs/sft-6400-3ep
outputs=private_record/phase1/checkpoints-6400-3ep
mkdir -p "$run"
exec 9>"$run/workflow.lock"
flock -n 9 || { echo "The three-epoch SFT workflow is already active." >&2; exit 1; }
exec >>"$run/workflow.log" 2>&1
stage() { echo "$(date -Is) $*" | tee "$run/stage"; }
trap 'stage "Failed during $phase (line $LINENO)"' ERR
export PYTHONPATH="$PWD" HF_HOME="$PWD/private_record/cache/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
py=private_record/.venv-b200/bin/python
phase=assembly
stage "Assembling and verifying 6,400 training sequences"
"$py" -m competition.gemma12b.assemble_sft --expanded --workers 16
phase=preflight
bash competition/gemma12b/b200.sh selected-eval --preflight
phase=training
finished() {
    "$py" - "$outputs" "$1" <<'PY'
import json
import sys
from pathlib import Path

step = int(sys.argv[2])
p = Path(sys.argv[1]) / f"checkpoint-{step}"
try:
    state = json.loads((p / "trainer_state.json").read_text())
    weights = set(json.loads((p / "model.safetensors.index.json").read_text())["weight_map"].values())
    names = {f.name for f in p.glob("optimizer*.pt") if f.stat().st_size}
    expected = {"optimizer_meta.pt", *(f"optimizer_shard_{r:05}.pt" for r in range(4))} if step >= 540 else set()
    ok = (state["global_step"] == step and state["max_steps"] == 600 and weights
          and all((p / w).stat().st_size > 0 for w in weights) and names == expected
          and (p / "scheduler.pt").stat().st_size > 0)
    if step >= 540:
        ok = ok and all((p / f"rng_state_{r}.pth").stat().st_size for r in range(4))
except (OSError, KeyError, ValueError):
    ok = False
raise SystemExit(0 if ok else 1)
PY
}
if ! finished 600; then
    flags=()
    if finished 540; then
        flags+=(--resume_from_checkpoint "$outputs/checkpoint-540")
        stage "Resuming from the pre-cooldown optimizer state at update 540"
    elif [[ -d "$outputs" ]]; then
        stage "Replaying training from base because no complete optimizer checkpoint is available"
        flags+=(--overwrite_output_dir true)
    fi
    stage "Training the base Gemma model through 600 updates on four B200 GPUs"
    bash competition/gemma12b/b200.sh sft-main "${flags[@]}"
fi
for step in 200 400 540 600; do
    finished "$step"
done
phase=evaluation
stage "Evaluating checkpoint-600 on 414 development tasks across seven benchmarks"
bash competition/gemma12b/b200.sh selected-eval --checkpoint "$outputs/checkpoint-600" --name sft-6400-3ep-step600
stage "Completed training and seven-benchmark evaluation"
