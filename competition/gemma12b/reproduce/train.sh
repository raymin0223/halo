#!/usr/bin/env bash
# Run the 43-update agent recipe on a prepared checkout. The default action only prints the plan.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd -- "$root"
entry=competition/gemma12b/mixed_rl/run_inkling_e4b_arch_v6_agent_12_20.sh
first_strict_round=1
directory=run
if [[ ${1:-} == --historical ]]; then
  first_strict_round=19
  directory=historical-run
  shift
fi
mode=${1:-plan}
run=${2:-private_record/reproduction/v6/$directory}
if (( $# > 2 )); then
  echo "Usage: bash $0 [--historical] [plan|local|shared|rollout-worker|replay-worker] [run-directory]" >&2
  exit 2
fi
run=$(realpath -m -- "$run")
export HALO_ROLLOUT_QUEUE="$run/rollout-queue"
export PYTHONDONTWRITEBYTECODE=1
export HALO_EVAL_GPU_MEMORY_UTILIZATION=0.85
export HALO_OPRD_DEEP_BATCH=32
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
release=c4112b91041ca21f66a366b02352d47d028614522ad3904dbe3444ac1a52973a
for ext in jsonl manifest.json labels.json routing-scores.json; do
  if [[ ! -s private_record/phase1/mixed-rl/releases/$release.$ext ]]; then
    echo "Restore the v3.0 training data before running this command. Missing $release.$ext" >&2
    exit 1
  fi
done

# A resume must retain the sampling rules of the saved draws.
if [[ -f "$run/rounds/round-0/round.json" ]]; then
  python3.12 -B -S - "$run" "$first_strict_round" <<'PYTHON'
import json
import sys
from pathlib import Path

start = int(sys.argv[2])
for path in (Path(sys.argv[1]) / "rounds").glob("round-*/round.json"):
    draw = json.loads(path.read_bytes())
    expected = start if draw["step"] + 1 >= start else None
    if not draw["routing"]["exclude_zero_of_eight"] or draw.get("tasksync_min_one_from_round") != expected:
        raise SystemExit(f"TaskSync schedule differs at {path}. Select the original mode or a new run directory.")
PYTHON
fi
selection=(--tasksync-min-one-from-round "$first_strict_round" --run-dir "$run")
options=(--app-rollout-workers 32 "${selection[@]}")
case $mode in
  plan)
    exec bash "$entry" --plan "${selection[@]}" ;;
  local)
    exec bash "$entry" --local-only "${options[@]}" ;;
  shared)
    mkdir -p -- "$run"
    touch "$run/pause-on-aux-retry"
    bash "$entry" "${options[@]}" --until-update 4
    exec bash "$entry" "${options[@]}" --shared-replay balanced ;;
  rollout-worker)
    mkdir -p -- "$HALO_ROLLOUT_QUEUE"
    # Keep any live operator pause or allocation policy intact on restart.
    control="$HALO_ROLLOUT_QUEUE/control.json"
    if [[ ! -e $control ]]; then
      tmp=$(mktemp "$HALO_ROLLOUT_QUEUE/.policy.XXXXXX")
      printf '%s\n' '{"mode":"exclusive","idle_required_seconds":0,"poll_interval_seconds":1,"gpu_memory_utilization":0.85,"allowed_gpus":[0,1,2,3]}' > "$tmp"
      ln -- "$tmp" "$control"
      rm -- "$tmp"
    fi
    exec bash "$entry" --worker ;;
  replay-worker)
    if [[ ! -s $run/checkpoints/owner.json ]]; then
      echo "Start shared training and wait for checkpoints/owner.json first." >&2
      exit 1
    fi
    exec bash "$entry" --replay-worker --run-dir "$run" ;;
  *)
    echo "Unknown action '$mode'. Choose plan, local, shared, rollout-worker or replay-worker." >&2
    exit 2 ;;
esac
