#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."

student_model=e4b-inkling-arch-v5
oprd_anneal_updates=25
until_update=50
online_options=()
case ${1:-} in
  v5) shift ;;
  v6)
    student_model=e4b-inkling-arch-v6
    oprd_anneal_updates=30
    until_update=43
    online_options+=(--rollout-tail-cutoff)
    shift
    ;;
esac

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export HALO_OPRD_DEEP_BATCH="${HALO_OPRD_DEEP_BATCH:-24}"
export HALO_REPORT_CACHED_PROMPT_TOKENS=1
export PYTHONUNBUFFERED=1
controller_python=private_record/phase1/agent-envs/tau2-venv/bin/python
training_release=c4112b91041ca21f66a366b02352d47d028614522ad3904dbe3444ac1a52973a
recipe=(
  --student-model "$student_model" --update-trainer halo
  --no-swe --problems-per-round 32 --exclude-zero-of-eight --no-swe-release "$training_release"
  --depth-counts 12 20 0 --depth-difficulty-weight 0.2
  --lr-warmup-updates 5 --oprd-anneal-updates "$oprd_anneal_updates"
  --evaluation-panel dev-v3.0 --skip-intermediate-evals
  --prefix-reuse all --replay-offload adaptive
  --latest-optimizer-only --archive-model-every 10
)
if [[ $student_model == e4b-inkling-arch-v6 ]]; then
  # Keep the original run schedule unless a reproduction explicitly selects its own.
  tasksync=(--tasksync-min-one-from-round 19)
  for arg in "$@"; do
    case $arg in
      --tasksync-min-one-from-round|--tasksync-min-one-from-round=*) tasksync=() ;;
    esac
  done
  recipe+=("${tasksync[@]}")
fi

if [[ ! -s "private_record/phase1/mixed-rl/releases/$training_release.manifest.json" ]]; then
  "$controller_python" -m competition.gemma12b.mixed_rl.v3_release >&2
fi

case ${1:-} in
  --plan)
    shift
    exec "$controller_python" -m competition.gemma12b.mixed_rl.oprd100 "${recipe[@]}" "$@" plan --until-update "$until_update"
    ;;
  --evaluate)
    update=${2:?Pass a saved evaluation milestone}
    shift 2
    exec "$controller_python" -m competition.gemma12b.mixed_rl.oprd100 "${recipe[@]}" "$@" evaluate "$update"
    ;;
esac

# A replay placement change can resume the same recipe at an earlier update boundary.
stop=(--until-update "$until_update")
for arg in "$@"; do
  case $arg in
    --until-update|--until-update=*) stop=() ;;
  esac
done
exec "$controller_python" -u -m competition.gemma12b.mixed_rl.online "${recipe[@]}" \
  "${online_options[@]}" \
  --app-rollout-workers 24 --prioritize-long-two-pass \
  --appworld-dev-output-budget --tau2-dev-customer-output-budget "$@" "${stop[@]}"
