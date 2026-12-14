#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."

student_model=e4b-inkling-arch-v4
case ${1:-} in
  v3|v4|v5|v6)
    student_model="e4b-inkling-arch-$1"
    shift
    ;;
esac

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export HALO_OPRD_DEEP_BATCH="${HALO_OPRD_DEEP_BATCH:-24}"
export HALO_REPORT_CACHED_PROMPT_TOKENS=1
export PYTHONUNBUFFERED=1
controller_python=private_record/phase1/agent-envs/tau2-venv/bin/python
recipe=(
  --student-model "$student_model" --update-trainer halo
  --no-swe --problems-per-round 32 --exclude-zero-of-eight
  --no-swe-release 8083d2942c3453bdfbdcf59717dd792ff72a20977b227de1bd8e9ef8599c706c
  --depth-counts 12 20 0 --depth-difficulty-weight 0.2
  --lr-warmup-updates 10 --oprd-anneal-updates 30
  --evaluation-panel dev-v2.0 --skip-intermediate-evals
  --prefix-reuse all --replay-offload adaptive
  --latest-optimizer-only --archive-model-every 10
)

if [[ ${1:-} == --plan ]]; then
  shift
  exec "$controller_python" -m competition.gemma12b.mixed_rl.oprd100 "${recipe[@]}" "$@" plan --until-update 60
fi

exec "$controller_python" -u -m competition.gemma12b.mixed_rl.online "${recipe[@]}" \
  --app-rollout-workers 24 --appworld-dev-output-budget --tau2-dev-customer-output-budget "$@" --until-update 60
