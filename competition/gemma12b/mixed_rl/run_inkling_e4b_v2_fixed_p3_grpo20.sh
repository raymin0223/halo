#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."

if (( $# > 1 )) || [[ ${1:-} != '' && ${1:-} != --plan ]]; then
  printf 'Usage: bash %s [--plan]\n' "$0" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export HALO_OPRD_DEEP_BATCH="${HALO_OPRD_DEEP_BATCH:-24}"

run_dir=${INKLING_FIXED_P3_GRPO_RUN_DIR:-private_record/phase1/mixed-rl/inkling-e4b-fixed-p3-halo-grpo20}
common=(
  --run-dir "$run_dir" --student-model e4b-inkling-grpo --update-trainer halo
  --no-swe --problems-per-round 32 --exclude-zero-of-eight
  --no-swe-release 8083d2942c3453bdfbdcf59717dd792ff72a20977b227de1bd8e9ef8599c706c
  --depth-counts 0 0 32 --lr-warmup-updates 10 --evaluation-panel dev-v2.0
  --prefix-reuse all --replay-offload adaptive
)
controller_python=private_record/phase1/agent-envs/tau2-venv/bin/python

if [[ ${1:-} == --plan ]]; then
  exec "$controller_python" -m competition.gemma12b.mixed_rl.oprd100 "${common[@]}" plan
fi

exec "$controller_python" -u -m competition.gemma12b.mixed_rl.online "${common[@]}" \
  --keep-eval-checkpoints --archive-model-every 10 \
  --appworld-dev-output-budget --tau2-dev-customer-output-budget --until-update 20
