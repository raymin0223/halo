#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."

if (( $# > 1 )) || [[ ${1:-} != '' && ${1:-} != --plan ]]; then
  printf 'Usage: bash %s [--plan]\n' "$0" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
run_dir=${E4B_OPRD_RUN_DIR:-private_record/phase1/mixed-rl/stock-e4b-halo-oprd20-anneal50}
controller_python=private_record/phase1/agent-envs/tau2-venv/bin/python
stop_after=20
recipe=(
  --run-dir "$run_dir" --student-model e4b-stock-oprd --update-trainer halo
  --reference-source student --guidance-direction reverse-kl
  --no-swe --problems-per-round 32 --exclude-zero-of-eight
  --no-swe-release 8083d2942c3453bdfbdcf59717dd792ff72a20977b227de1bd8e9ef8599c706c
  --depth-counts 32 0 0 --lr-warmup-updates 10 --oprd-anneal-updates 50
  --evaluation-panel dev-v2.0 --prefix-reuse all --replay-offload host
)

if [[ ${1:-} == --plan ]]; then
  exec "$controller_python" -m competition.gemma12b.mixed_rl.oprd100 "${recipe[@]}" plan --until-update "$stop_after"
fi

exec "$controller_python" -u -m competition.gemma12b.mixed_rl.online "${recipe[@]}" \
  --keep-eval-checkpoints --archive-model-every 10 \
  --appworld-dev-output-budget --tau2-dev-customer-output-budget --until-update "$stop_after"
