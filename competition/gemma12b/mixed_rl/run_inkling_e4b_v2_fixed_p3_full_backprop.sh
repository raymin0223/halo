#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."

exec private_record/phase1/agent-envs/tau2-venv/bin/python -u \
  -m competition.gemma12b.mixed_rl.online --student-model e4b \
  --no-swe --problems-per-round 32 --exclude-zero-of-eight \
  --no-swe-release v2.0 \
  --keep-eval-checkpoints --archive-model-every 10 --evaluation-panel dev-v2.0 \
  --appworld-dev-output-budget --tau2-dev-customer-output-budget \
  --prefix-reuse all --replay-offload adaptive \
  --depth-counts 0 0 32 --lr-warmup-updates 10 --oprd-anneal-updates 50 --until-update 100 "$@"
