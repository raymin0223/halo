#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."

exec private_record/phase1/agent-envs/tau2-venv/bin/python -u \
  -m competition.gemma12b.mixed_rl.online --student-model e4b-dory \
  --no-swe --problems-per-round 32 --exclude-zero-of-eight --last-pass-backprop "$@"
