#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export HALO_SWE_SLOT_DIR="${HALO_SWE_SLOT_DIR:-/tmp/halo-swe-worker-slots-$(id -u)-$(hostname)}"

exec private_record/phase1/agent-envs/tau2-venv/bin/python -u \
  -m competition.gemma12b.mixed_rl.online "$@" \
  --student-model e4b --verified-swe-only
