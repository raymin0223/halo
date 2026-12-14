#!/usr/bin/env bash
set -euo pipefail

# The shared agent recipe stops at update 50. For v6, OPRD reaches zero at update 30.
# Training enables --rollout-tail-cutoff. Pass --no-rollout-tail-cutoff to wait for all draws.
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$here/../../.."
queue=${HALO_ROLLOUT_QUEUE:-private_record/phase1/queues/agent}

case ${1:-} in
  --replay-worker)
    shift
    exec private_record/phase1/agent-envs/tau2-venv/bin/python -u \
      -m competition.gemma12b.mixed_rl.replay_worker "$@"
    ;;
  --worker)
    # Only on the auxiliary container. Preserve its GPU visibility and admission policy.
    shift
    exec private_record/phase1/agent-envs/tau2-venv/bin/python -u \
      -m competition.gemma12b.mixed_rl.rollout_worker --queue "$queue" "$@"
    ;;
  --plan|--evaluate) ;;
  --local-only)
    shift
    for arg in "$@"; do
      case $arg in
        --rollout-queue|--rollout-queue=*|--shared-replay|--shared-replay=*)
          echo "--local-only runs without a queue or shared replay. Remove conflicting options." >&2
          exit 2 ;;
      esac
    done
    ;;
  *)
    # Only online training accepts a rollout queue. Respect an explicit CLI override.
    for arg in "$@"; do
      case $arg in
        --rollout-queue|--rollout-queue=*) queue=; break ;;
      esac
    done
    if [[ -n $queue ]]; then
      set -- --rollout-queue "$queue" "$@"
    fi
    ;;
esac

exec bash "$here/run_inkling_e4b_arch_v5_agent_12_20.sh" v6 "$@"
