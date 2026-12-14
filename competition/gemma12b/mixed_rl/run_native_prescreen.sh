#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."

python=private_record/phase1/agent-envs/tau2-venv/bin/python
module=competition.gemma12b.mixed_rl.native_prescreen

"$python" -u -m "$module" prepare
for eval_session in "$@"; do
    if tmux has-session -t "=$eval_session" 2>/dev/null; then
        printf 'Waiting for evaluation session %s\n' "$eval_session"
    fi
    while [[ $(tmux list-panes -t "=$eval_session" -F '#{pane_dead}' 2>/dev/null || true) == 0 ]]; do
        sleep 20
    done
done
while true; do
    gpu_jobs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ -z $gpu_jobs ]]; then
        break
    fi
    printf 'Waiting for this server to release its GPUs at %s\n' "$(date -Is)"
    sleep 30
done
printf 'Starting the native AppWorld and Sierra prescreen at %s\n' "$(date -Is)"
exec "$python" -u -m "$module" run
