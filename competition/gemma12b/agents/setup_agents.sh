#!/usr/bin/env bash
# Prepare the four task environments after the base model and SFT pilot data have been staged.
set -euo pipefail
cd "$(dirname "$0")/../../.."
recipe=competition/gemma12b
private=private_record
py="$private/.venv/bin/python"
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1
"$py" "$recipe/fetch.py" --verify swe_verified swe_retrieval swe_rl agenthop tau_sft
swe="$private/.venv-swe"
research="$private/phase1/agent-envs/research"
for env_dir in "$swe" "$research"; do
    if [[ ! -x "$env_dir/bin/python" ]]; then
        uv --no-config venv --python python3.12 "$env_dir"
    fi
done
uv --no-config pip install --python "$swe/bin/python" 'swebench==4.1.0' 'pillow==12.2.0'
uv --no-config pip install --python "$research/bin/python" 'openai==2.15.0'
"$research/bin/python" "$recipe/agents/research.py" setup
"$py" "$recipe/agents/research_overlap.py"
bash "$recipe/agents/setup_support.sh"
bash "$recipe/agents/setup_appworld.sh"
bash "$recipe/agents/setup_serve.sh"
bash "$recipe/agents/setup_openhands.sh"
bash "$recipe/b200.sh" prepare-agents
