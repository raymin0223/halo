#!/usr/bin/env bash
# Install the pinned public τ² text harness and the AReaL exclusion-audit source.
set -euo pipefail
cd "$(dirname "$0")/../../.."
assets=private_record/phase1/agent-envs
repo="$assets/tau2"
revision=0ed2fd8d830a20657d89ae9c2efcc94838aa7129
rl=private_record/sources/tau_sft/tau2_rl_train.jsonl
rl_digest=f7cd4c53c279819cf7c96da3986295f94bd613c0ee078715e8ac6238ad1e5cfb
mkdir -p "$assets" "$(dirname "$rl")"
if [[ ! -e "$repo" ]]; then
  scratch=$(mktemp -d "$assets/.tau2-checkout.XXXXXXXX")
  trap 'rm -rf "$scratch"' EXIT
  git -C "$scratch" init -q
  GIT_CONFIG_GLOBAL=/dev/null git -C "$scratch" fetch --quiet --depth=1 https://github.com/sierra-research/tau2-bench.git "$revision"
  git -C "$scratch" checkout -q --detach FETCH_HEAD
  mv -T "$scratch" "$repo"
  trap - EXIT
fi
[[ $(git -C "$repo" rev-parse HEAD) == "$revision" ]]
git -C "$repo" diff --quiet HEAD
if [[ ! -f "$rl" ]]; then
  scratch=$(mktemp "$(dirname "$rl")/.areal-rl.XXXXXXXX")
  trap 'rm -f "$scratch"' EXIT
  curl -fLsS --retry 2 'https://huggingface.co/datasets/inclusionAI/AReaL-tau2-data/resolve/86971dc03da6e7c1a7933295e05b84aab8215386/tau2_rl_train.jsonl' -o "$scratch"
  echo "$rl_digest  $scratch" | sha256sum --check --status
  mv "$scratch" "$rl"
  trap - EXIT
fi
echo "$rl_digest  $rl" | sha256sum --check --status
if [[ ! -x "$assets/tau2-venv/bin/python" ]]; then
  uv --no-config venv --python 3.12 "$assets/tau2-venv"
fi
uv --no-config pip install --python "$assets/tau2-venv/bin/python" -e "$repo" \
  'gymnasium==1.2.2' 'setuptools==80.10.2' 'litellm==1.112.1' 'openai==3.62.2' 'pydantic==2.14.4' 'python-dotenv==1.2.4'
"$assets/tau2-venv/bin/python" competition/gemma12b/agents/support.py prepare
