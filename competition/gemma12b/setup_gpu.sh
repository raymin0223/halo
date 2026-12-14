#!/usr/bin/env bash
# Install the locked SDPA training and evaluation stack on the NHN GPU node.
set -euo pipefail
cd "$(dirname "$0")/../.."
runtime="$PWD/private_record/.venv-b200"
mkdir -p private_record
if [[ ! -x "$runtime/bin/python" ]]; then
  uv --no-config venv --python python3.12 "$runtime"
fi
manifest_dir=$(mktemp -d)
trap 'rm -rf "$manifest_dir"' EXIT
python3.12 - "$manifest_dir" <<'PY'
import sys
import tomllib
from pathlib import Path

folder = Path(sys.argv[1])
packages = tomllib.loads(Path("uv.lock").read_text())["package"]
requirements = [
    "torch", "torchvision", "accelerate", "datasets", "transformers", "trl", "peft",
    "wandb", "liger-kernel", "bitsandbytes", "boto3", "s3fs", "scipy", "pillow",
    "ruamel-yaml", "tabulate", "backoff", "clearml", "flash-linear-attention",
    "ray", "openai", "mcp", "ddgs", "faiss-cpu",
]
by_name = {p["name"]: p for p in packages}
pins = {p["name"]: p["version"] for p in packages if "registry" in p["source"]}
torch = by_name["torch"]
wheel = next(w for w in torch["wheels"] if "cp312-cp312" in w["url"] and "linux" in w["url"] and "x86_64" in w["url"])
deps = ["torch @ " + wheel["url"] + "#" + wheel["hash"].replace(":", "=", 1)]
deps.extend(n + "==" + pins[n] for n in requirements if n != "torch")
git_url, commit = by_name["gram-newton-schulz"]["source"]["git"].split("#")
deps.append(f"gram-newton-schulz @ git+{git_url}@{commit}")
(folder / "requirements").write_text("\n".join(deps) + "\n")
(folder / "constraints").write_text("\n".join(f"{n}=={v}" for n, v in pins.items()) + "\n")
overrides = tomllib.loads(Path("pyproject.toml").read_text())["tool"]["uv"]["override-dependencies"]
(folder / "overrides").write_text("\n".join(overrides) + "\n")
PY
UV_LINK_MODE=copy uv --no-config pip install --python "$runtime/bin/python" \
  --index-url https://pypi.org/simple -r "$manifest_dir/requirements" \
  -c "$manifest_dir/constraints" --override "$manifest_dir/overrides"
