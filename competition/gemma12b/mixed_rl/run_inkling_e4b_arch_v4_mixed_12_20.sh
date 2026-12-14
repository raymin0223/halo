#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_inkling_e4b_mixed_12_20.sh" v4 "$@"
