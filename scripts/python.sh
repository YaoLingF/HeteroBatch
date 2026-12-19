#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/environment.sh"
cd -- "$THESISGNN_CODE_DIR"
exec "$THESISGNN_WORKSPACE_ROOT/envs/morph/bin/python" -B "$@"
