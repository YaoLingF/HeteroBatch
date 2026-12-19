#!/usr/bin/env bash
# Source-local code, external resources. No training or build starts here.
export THESISGNN_CODE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -z "${THESISGNN_RESOURCE_ROOT:-}" ]]; then
    thesis_resource_candidate="$THESISGNN_CODE_DIR"
    while [[ "$thesis_resource_candidate" != "/" ]]; do
        if [[ -d "$thesis_resource_candidate/checkpoints/initial" ]]; then
            break
        fi
        thesis_resource_candidate="$(dirname -- "$thesis_resource_candidate")"
    done
    if [[ "$thesis_resource_candidate" == "/" ]]; then
        thesis_resource_candidate="$THESISGNN_CODE_DIR"
    fi
    export THESISGNN_RESOURCE_ROOT="$thesis_resource_candidate"
fi

if [[ -z "${THESISGNN_WORKSPACE_ROOT:-}" ]]; then
    thesis_workspace_candidate="$THESISGNN_CODE_DIR"
    while [[ "$thesis_workspace_candidate" != "/" ]]; do
        if [[ -x "$thesis_workspace_candidate/envs/morph/bin/python" ]]; then
            break
        fi
        thesis_workspace_candidate="$(dirname -- "$thesis_workspace_candidate")"
    done
    if [[ "$thesis_workspace_candidate" == "/" ]]; then
        thesis_workspace_candidate="$(dirname -- "$THESISGNN_CODE_DIR")"
    fi
    export THESISGNN_WORKSPACE_ROOT="$thesis_workspace_candidate"
fi

export THESISGNN_DATA_ROOT="${THESISGNN_DATA_ROOT:-$THESISGNN_WORKSPACE_ROOT/datasets/prepared}"
export THESISGNN_WEIGHTS_ROOT="${THESISGNN_WEIGHTS_ROOT:-$THESISGNN_RESOURCE_ROOT/checkpoints/initial}"
export THESISGNN_BUILD_ROOT="${THESISGNN_BUILD_ROOT:-$THESISGNN_RESOURCE_ROOT/.cache/build}"
if [[ -z "${THESISGNN_LOCK_DIR:-}" ]]; then
    if [[ -e "$THESISGNN_WORKSPACE_ROOT/state/training-resources.lock" ]]; then
        export THESISGNN_LOCK_DIR="$THESISGNN_WORKSPACE_ROOT/state"
    else
        export THESISGNN_LOCK_DIR="$THESISGNN_RESOURCE_ROOT/.cache/state"
    fi
fi
if [[ -z "${CUDA_HOME:-}" && -x "$THESISGNN_WORKSPACE_ROOT/external/cuda-11.8-complete/bin/nvcc" ]]; then
    export CUDA_HOME="$THESISGNN_WORKSPACE_ROOT/external/cuda-11.8-complete"
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
    export LD_LIBRARY_PATH="$THESISGNN_WORKSPACE_ROOT/envs/morph/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
fi
