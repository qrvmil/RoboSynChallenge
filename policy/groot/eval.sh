#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <task_name> <setting> <checkpoint_label> [gpu_id] [eval overrides...]" >&2
  exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
WORKSPACE_ROOT=$(cd "$REPO_ROOT/../.." && pwd)

TASK_NAME=$1
SETTING=$2
CHECKPOINT_LABEL=$3
GPU_ID=${4:-0}
if [[ $# -ge 4 ]]; then
  shift 4
else
  shift 3
fi
EXTRA_ARGS=("$@")

PYTHON_BIN=${PYTHON_BIN:-$WORKSPACE_ROOT/.venvs/robosyn/bin/python}
EMBODICHAIN_ROOT=${EMBODICHAIN_ROOT:-$WORKSPACE_ROOT/repos/EmbodiChain}
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Error: Python executable does not exist: $PYTHON_BIN" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/policy${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d "$EMBODICHAIN_ROOT" ]]; then
  export PYTHONPATH="$EMBODICHAIN_ROOT:$PYTHONPATH"
fi

cd "$REPO_ROOT"
exec "$PYTHON_BIN" scripts/eval_policy.py \
  --config policy/groot/deploy_policy.yml \
  --overrides \
  --task_name "$TASK_NAME" \
  --setting "$SETTING" \
  --model_name "$CHECKPOINT_LABEL" \
  "${EXTRA_ARGS[@]}"

