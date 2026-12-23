#!/usr/bin/env bash
# Qwen3.5-8B + native MTP, Mooncake online backend on Ascend 910B.
# Prerequisite: a vLLM producer is serving the model with Mooncake hidden-state
# transfer and the matching --target-layer-ids (see README.md).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL_PATH="${MODEL_PATH:-/mnt/models/Qwen3.5-8B}"
export SPECULATOR_TYPE="mtp"
export HIDDEN_STATES_BACKEND="${HIDDEN_STATES_BACKEND:-mooncake}"
export DATA_PATH="${DATA_PATH:-./output/qwen3_5_8b_mtp}"
export TARGET_LAYER_IDS="${TARGET_LAYER_IDS:-32}"
export ON_MISSING="${ON_MISSING:-generate}"
export VLLM_ENDPOINT="${VLLM_ENDPOINT:-http://127.0.0.1:8000/v1}"
export NPROC="${NPROC:-2}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-6,7}"

exec bash "$SCRIPT_DIR/run_ascend910b.sh"
