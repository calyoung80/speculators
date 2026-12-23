#!/usr/bin/env bash
# GLM-5.3-Flash + GLM native MTP, Mooncake online backend on Ascend 910B.
# Prerequisite: a vLLM producer is serving the model with Mooncake hidden-state
# transfer (see README.md).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL_PATH="${MODEL_PATH:-/mnt/models/GLM-5.3-Flash}"
export SPECULATOR_TYPE="glm_mtp"
export HIDDEN_STATES_BACKEND="${HIDDEN_STATES_BACKEND:-mooncake}"
export DATA_PATH="${DATA_PATH:-./output/glm_5_3_flash_mtp}"
export ON_MISSING="${ON_MISSING:-generate}"
export VLLM_ENDPOINT="${VLLM_ENDPOINT:-http://127.0.0.1:8000/v1}"
export NPROC="${NPROC:-2}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-6,7}"
export FREEZE_ROUTED_EXPERTS="${FREEZE_ROUTED_EXPERTS:-1}"
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-1}"

exec bash "$SCRIPT_DIR/run_ascend910b.sh"
