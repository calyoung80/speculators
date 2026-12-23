#!/usr/bin/env bash
# Qwen3.5-8B + native MTP, offline file backend on Ascend 910B.
# Prerequisite: hidden states are already written under $HIDDEN_STATES_PATH by
# a vLLM producer launched with `--hidden-states-backend file`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL_PATH="${MODEL_PATH:-/mnt/models/Qwen3.5-8B}"
export SPECULATOR_TYPE="mtp"
export HIDDEN_STATES_BACKEND="file"
export DATA_PATH="${DATA_PATH:-./output/qwen3_5_8b_mtp}"
export HIDDEN_STATES_PATH="${HIDDEN_STATES_PATH:-$DATA_PATH/hidden_states}"
export TARGET_LAYER_IDS="${TARGET_LAYER_IDS:-32}"
export ON_MISSING="${ON_MISSING:-raise}"
export NPROC="${NPROC:-2}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-6,7}"

exec bash "$SCRIPT_DIR/run_ascend910b.sh"
