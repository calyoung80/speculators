#!/usr/bin/env bash
# GLM-5.3-Flash + GLM native MTP, offline file backend on Ascend 910B.
# Prerequisite: hidden states are already written under $HIDDEN_STATES_PATH by
# a vLLM producer launched with `--hidden-states-backend file`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL_PATH="${MODEL_PATH:-/mnt/models/GLM-5.3-Flash}"
export SPECULATOR_TYPE="glm_mtp"
export HIDDEN_STATES_BACKEND="file"
export DATA_PATH="${DATA_PATH:-./output/glm_5_3_flash_mtp}"
export HIDDEN_STATES_PATH="${HIDDEN_STATES_PATH:-$DATA_PATH/hidden_states}"
export ON_MISSING="${ON_MISSING:-raise}"
export NPROC="${NPROC:-2}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-6,7}"
# 8.6B native head on a 60GB die: freeze routed experts + checkpointing.
export FREEZE_ROUTED_EXPERTS="${FREEZE_ROUTED_EXPERTS:-1}"
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-1}"

exec bash "$SCRIPT_DIR/run_ascend910b.sh"
