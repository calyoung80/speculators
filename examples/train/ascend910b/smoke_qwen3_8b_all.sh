#!/usr/bin/env bash
# Smoke-test all algorithms applicable to Qwen3-8B on Ascend 910B.
#
# Qwen3-8B is the common smoke verifier for the generic draft algorithms.
# MTP and glm_mtp are intentionally not in the default list: they finetune a
# model's native MTP head, so they require Qwen3.5-8B (mtp) or GLM-5.3-Flash
# (glm_mtp) respectively.
#
# SMOKE_MODE=dry-run (default): build each draft, save an initialized checkpoint,
#   and exit before data loading.  No hidden states are required.
# SMOKE_MODE=train: run one optimizer step (requires prepared data/hidden states
#   or a running Mooncake producer).
#
# Override ALGORITHMS to run a subset, e.g. ALGORITHMS="dflash dspark".

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL_PATH="${MODEL_PATH:-/mnt/models/Qwen3-8B}"
DATA_PATH="${DATA_PATH:-./output/smoke_qwen3_8b}"
TARGET_LAYER_IDS="${TARGET_LAYER_IDS:-2 18 33}"
SMOKE_MODE="${SMOKE_MODE:-dry-run}"
HIDDEN_STATES_BACKEND="${HIDDEN_STATES_BACKEND:-file}"
ALGORITHMS="${ALGORITHMS:-dflash dflash2 dspark dspine eagle3 lilicorr peagle xpress}"

case "$SMOKE_MODE" in
  dry-run) EXTRA_ARGS="${EXTRA_ARGS:---dry-run}" ;;
  train)   EXTRA_ARGS="${EXTRA_ARGS:---max-steps 1}" ;;
  *)
    echo "SMOKE_MODE must be dry-run or train, got '$SMOKE_MODE'." >&2
    exit 2
    ;;
esac

if [[ " $ALGORITHMS " == *" mtp "* || " $ALGORITHMS " == *" glm_mtp "* ]]; then
  echo "MTP/GLM-MTP cannot be smoke-tested on Qwen3-8B: no native MTP head." >&2
  echo "Use qwen3_5_8b_mtp_*.sh for mtp and glm_5_3_flash_glm_mtp_*.sh for glm_mtp." >&2
  exit 2
fi

echo "=== Qwen3-8B all-algorithm smoke ($SMOKE_MODE) ==="
echo "model=$MODEL_PATH algorithms=$ALGORITHMS transport=$HIDDEN_STATES_BACKEND"

for alg in $ALGORITHMS; do
  echo
  echo "=== [$alg] ==="
  SPECULATOR_TYPE="$alg" \
  MODEL_PATH="$MODEL_PATH" \
  DATA_PATH="$DATA_PATH/$alg" \
  TARGET_LAYER_IDS="$TARGET_LAYER_IDS" \
  HIDDEN_STATES_BACKEND="$HIDDEN_STATES_BACKEND" \
  NPROC="${NPROC:-1}" \
  EXTRA_ARGS="$EXTRA_ARGS" \
    bash "$SCRIPT_DIR/run_ascend910b.sh"
done

echo
echo "Smoke complete: $ALGORITHMS"
