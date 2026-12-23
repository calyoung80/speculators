#!/usr/bin/env bash
# Train any supported speculator algorithm on Ascend 910B.
#
# All model/algorithm-specific flags are derived from SPECULATOR_TYPE.  Override
# variables from the environment (or the thin wrappers next to this file).
#
# Examples:
#   MODEL_PATH=/mnt/models/Qwen3.5-8B SPECULATOR_TYPE=mtp \
#     HIDDEN_STATES_BACKEND=file DATA_PATH=./output/qwen_mtp \
#     bash examples/train/ascend910b/run_ascend910b.sh
#
#   MODEL_PATH=/mnt/models/GLM-5.3-Flash SPECULATOR_TYPE=glm_mtp \
#     HIDDEN_STATES_BACKEND=mooncake DATA_PATH=./output/glm_mtp \
#     bash examples/train/ascend910b/run_ascend910b.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

MODEL_PATH="${MODEL_PATH:-/mnt/models/Qwen3.5-8B}"
SPECULATOR_TYPE="${SPECULATOR_TYPE:-dflash}"
DATA_PATH="${DATA_PATH:-$REPO_ROOT/output/ascend910b_${SPECULATOR_TYPE}}"
SAVE_PATH="${SAVE_PATH:-$DATA_PATH/checkpoints}"
HIDDEN_STATES_BACKEND="${HIDDEN_STATES_BACKEND:-file}"
HIDDEN_STATES_PATH="${HIDDEN_STATES_PATH:-$DATA_PATH/hidden_states}"
NPROC="${NPROC:-2}"
NPUS="${ASCEND_RT_VISIBLE_DEVICES:-6,7}"
TOTAL_SEQ_LEN="${TOTAL_SEQ_LEN:-8192}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-1e-4}"
NUM_WORKERS="${NUM_WORKERS:-0}"
LOG_FREQ="${LOG_FREQ:-1}"
if [[ -z "${LOSS_FN:-}" ]]; then
  LOSS_FN='{"ce":0.1,"tv":0.9}'
fi

# --- Ascend runtime ---------------------------------------------------------
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  # shellcheck disable=SC1091
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
export ASCEND_RT_VISIBLE_DEVICES="$NPUS"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/hs_connectors/src:${PYTHONPATH:-}"
export VLLM_PLUGINS="${VLLM_PLUGINS:-}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-16000,25000}"
export ASCEND_TRANSFER_TIMEOUT="${ASCEND_TRANSFER_TIMEOUT:-30000}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29501}"

# --- Common training args ---------------------------------------------------
ARGS=(
  --verifier-name-or-path "$MODEL_PATH"
  --data-path "$DATA_PATH"
  --save-path "$SAVE_PATH"
  --speculator-type "$SPECULATOR_TYPE"
  --hidden-states-backend "$HIDDEN_STATES_BACKEND"
  --total-seq-len "$TOTAL_SEQ_LEN"
  --epochs "$EPOCHS"
  --lr "$LR"
  --num-workers "$NUM_WORKERS"
  --log-freq "$LOG_FREQ"
)

# --- Algorithm-specific flags ----------------------------------------------
case "$SPECULATOR_TYPE" in
  mtp)
    ARGS+=(
      --target-layer-ids ${TARGET_LAYER_IDS:-32}
      --draft-attn-impl sdpa
      --num-speculative-steps "${NUM_SPECULATIVE_STEPS:-3}"
      --step-weight-beta "${STEP_WEIGHT_BETA:-0.6}"
    )
    ;;
  glm_mtp)
    ARGS+=(--num-speculative-steps "${NUM_SPECULATIVE_STEPS:-3}")
    [[ "${FREEZE_ROUTED_EXPERTS:-0}" == "1" ]] && ARGS+=(--freeze-routed-experts)
    [[ "${GRADIENT_CHECKPOINTING:-1}" == "1" ]] && ARGS+=(--gradient-checkpointing)
    [[ "${HSM:-0}" == "1" ]] && ARGS+=(--hsm)
    ;;
  dflash|dflash2|dspark|dspine|lilicorr|xpress)
    ARGS+=(
      --num-layers "${NUM_LAYERS:-5}"
      --draft-attn-impl sdpa
      --block-size "${BLOCK_SIZE:-8}"
      --max-anchors "${MAX_ANCHORS:-512}"
    )
    if [[ "$SPECULATOR_TYPE" == "dspark" ]]; then
      ARGS+=(
        --loss-fn "$LOSS_FN"
        --markov-rank "${MARKOV_RANK:-256}"
        --markov-head-type "${MARKOV_HEAD_TYPE:-vanilla}"
        --enable-confidence-head
        --confidence-head-with-markov
        --confidence-head-alpha "${CONFIDENCE_HEAD_ALPHA:-1.0}"
      )
    fi
    ;;
  eagle3|peagle)
    ARGS+=(--num-layers "${NUM_LAYERS:-1}" --draft-attn-impl sdpa)
    [[ "$SPECULATOR_TYPE" == "peagle" ]] && ARGS+=(--num-depths "${NUM_DEPTHS:-8}")
    ;;
  *)
    echo "Unsupported SPECULATOR_TYPE='$SPECULATOR_TYPE'." >&2
    echo "Use one of: mtp glm_mtp dflash dflash2 dspark dspine lilicorr xpress eagle3 peagle" >&2
    exit 2
    ;;
esac

# Auxiliary layer ids for non-MTP algorithms.  Must match the vLLM producer.
if [[ -n "${TARGET_LAYER_IDS:-}" && "$SPECULATOR_TYPE" != "mtp" ]]; then
  ARGS+=(--target-layer-ids $TARGET_LAYER_IDS)
fi

if [[ -n "${DRAFT_VOCAB_SIZE:-}" && "$SPECULATOR_TYPE" != "mtp" && "$SPECULATOR_TYPE" != "glm_mtp" ]]; then
  ARGS+=(--draft-vocab-size "$DRAFT_VOCAB_SIZE")
fi

if [[ -n "${DRAFT_ARCH:-}" ]]; then
  ARGS+=(--draft-arch "$DRAFT_ARCH")
fi

# --- Hidden-state transport ------------------------------------------------
if [[ "$HIDDEN_STATES_BACKEND" == "file" ]]; then
  ARGS+=(
    --hidden-states-path "$HIDDEN_STATES_PATH"
    --on-missing "${ON_MISSING:-raise}"
    --vllm-endpoint "${VLLM_ENDPOINT:-http://127.0.0.1:8000/v1}"
  )
elif [[ "$HIDDEN_STATES_BACKEND" == "mooncake" || "$HIDDEN_STATES_BACKEND" == "mooncake-te" ]]; then
  ARGS+=(
    --vllm-endpoint "${VLLM_ENDPOINT:-http://127.0.0.1:8000/v1}"
    --on-missing "${ON_MISSING:-generate}"
    --request-timeout "${REQUEST_TIMEOUT:-600}"
  )
  if [[ "$HIDDEN_STATES_BACKEND" == "mooncake-te" ]]; then
    ARGS+=(
      --mooncake-te-zmq-port "${MOONCAKE_TE_ZMQ_PORT:-9999}"
      --mooncake-te-producer-ip "${MOONCAKE_TE_PRODUCER_IP:-127.0.0.1}"
    )
  else
    ARGS+=(
      --mooncake-master "${MOONCAKE_MASTER:-127.0.0.1:50051}"
      --mooncake-metadata-server "${MOONCAKE_METADATA_SERVER:-P2PHANDSHAKE}"
      --mooncake-protocol "${MOONCAKE_PROTOCOL:-ascend}"
      --mooncake-device "${MOONCAKE_DEVICE:-}"
      --mooncake-global-segment-gib "${MOONCAKE_GLOBAL_SEGMENT_GIB:-4}"
      --mooncake-local-buffer-gib "${MOONCAKE_LOCAL_BUFFER_GIB:-2}"
    )
  fi
else
  echo "Unsupported HIDDEN_STATES_BACKEND='$HIDDEN_STATES_BACKEND'." >&2
  echo "Use one of: file mooncake mooncake-te" >&2
  exit 2
fi

# Optional free-form flags, e.g. EXTRA_ARGS="--fsdp-shard --max-steps 2".
if [[ -n "${EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA=( $EXTRA_ARGS )
  ARGS+=("${EXTRA[@]}")
fi

if [[ "${HOST_CENSUS:-0}" == "1" ]]; then
  export SPECULATORS_HOST_CENSUS=1
fi

echo "=== Ascend 910B training ==="
echo "model=$MODEL_PATH algorithm=$SPECULATOR_TYPE transport=$HIDDEN_STATES_BACKEND"
echo "data=$DATA_PATH save=$SAVE_PATH npus=$NPUS nproc=$NPROC"

cd "$REPO_ROOT"
exec torchrun --standalone --nproc_per_node "$NPROC" -m speculators.train "${ARGS[@]}"
