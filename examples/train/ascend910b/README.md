# Ascend 910B training recipes

This directory is the training entry point for the extracted integration branch.
It covers:

- **Qwen3.5-8B**: `mtp` (native MTP) plus every generic algorithm in the
  registry (`dflash`, `dflash2`, `dspark`, `dspine`, `eagle3`, `lilicorr`,
  `peagle`, `xpress`).
- **GLM-5.3-Flash**: `glm_mtp` (native GLM nextn head), plus `dflash`/`dspark`
  with `DRAFT_ARCH=dense_mla` for GLM-5.x dense-MLA drafts.
- **Hidden-state transport**: `file` (shared filesystem / offline) and
  `mooncake` (distributed store; `mooncake-te` direct NPU transfer also works).

All scripts use `torchrun -m speculators.train`; no archived `scripts/train.py`
copy is required.

## Files

| File | Purpose |
| --- | --- |
| `run_ascend910b.sh` | Generic launcher for all algorithms and both transports |
| `smoke_qwen3_8b_all.sh` | Smoke all generic algorithms on Qwen3-8B |
| `qwen3_5_8b_mtp_file.sh` | Qwen3.5-8B MTP, offline file backend |
| `qwen3_5_8b_mtp_mooncake.sh` | Qwen3.5-8B MTP, online Mooncake backend |
| `glm_5_3_flash_glm_mtp_file.sh` | GLM-5.3-Flash native MTP, offline file backend |
| `glm_5_3_flash_glm_mtp_mooncake.sh` | GLM-5.3-Flash native MTP, online Mooncake backend |

## Environment (910B container)

The reference container is `quay.io/ascend/vllm-ascend:v0.23.0` with CANN 9.1.0,
vLLM/vllm-ascend 0.23.0 and `mooncake-transfer-engine-npu` (0.3.11.post1 or
newer). Install `deploy/sitecustomize.py` in the container's `site-packages` if
the image's vLLM-Ascend build needs the `topk_softmax`/global-patch shim. For
910B inference, the matching vLLM/vllm-ascend Ascend patches from the project
deployment notes are still required on the producer side.

```bash
export REPO_ROOT=/path/to/speculators
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/hs_connectors/src:${PYTHONPATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 1. Prepare data

```bash
MODEL_PATH=/mnt/models/Qwen3.5-8B
DATA_PATH=./output/qwen3_5_8b_mtp

speculators prepare-data \
  --model "$MODEL_PATH" \
  --data /path/to/on_policy_responses.jsonl \
  --output "$DATA_PATH" \
  --max-samples 5000 \
  --seq-length 8192 \
  --no-skip-token-freq
```

If the JSONL contains natural-language conversations rather than pretokenized
rows, add `--render-endpoint http://127.0.0.1:8000` and keep the vLLM server
running during preparation.

## 2. Launch the vLLM producer

Use NPUs 4,5 for vLLM (TP=2) and NPUs 6,7 for training, matching the 8×910B
layout. `TARGET_LAYER_IDS` must match between vLLM and training. For Qwen3.5-8B
MTP it is the verifier's final layer id; verify it from the model's
`config.json` (`num_hidden_layers`) and use the same value in both commands.

### File backend (shared filesystem / offline)

```bash
ASCEND_RT_VISIBLE_DEVICES=4,5 VLLM_PLUGINS=ascend \
python scripts/launch_vllm.py "$MODEL_PATH" \
  --hidden-states-backend file \
  --hidden-states-path "$DATA_PATH/hidden_states" \
  --target-layer-ids "$TARGET_LAYER_IDS" \
  -- \
  --tensor-parallel-size 2 \
  --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.8 \
  --trust-remote-code \
  --enforce-eager
```

Then run the offline wrapper with `ON_MISSING=raise` (the default):

```bash
MODEL_PATH="$MODEL_PATH" DATA_PATH="$DATA_PATH" TARGET_LAYER_IDS="$TARGET_LAYER_IDS" \
  bash examples/train/ascend910b/qwen3_5_8b_mtp_file.sh
```

### Mooncake backend (online)

```bash
ASCEND_RT_VISIBLE_DEVICES=4,5 VLLM_PLUGINS=ascend \
python scripts/launch_vllm.py "$MODEL_PATH" \
  --hidden-states-backend mooncake \
  --mooncake-master 127.0.0.1:50051 \
  --mooncake-metadata-server P2PHANDSHAKE \
  --mooncake-protocol ascend \
  --target-layer-ids "$TARGET_LAYER_IDS" \
  -- \
  --tensor-parallel-size 2 \
  --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.8 \
  --trust-remote-code \
  --enforce-eager
```

```bash
MODEL_PATH="$MODEL_PATH" DATA_PATH="$DATA_PATH" TARGET_LAYER_IDS="$TARGET_LAYER_IDS" \
VLLM_ENDPOINT=http://127.0.0.1:8000/v1 \
  bash examples/train/ascend910b/qwen3_5_8b_mtp_mooncake.sh
```

For direct NPU TransferEngine transfer, use `--hidden-states-backend mooncake-te
--mooncake-te-zmq-port 9999 --mooncake-te-producer-ip 127.0.0.1` on both sides
and set `HIDDEN_STATES_BACKEND=mooncake-te` for training.

## 3. GLM-5.3-Flash

```bash
MODEL_PATH=/mnt/models/GLM-5.3-Flash DATA_PATH=./output/glm_5_3_flash_mtp \
  bash examples/train/ascend910b/glm_5_3_flash_glm_mtp_file.sh

# online Mooncake:
MODEL_PATH=/mnt/models/GLM-5.3-Flash DATA_PATH=./output/glm_5_3_flash_mtp \
  bash examples/train/ascend910b/glm_5_3_flash_glm_mtp_mooncake.sh
```

`glm_mtp` extracts the verifier's native nextn head directly from
`model.language_model.layers.{num_hidden_layers}.*`; no separate conversion
step is required. The wrappers default to `FREEZE_ROUTED_EXPERTS=1` and
`GRADIENT_CHECKPOINTING=1` for the 8.6B head on 60GB dies. Use `EXTRA_ARGS="--fsdp-shard"`
with `NPROC=2` if the remaining parameters still do not fit.

## 4. Qwen3-8B all-algorithm smoke

Qwen3-8B is the smoke verifier for the generic algorithms. `MTP` and
`glm_mtp` are excluded because they require a native MTP head (use
Qwen3.5-8B / GLM-5.3-Flash respectively).

```bash
MODEL_PATH=/mnt/models/Qwen3-8B DATA_PATH=./output/smoke_qwen3_8b \
TARGET_LAYER_IDS="2 18 33" \
  bash examples/train/ascend910b/smoke_qwen3_8b_all.sh
```

Default `SMOKE_MODE=dry-run` builds each draft, saves an initialized checkpoint,
and exits before data loading. Set `SMOKE_MODE=train` (with prepared data) to run
one optimizer step per algorithm. Use `ALGORITHMS="dflash dspark"` for a subset.

## 5. Any algorithm

```bash
MODEL_PATH=/mnt/models/Qwen3.5-8B \
SPECULATOR_TYPE=dflash \
DATA_PATH=./output/qwen3_5_8b_dflash \
TARGET_LAYER_IDS="2 16 31" \
HIDDEN_STATES_BACKEND=file \
  bash examples/train/ascend910b/run_ascend910b.sh
```

Supported `SPECULATOR_TYPE` values and their automatic flags:

| Type | Flags added by the launcher |
| --- | --- |
| `dflash`, `dflash2`, `dspark`, `dspine`, `lilicorr`, `xpress` | `--num-layers 5`, `--draft-attn-impl sdpa`, `--block-size 8`, `--max-anchors 512`; DSpark also adds its Markov/confidence defaults |
| `eagle3`, `peagle` | `--num-layers 1`, `--draft-attn-impl sdpa`; P-EAGLE adds `--num-depths 8` |
| `mtp` | `--target-layer-ids`, `--draft-attn-impl sdpa`, step weights |
| `glm_mtp` | GLM nextn head; no draft-shaping flags |

Common overrides: `NUM_LAYERS`, `DRAFT_VOCAB_SIZE`, `DRAFT_ARCH`,
`TARGET_LAYER_IDS`, `EXTRA_ARGS`, `NPROC`, `ASCEND_RT_VISIBLE_DEVICES`.
For GLM-5.3-Flash dense-MLA DSpark/DFlash, set `DRAFT_ARCH=dense_mla` and
`DRAFT_VOCAB_SIZE` if a reduced vocabulary is used.

## 6. Post-training

- Qwen MTP: `speculators stitch-mtp <checkpoint> <verifier> --output-path <dir>`.
- Other algorithms: `speculators convert` / standard checkpoint loading; see
  the algorithm docs.
- `SPECULATORS_HOST_CENSUS=1` enables the read-only host-memory census probe
  every 5 steps on node-leader ranks (`HOST_CENSUS=1` in the launcher).
