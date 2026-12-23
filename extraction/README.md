# Extracted increments and source map

This branch is the cleaned training integration for Ascend 910B. It is based on
`upstream/main` (`af27a74`) and keeps the unique feature work as separate
modules rather than copying old branches wholesale.

## Kept from upstream / community

- All main algorithms: DFlash, DFlash2, DSpark, DSpine, Eagle-3, LiLiCorr, MTP,
  P-EAGLE, XPress.
- Main model/config, training CLI/schema, checkpointer, distributed, Muon,
  optimizer/scheduler, docs and examples.
- Main `file`/`fp8`/`http`/`mooncake` hidden-state backends and the upstream
  Mooncake Ascend protocol/connector fixes.

## Extracted unique features

| Feature | Files | Source |
| --- | --- | --- |
| GLM native MTP model (GLM-5.3-Flash) | `src/speculators/models/glm_mtp/{__init__,config,core,layers,converter,streaming_attn}.py` | `glm-mtp-sp` / PR #1580/#1581 line of work |
| GLM MTP hidden-state mixing (HSM) | `src/speculators/models/mtp/hsm.py` | `glm-mtp-sp` |
| Ascend 910B sequence parallel + streaming | `src/speculators/train/{sequence_parallel,streaming_dataloader,noise_transforms}.py` | `glm-mtp-sp` |
| Ascend Mooncake TE direct transfer | `hs_connectors/src/hs_connectors/{mooncake_te_connector,mooncake_te_store,device}.py` | `dspark-ascend-patches` |
| Mooncake/file memory hardening | `hs_connectors/src/hs_connectors/{mooncake_store,mooncake_hidden_states_connector,transfer,page_cache_drop,readonly_views}.py` | `dspark-ascend-patches` / `glm-mtp-sp` |
| DFlash/XPress/DFlash2 Ascend + profile/metrics fixes | `src/speculators/models/dflash/{core,backbone,deep_profile,model_definitions,utils}.py`, `models/xpress/*`, `models/dspark/metrics.py`, `losses/utils.py` | `glm-mtp-sp` / `dspark-ascend-patches` |
| Released deploy-format draft loader | `src/speculators/train/released_draft.py` + `train/cli.py`/`config/schema.py` wiring | `feat/released-draft-builder` (stacked PR #1514/#1504) |
| Host-memory census probe | `src/speculators/train/hostcensus.py` (gated by `SPECULATORS_HOST_CENSUS=1`) | `dspark-ascend-patches` |
| GLM native MTP conversion/capture extensions | `src/speculators/models/mtp/{capture,capabilities,glm_glue,rope_reference}.py`, `src/speculators/convert/mtp/{glm_layout,glm_quant,layout}.py` | `feat/glm-mtp-k1` |

The canonical GLM-5.3-Flash training path is `--speculator-type glm_mtp`; the
generic `glm_glue`/`convert/mtp` files are retained for future `mtp` + GLM
conversion work and do not replace `glm_mtp`.

## Removed from the old branches

- `deploy/v3r/` archived optimization notes and backups.
- `patches/` archived branch diff bundles.
- Old `DEPLOY.md` and hardcoded Qwen3.6 start scripts (replaced by
  `examples/train/ascend910b/`).
- Old duplicate DFlash/streaming/loader implementations are not copied; main
  modules are reused.

## Validation

```bash
PYTHONPATH=src:hs_connectors/src pytest -q \
  tests/unit/models/test_mtp_glm.py \
  tests/unit/models/test_mtp_hsm.py \
  tests/unit/train/test_streaming_dataloader.py \
  tests/unit/train/test_released_draft_builder.py \
  tests/unit/train/test_released_draft_config.py \
  tests/unit/train/test_released_draft_loading.py
```

See `examples/train/ascend910b/README.md` for the 910B file/Mooncake recipes and
`docs/compatibility_matrix.md` for the algorithm/model/backend matrix.
