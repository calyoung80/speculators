# Algorithm × model compatibility matrix

Integration branch: `integration/ascend-910b-all` (based on `upstream/main`
`af27a74` plus the extracted Ascend/GLM-MTP/streaming increments).

## Algorithms (all registered and trainable)

| Algorithm | Registry key | Native/from-scratch | Notes |
| --- | --- | --- | --- |
| DFlash | `dflash` | from scratch | Qwen3-style draft; Dense MLA via `DRAFT_ARCH=dense_mla` |
| DFlash2 | `dflash2` | from scratch | experimental objective; full verifier vocab |
| DSpark | `dspark` | from scratch | Markov + confidence head; Dense MLA via `DRAFT_ARCH=dense_mla` |
| DSpine | `dspine` | from scratch | experimental; full verifier vocab |
| Eagle-3 | `eagle3` | from scratch | Llama-style draft |
| LiLiCorr | `lilicorr` | from scratch | candidate-lattice reranker |
| P-EAGLE | `peagle` | from scratch | deprecated; Llama-style parallel depths |
| XPress | `xpress` | from scratch | DFlash backbone + XPress head |
| MTP | `mtp` | native head finetune | Qwen3-Next / Qwen3.5; needs native MTP layers |
| GLM native MTP | `glm_mtp` | native head finetune | GLM-5.3-Flash nextn head; own embed/head |

## Verifier models

| Verifier family | Supported algorithms | Notes |
| --- | --- | --- |
| Qwen3 / Qwen3.5 / Qwen3.5-MoE / Qwen3-Next | all generic algorithms; `mtp` for native MTP models | `Qwen3.5-8B` target: use `mtp` for native head or any generic draft algorithm |
| Llama family | all generic algorithms | Eagle-3/P-EAGLE reference path |
| GLM-5.3-Flash / GLM-5.x | `glm_mtp`; `dflash`/`dspark` with `DRAFT_ARCH=dense_mla` | `glm_mtp` reads `glm5_next_text` config directly and extracts nextn tensors |
| DeepSeek V3/V4 aliases | generic algorithms + dense MLA drafts | Dense MLA config path uses `deepseek_v3` |
| Other HF/vLLM verifiers | Eagle-3, P-EAGLE, DFlash, DSpark | draft architecture is independent of verifier; quantized verifiers supported |
| Full-vocabulary-only verifiers | DFlash2, DSpine | require unquantized verifier LM head |

“All models” here means every verifier architecture with a supported
config/tokenizer and hidden-state capture path; model-specific native MTP
requires either the Qwen3.5/Qwen3-Next MTP adapter or the GLM nextn adapter.

## Hidden-state backends

| Backend | Registry key | Use |
| --- | --- | --- |
| Shared filesystem | `file` | offline pre-generated hidden states or online file cache |
| Mooncake distributed store | `mooncake` | cross-node/online; `--mooncake-protocol ascend` on 910B |
| Mooncake TransferEngine NPU direct | `mooncake-te` | direct NPU hidden-state transfer with persistent buffers/ACK |
| FP8 filesystem | `fp8` | quantized file cache |
| HTTP key-value | `http` | no fabric-memory fallback |
