"""GLM native-MTP speculator model (training port).

Chains the GLM-5.3 nextn head (``layers.{num_hidden_layers}`` in the
verifier checkpoint) over ``num_speculative_steps`` hops, teacher-forced,
mirroring the v10 megatron recipe exactly:

* hop ``k`` (1-based) embeds token ``t+k-1`` (``ids`` rolled by ``k-1``),
  takes the previous hop's **post-final-norm** output as the hidden-state
  input (hop 1 uses the verifier's last hidden states), and predicts token
  ``t+k`` — so hop 1 proposes the immediate next token, matching the
  ``deepseek_mtp`` K=5 proposer the served checkpoints run under.
* input fusion: ``eh_proj(cat([enorm(embeds), hnorm(hidden)]))`` — E first
  (mcore ``_concat_embeddings`` order; the opposite of DeepSeek-V3).
* the recycled chain state and the logits input are the same post-norm
  tensor (vllm: "the post-norm result feeds both draft logits and the
  next recycled hidden state").

HSM (hidden-state mixing) integrates at hops ``k >= 2``: the hidden-state
input is drawn per token from {own previous output, teacher state at
offset ``k-1``} with the per-hop schedule — identical semantics to
:mod:`speculators.models.mtp.hsm`.

Memory note: with a ``loss_mask`` and B==1 the lm_head + CE run on the
selected masked rows only (identical scalar and gradients to the masked
mean over all rows — the v10 row-selection identity), and the returned
per-step logits are the selected rows' logits. Without a mask the full
``[B, L, V]`` logits are materialized (small-sequence / eval path).
"""

import logging
from typing import Any, ClassVar

import torch
from torch import nn

from speculators import SpeculatorModel
from speculators.models.glm_mtp.config import GLMMTPSpeculatorConfig
from speculators.models.glm_mtp.layers import (
    GLMMTPDecoderLayer,
    GLMMTPRMSNorm,
)
from speculators.models.mtp.core import compute_step_weights


def _sp_chunking(valid_len: int) -> tuple[int, int, int]:
    """(base, local_len, sp_size) for the trainable rows."""
    try:
        from speculators.train.distributed import get_sp_rank, get_sp_size
        sp = get_sp_size()
    except Exception:
        sp = 1
    if sp <= 1:
        return 0, valid_len, 1
    # Equal chunks are mandatory: all_to_all output slots are sized by the
    # local rank's chunk, so unequal S_local across ranks mismatches the
    # send/recv shapes and deadlocks hccl. Floor to a multiple of sp.
    valid_len -= valid_len % sp
    rank = get_sp_rank()
    lo = rank * valid_len // sp
    hi = (rank + 1) * valid_len // sp
    return lo, hi - lo, sp

from speculators.models.mtp.hsm import mix_hop_input, parse_hsm_config

logger = logging.getLogger(__name__)

__all__ = ["GLMMTPDraftModel"]

_IGNORE_INDEX = -100
# Row-chunk width for the full-vocab CE path (no loss_mask selection):
# bounds the [chunk, vocab] logits graph at ~1.3GB fp32 per chunk.
_CE_CHUNK_ROWS = 1024


@SpeculatorModel.register("glm_mtp")
class GLMMTPDraftModel(SpeculatorModel):
    """GLM-5.3 native MTP draft head with its own embed/lm head."""

    config_class: ClassVar[type[GLMMTPSpeculatorConfig]] = GLMMTPSpeculatorConfig  # type: ignore[misc]
    # The eh_proj + decoder block is checkpointed inside _layer_forward
    # (the custom GLM layer is outside HF's GradientCheckpointingLayer
    # machinery, so the flag is honored manually there).
    supports_gradient_checkpointing: ClassVar[bool] = True

    def __init__(self, config: GLMMTPSpeculatorConfig, **kwargs: Any) -> None:
        super().__init__(config=config, **kwargs)
        cfg = self.config
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.enorm = GLMMTPRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.hnorm = GLMMTPRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.eh_proj = nn.Linear(cfg.hidden_size * 2, cfg.hidden_size, bias=False)
        self.decoder_layer = GLMMTPDecoderLayer(cfg)
        self.final_norm = GLMMTPRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        # HF template tail: registers transformers-5.x bookkeeping such as
        # `all_tied_weights_keys` (from_pretrained's missing-key pass reads
        # it) without touching any weights.
        self.post_init()

    @property
    def target_layer_ids(self) -> list[int]:
        """GLM MTP consumes the verifier's last hidden layer only."""
        return [-1]

    @property
    def layers(self) -> nn.ModuleList:
        """Expose the attention and MoE blocks as FSDP units.

        Each unit must be the same module that GradientCheckpointingLayer
        checkpoints (both blocks inherit it), so the backward recompute
        re-arms each unit's unshard hooks instead of raising "mixed
        torch.Tensor and DTensor". Two units instead of one 8.6B layer keeps
        the peak unshard+grad footprint at the MoE unit's ~7.3GiB (bf16,
        with --fsdp-reduce-dtype bfloat16) rather than ~34GiB. A transient
        ModuleList (mirroring MTPDraftModel.layers) so
        ``verify_training_compatible`` finds the attribute without adding a
        duplicate registration to the state dict.
        """
        return nn.ModuleList(
            [self.decoder_layer.self_attn, self.decoder_layer.mlp]
        )

    @property
    def num_hidden_layers(self) -> int:
        """The native GLM MTP head is a single decoder layer."""
        return 1

    def _layer_forward(self, embeds: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """eh fusion + decoder layer + final norm -> post-norm state.

        Gradient checkpointing of the decoder block is handled by HF's
        GradientCheckpointingLayer on the layer itself (enabled via the
        trainer's ``--gradient-checkpointing``), which is the supported
        composition with FSDP2; eh_proj stays outside the checkpoint and its
        [B, S, H] activation is cheap.
        """
        fused = torch.cat((self.enorm(embeds), self.hnorm(hidden)), dim=-1)
        x = self.eh_proj(fused)
        x = self.decoder_layer(x)
        return self.final_norm(x)

    def _step_ce(
        self,
        d: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Per-step masked-mean CE (logits are NOT materialized).

        Returns (differentiable_loss, None). With a mask and B==1, selects
        masked rows before the head (v10 identity: identical scalar and
        gradients to the masked mean over all rows); otherwise chunks rows
        through the head. In training the whole head+CE computation is
        checkpointed: the [rows, 154880] fp32 log-softmax buffers (~2.9GiB
        per hop on dense 8k blocks) are recomputed in backward instead of
        living in the graph, and no logits are kept (the trainer never
        consumes the returned draft tokens for glm_mtp).
        """
        bsz = d.shape[0]
        if mask is not None and bsz == 1:
            sel = torch.nonzero(mask[0], as_tuple=False).squeeze(-1)
            n_sel = int(sel.numel())
            if n_sel == 0:
                # Zero gradient contribution, but keep the autograd graph
                # connected (SP chunks can be entirely unmasked). The dummy
                # row keeps lm_head used on every rank so DDP buckets
                # complete (find_unused can then stay False).
                if self.training and torch.is_grad_enabled():
                    ce0 = torch.utils.checkpoint.checkpoint(
                        self._ce_selected,
                        d[0, :1],
                        targets[0, :1],
                        1,
                        use_reentrant=False,
                    )
                else:
                    ce0 = self._ce_selected(d[0, :1], targets[0, :1], 1)
                return d.sum() * 0.0 + ce0 * 0.0, None
            rows, tgt = d[0, sel], targets[0, sel]
            if self.training and torch.is_grad_enabled():
                ce = torch.utils.checkpoint.checkpoint(
                    self._ce_selected, rows, tgt, n_sel, use_reentrant=False
                )
            else:
                ce = self._ce_selected(rows, tgt, n_sel)
            return ce, None
        if self.training and torch.is_grad_enabled():
            ce = torch.utils.checkpoint.checkpoint(
                self._ce_chunked, d, targets, mask, use_reentrant=False
            )
        else:
            ce = self._ce_chunked(d, targets, mask)
        return ce, None

    def _ce_selected(
        self, rows: torch.Tensor, tgt: torch.Tensor, denom: int
    ) -> torch.Tensor:
        # Chunked: the [n_sel, V] logits must never materialize in full.
        # 128k windows select up to ~19k rows -> ~12GB fp32 in one shot
        # (the 128k smoke OOM). Chunks of _CE_CHUNK_ROWS keep the peak at
        # ~1-2GB; the running sum carries exact gradients either way.
        total = rows.new_zeros((), dtype=torch.float32)
        for start in range(0, rows.shape[0], _CE_CHUNK_ROWS):
            chunk = rows[start : start + _CE_CHUNK_ROWS]
            logits = self.lm_head(chunk)
            ce = torch.nn.functional.cross_entropy(
                logits.float(),
                tgt[start : start + _CE_CHUNK_ROWS],
                ignore_index=_IGNORE_INDEX,
                reduction="sum",
            )
            total = total + ce
        return total / denom

    def _ce_chunked(
        self,
        d: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        total = d.new_zeros(())
        valid = 0
        flat = d.reshape(-1, d.shape[-1])
        flat_targets = targets.reshape(-1).clone()
        if mask is not None:
            flat_targets[~mask.reshape(-1)] = _IGNORE_INDEX
        for start in range(0, flat.shape[0], _CE_CHUNK_ROWS):
            chunk = flat[start : start + _CE_CHUNK_ROWS]
            logits = self.lm_head(chunk)
            tgt = flat_targets[start : start + _CE_CHUNK_ROWS]
            ce = torch.nn.functional.cross_entropy(
                logits.float(), tgt, ignore_index=_IGNORE_INDEX, reduction="sum"
            )
            total = total + ce
            valid += int((tgt != _IGNORE_INDEX).sum().item())
        return total / max(valid, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
        step_weights: list[float] | None = None,
        hsm: bool | dict[str, Any] | None = None,
        **kwargs: Any,  # noqa: ARG002
    ) -> tuple:
        """Teacher-forced MTP chain forward (training/validation only).

        :param input_ids: Token IDs [B, S]; embedding source and targets.
        :param hidden_states: Verifier last hidden states [B, S, H].
        :param loss_mask: Optional binary mask [B, S]; 1 = compute loss.
        :param step_weights: Per-step loss weights (None = 1.0 per step).
        :param hsm: Hidden-state mixing config (None = off, bit-identical
            vanilla chain); see :mod:`speculators.models.mtp.hsm`.
        :return: (logits_list, loss, metrics)
        """
        input_ids = input_ids.long()
        device = input_ids.device
        bsz, seq_len = input_ids.shape
        num_steps = self.config.num_speculative_steps

        if step_weights is not None and len(step_weights) != num_steps:
            raise ValueError(
                f"step_weights has {len(step_weights)} entries but "
                f"num_speculative_steps={num_steps}; expected exactly "
                f"{num_steps} weights."
            )
        hsm_config = parse_hsm_config(hsm)

        # hop k predicts ids[t+k]: the deepest hop needs t+K <= S-1,
        # so the trainable window is L = S - K rows (short seqs trim steps).
        effective_steps = num_steps
        while effective_steps > 1 and seq_len - effective_steps < 1:
            effective_steps -= 1
        valid_len = seq_len - effective_steps
        if valid_len < 1:
            raise ValueError(
                f"Sequence too short for GLM MTP: seq_len={seq_len}, "
                f"num_steps={num_steps}."
            )

        all_logits: list[torch.Tensor] = []
        step_losses: list[torch.Tensor] = []
        metrics: dict[str, float | torch.Tensor] = {}
        weights = step_weights or [1.0] * effective_steps

        # Sequence-parallel chunking of the trainable rows: each rank trains a
        # contiguous chunk [base, base+loc). Teacher hidden_states stay FULL
        # on device; hop inputs slice them with global (base+step) offsets, so
        # HSM mixing and hop chains have no chunk-boundary artifacts. sp=1
        # keeps everything bit-identical (base=0, loc=valid_len).
        base, loc, sp_size = _sp_chunking(valid_len)
        if sp_size > 1 and loc < 1:
            raise ValueError(
                f"valid_len={valid_len} too small for sp_size={sp_size}"
            )
        h_prev = None  # local chain state, set at each hop

        for step in range(effective_steps):
            # hop k = step+1: embeds ids[t+k-1] = ids[t+step] -- LOCAL chunk
            step_embeds = self.embed_tokens(
                input_ids[:, base + step : base + step + loc]
            )
            if hsm_config is not None and step >= 1:
                step_hidden, own_frac = mix_hop_input(
                    h_prev,
                    hidden_states[:, base + step : base + step + loc],
                    step + 1,
                    hsm_config,
                )
                metrics[f"hsm_own_frac_step_{step}"] = own_frac
            elif step == 0:
                # hop 1: teacher state at the chunk's own positions
                step_hidden = hidden_states[:, base : base + loc]
            else:
                step_hidden = h_prev
            d = self._layer_forward(step_embeds, step_hidden)
            step_targets = input_ids[
                :, base + step + 1 : base + step + 1 + loc
            ]
            # The loss mask aligns with TARGET positions: hop k's target
            # ids[t+k] is trainable iff mask[t+k] == 1 (v10: mask_all[0, k:]).
            step_mask = (
                loss_mask[:, base + step + 1 : base + step + 1 + loc]
                if loss_mask is not None
                else None
            )
            raw_loss_k, logits_k = self._step_ce(d, step_targets, step_mask)
            loss_k = weights[step] * raw_loss_k
            step_losses.append(loss_k)
            metrics[f"loss_step_{step}"] = loss_k.detach().clone()
            if logits_k is not None:
                all_logits.append(logits_k)
            h_prev = d

        loss = step_losses[0]
        for k in range(1, effective_steps):
            loss = loss + step_losses[k]
        metrics["loss_sum"] = loss.detach().clone()
        metrics["loss_total"] = torch.tensor(1.0, device=device)
        return all_logits, loss, metrics

    @classmethod
    def from_training_args(  # type: ignore[override]
        cls,
        verifier_config: Any,
        *,
        num_speculative_steps: int = 5,
        verifier_name_or_path: str | None = None,
        **kwargs: Any,
    ) -> "GLMMTPDraftModel":
        """Build the draft from the verifier's native MTP (nextn) weights.

        The GLM checkpoint stores the nextn module un-quantized (BF16) at
        ``model.language_model.layers.{num_hidden_layers}.*`` even inside
        w8a8 exports; those tensors warm-start every parameter of this
        model (embed, eh stack, decoder layer, MoE, final norm, lm head).
        The DSA indexer weights are skipped (dense-attention training).

        ``freeze_routed_experts`` (from the CLI of the same name) pins the
        288 routed experts (7.25B params, 82% of the head) with
        requires_grad_(False): no gradients, no optimizer state, and no
        unsharded grad buffers during FSDP's backward reduce -- the single
        biggest memory lever on a 61GB die.
        """
        if verifier_name_or_path is None:
            raise ValueError(
                "verifier_name_or_path is required for GLM MTP training: "
                "the verifier checkpoint must contain the native nextn "
                "weights (model.language_model.layers.{N}.*) to extract."
            )
        from speculators.models.glm_mtp.converter import GLMMTPConverter  # noqa: PLC0415

        config = GLMMTPConverter.config_from_verifier(
            verifier_name_or_path,
            num_speculative_steps=num_speculative_steps,
        )
        model = cls(config=config)
        state_dict = GLMMTPConverter(verifier_name_or_path).extract()
        model.load_state_dict(state_dict, strict=True)
        if kwargs.get("freeze_routed_experts", False):
            model.decoder_layer.mlp.experts.requires_grad_(False)
        return model

    @staticmethod
    def get_trainer_kwargs(**kwargs) -> tuple[dict, dict]:
        """step_weights (FastMTP) + optional hsm dict; mirrors MTPDraftModel."""
        step_weights = kwargs.get("step_weights")
        if step_weights is None:
            if "num_speculative_steps" not in kwargs:
                raise ValueError(
                    "num_speculative_steps must be set from the model config "
                    "before calling get_trainer_kwargs"
                )
            step_weights = compute_step_weights(
                beta=kwargs.get("step_weight_beta", 0.6),
                num_steps=kwargs["num_speculative_steps"],
            )
        train_kwargs: dict[str, Any] = {"step_weights": step_weights}
        if kwargs.get("hsm"):
            hsm_dict = {
                "schedule": kwargs.get("hsm_schedule", "unif"),
                "p_own": float(kwargs.get("hsm_p_own", 1.0)),
            }
            parse_hsm_config(hsm_dict)  # validate at startup
            train_kwargs["hsm"] = hsm_dict
        val_kwargs = train_kwargs.copy()
        return train_kwargs, val_kwargs
