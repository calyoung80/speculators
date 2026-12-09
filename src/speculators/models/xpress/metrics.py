"""Loss and metrics for the XPress draft model.

loss = compound_loss(refined_tf)                       # teacher-forced prev
     + consistency_weight * mean_j compound_loss(refined_round_j)
     + base_anchor_weight * compound_loss(base_logits)  # drafter anchor

The consistency rounds re-feed the refiner its own argmax prev (round 0 seeds
from the drafter's parallel argmax) — the input distribution the head actually
meets during inference-time Jacobi decoding. Round losses are AVERAGED so
``consistency_weight`` keeps its meaning as the round count varies. The anchor
term holds the co-trained backbone's own logits to the target so the Jacobi
seed does not decay: without it the backbone drifts to serve the refiner and the
standalone drafter (the K=0 seed) degrades over a long co-training run.
"""

from typing import Any

import torch
from torch.nn.functional import cross_entropy

from speculators.losses import (
    CompoundLossOutput,
    LossConfig,
    compound_loss,
)
from speculators.models.dflash.utils import block_positions_and_loss_decay
from speculators.models.metrics import (
    compute_acceptance_rate_metrics,
    compute_base_metrics,
)

__all__ = [
    "compute_metrics",
]


def _sp_size() -> int:
    """Sequence-parallel degree, or 1 when the training package is unavailable."""
    try:
        from speculators.train.distributed import get_sp_size
    except Exception:  # noqa: BLE001  # pragma: no cover - train extras not installed
        return 1
    return get_sp_size()


def _hard_label_ce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_mask: torch.Tensor,
    pos_idx: torch.Tensor,
    decay_fn,
) -> torch.Tensor:
    """CE against HARD data labels with ``loss_function``'s weighting semantics.

    The CE here targets the token the sequence actually continued with (the
    target model's own sample at regeneration time), not the teacher argmax.
    """
    vocab = logits.shape[-1]
    elementwise = cross_entropy(
        logits.reshape(-1, vocab).float(), labels.reshape(-1), reduction="none"
    ).view(1, -1)
    mask = loss_mask.to(elementwise.dtype)
    elementwise = elementwise * mask
    if decay_fn is not None:
        elementwise = elementwise * decay_fn(
            pos_idx.to(elementwise.dtype), elementwise_loss=elementwise
        )
    numerator = elementwise.sum(dim=1)
    denominator = mask.sum(dim=1)
    if _sp_size() > 1:
        from speculators.train.sequence_parallel import sp_ratio_reduce

        numerator, denominator = sp_ratio_reduce(numerator, denominator)
    return (numerator / (denominator + 1e-8)).mean()


def _term_loss_with_optional_data_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    pos_idx: torch.Tensor,
    decay_fn,
    loss_config: LossConfig,
    *,
    with_acceptance: bool,
    with_ids: bool,
    ce_data_labels: torch.Tensor | None,
) -> CompoundLossOutput:
    """Teacher-distillation loss, optionally with CE re-pointed at data labels."""
    metric_terms = ("tv",) if with_acceptance else ()
    if ce_data_labels is None or "ce" not in loss_config:
        return compound_loss(
            logits,
            targets,
            loss_mask,
            pos_idx,
            loss_config=loss_config,
            decay_fn=decay_fn,
            metric_terms=metric_terms,
            with_ids=with_ids,
        )

    soft_config = {k: v for k, v in loss_config.items() if k != "ce"}
    full = compound_loss(
        logits,
        targets,
        loss_mask,
        pos_idx,
        loss_config=loss_config,
        decay_fn=decay_fn,
        metric_terms=metric_terms,
        with_ids=with_ids,
    )
    if soft_config:
        soft = compound_loss(
            logits,
            targets,
            loss_mask,
            pos_idx,
            loss_config=soft_config,
            decay_fn=decay_fn,
            metric_terms=metric_terms,
            with_ids=with_ids,
        )
        base_loss = soft.loss
        term_losses = dict(soft.term_losses)
        pred_ids, target_ids = soft.pred_ids, soft.target_ids
        metric_values = soft.metric_terms
    else:
        base_loss = logits.new_zeros((), dtype=torch.float32)
        term_losses = {}
        pred_ids, target_ids = full.pred_ids, full.target_ids
        metric_values = full.metric_terms

    ce = _hard_label_ce(logits, ce_data_labels, loss_mask, pos_idx, decay_fn)
    ce_weight = loss_config["ce"][1]
    term_losses["ce_loss"] = ce.detach()
    return CompoundLossOutput(
        base_loss + ce_weight * ce,
        term_losses,
        pred_ids,
        target_ids,
        metric_values,
    )


def compute_metrics(
    logits_tf: torch.Tensor,
    round_logits: list[torch.Tensor],
    base_logits: torch.Tensor | None,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int,
    loss_config: LossConfig,
    gamma: float = 4.0,
    consistency_weight: float = 0.3,
    base_anchor_weight: float | torch.Tensor = 0.6,
    base_anchor_full_weight: bool = False,
    per_position_loss_weight: str = "fixed-exp-decay",
    dpace_alpha: float = 0.5,
    sample_from_anchor: bool = False,
    ce_data_labels: torch.Tensor | None = None,
    data_labels: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Compute the XPress loss and a metrics dict (``*_sum``/``*_total`` pairs)."""
    device = logits_tf.device
    pos_idx, decay_fn = block_positions_and_loss_decay(
        loss_mask,
        block_size,
        gamma=gamma,
        per_position_loss_weight=per_position_loss_weight,
        dpace_alpha=dpace_alpha,
        sample_from_anchor=sample_from_anchor,
    )

    def _term_loss(logits, term_decay_fn, *, with_acceptance=False, with_ids=False):
        return _term_loss_with_optional_data_ce(
            logits,
            targets,
            loss_mask,
            pos_idx,
            term_decay_fn,
            loss_config,
            with_acceptance=with_acceptance,
            with_ids=with_ids,
            ce_data_labels=ce_data_labels,
        )

    teacher_forced = _term_loss(
        logits_tf, decay_fn, with_acceptance=True, with_ids=True
    )
    loss_tf = teacher_forced.loss
    loss = loss_tf

    metrics: dict[str, Any] = {}
    ones = torch.ones((), device=device)
    metrics["tf_loss_sum"] = loss_tf.detach().clone()
    metrics["tf_loss_total"] = ones.clone()

    round_losses = []
    for logits_j in round_logits:
        loss_j = _term_loss(logits_j, decay_fn).loss
        round_losses.append(loss_j)
    if round_losses:
        loss_cons = torch.stack(round_losses).mean()
        loss = loss + consistency_weight * loss_cons
        metrics["consistency_loss_sum"] = loss_cons.detach().clone()
        metrics["consistency_loss_total"] = ones.clone()
        for j, loss_j in enumerate(round_losses):
            metrics[f"consistency_round{j}_loss_sum"] = loss_j.detach().clone()
            metrics[f"consistency_round{j}_loss_total"] = ones.clone()

    if base_logits is not None:
        anchor_decay_fn = None if base_anchor_full_weight else decay_fn
        base = _term_loss(base_logits, anchor_decay_fn, with_acceptance=True)
        loss_base = base.loss
        metrics.update(
            compute_acceptance_rate_metrics(
                1.0 - base.metric_terms["tv"], loss_mask, name="base_accept_rate"
            )
        )
        loss = loss + base_anchor_weight * loss_base
        metrics["base_anchor_loss_sum"] = loss_base.detach().clone()
        metrics["base_anchor_loss_total"] = ones.clone()

    metrics.update(
        compute_acceptance_rate_metrics(
            1.0 - teacher_forced.metric_terms["tv"], loss_mask
        )
    )
    # Score refined predictions with teacher-forced predecessors.
    metrics.update(
        compute_base_metrics(
            loss,
            teacher_forced.term_losses,
            teacher_forced.pred_ids == teacher_forced.target_ids,
            loss_mask,
            block_size,
            sample_from_anchor,
        )
    )

    if data_labels is not None:
        mask = loss_mask.to(logits_tf.dtype)
        hits = (logits_tf.argmax(dim=-1) == data_labels).to(mask.dtype)
        metrics["accuracy_sum"] = (hits * mask).sum()
        metrics["accuracy_total"] = mask.sum().clamp_min(1.0)

    return loss, metrics
