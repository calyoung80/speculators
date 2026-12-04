"""Hidden-state mixing (HSM) for MTP chain training.

Ported from the GLM v10 training stack (``v10_hsm.py``), which in turn
vendors Megatron-LM's ``multi_token_prediction._mix_hidden_state_history``
(the upstream per-token Bernoulli draw law and invalid-row guard are
preserved; see "Deltas" below).

Motivation
----------
Vanilla teacher-forced MTP training chains the draft's own previous
output as the hidden-state input of every hop ``k >= 2``, while each
hop's token embedding comes from ground-truth ids. At serve time the
chain likewise consumes its own states — but training never lets the
draft see the verifier's states at those offsets, so the deep hops
drift (per-position acceptance decays steeply with hop depth). HSM
mixes, per token and per hop, between:

    own     = the chain's own previous output (``mtp_output``)
    teacher = the verifier hidden state at offset ``k-1`` — the state
              encoding exactly the token prefix the own state imitates
              at hop ``k`` (both "have seen" tokens through ``t+k-1``)

with ``P(own)`` following a per-hop schedule (1-based hop ``k``):

    unif  : ``(k-1)/k``        — uniform-history marginal (mcore law)
    esr   : ``1 - prod_{j=0}^{k-2} 2^j/(2^j+1)`` — cumulative dilution
             (modelopt ``sparse_replace`` / hf-eagle ``num_to_replace``)
    const : ``p_own``          — schedule-free constant

Hop ``k=1`` never mixes (upstream convention): its input is the
verifier state itself. Serving is unaffected: the mix only runs when
the training forward pass is called with an ``hsm`` config.

Deltas from the v10 / mcore vendored version
--------------------------------------------
1. Batch-first ``[B, S, H]`` tensors (speculators convention).
2. Plain per-device torch RNG. The v10 port needed a dedicated mcore
   RNG-tracker stream because its TP ranks process shared rows;
   speculators trains data-parallel (each rank owns its microbatch),
   so the ambient generator is correct and reproducible via the
   trainer seed.
3. Config-driven (``hsm`` forward kwarg) instead of environment
   variables; JSON-serializable so it can ride ``train_call_kwargs``.
4. No zero-pad tail: the MTP forward trims ``valid_len`` so the
   teacher slice ``hidden_states[:, step : step + valid_len]`` is
   always in-bounds. The upstream invalid-row guard is kept anyway —
   right-padded teacher rows (mixed-length batches) must not replace
   own states.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any, NamedTuple

import torch

__all__ = [
    "HSMConfig",
    "hsm_p_own",
    "mix_hidden_states",
    "mix_hop_input",
    "parse_hsm_config",
]

_VALID_SCHEDULES = ("unif", "esr", "const")


class HSMConfig(NamedTuple):
    """Resolved HSM knobs; ``schedule`` selects the per-hop P(own) law."""

    schedule: str
    p_own: float


def parse_hsm_config(hsm: bool | dict[str, Any] | None) -> HSMConfig | None:
    """Normalize an ``hsm`` forward kwarg into a validated config.

    ``None``/``False`` disable HSM (returns ``None`` — the no-HSM path
    stays bit-identical to a build without this module). ``True`` uses
    defaults; a dict may override ``schedule`` and ``p_own``.
    """
    if hsm is None or hsm is False:
        return None
    if hsm is True:
        hsm = {}
    if not isinstance(hsm, dict):
        raise TypeError(f"hsm must be bool | dict | None, got {type(hsm)!r}")
    schedule = hsm.get("schedule", "unif")
    p_own = float(hsm.get("p_own", 1.0))
    if schedule not in _VALID_SCHEDULES:
        raise ValueError(
            f"hsm schedule must be one of {_VALID_SCHEDULES}, got {schedule!r}"
        )
    if not 0.0 <= p_own <= 1.0:
        raise ValueError(f"hsm p_own must be within [0, 1], got {p_own}")
    return HSMConfig(schedule, p_own)


def hsm_p_own(k: int, schedule: str, p_own: float = 1.0) -> float | Fraction:
    """P(own state) at 1-based hop ``k`` under ``schedule``.

    ``unif``/``esr`` are exact ``Fraction``s (test-assertable); ``const``
    returns ``p_own`` as float.
    """
    if k < 1:
        raise ValueError(f"hop k must be >= 1, got {k}")
    if schedule == "unif":
        return Fraction(k - 1, k)
    if schedule == "esr":
        keep = Fraction(1)
        for j in range(k - 1):
            keep *= Fraction(2**j, 2**j + 1)
        return 1 - keep
    if schedule == "const":
        return float(p_own)
    raise ValueError(f"hsm schedule must be one of {_VALID_SCHEDULES}, got {schedule!r}")


def mix_hidden_states(
    own: torch.Tensor,
    teacher: torch.Tensor,
    p_own: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token Bernoulli mix of ``own`` vs ``teacher`` hidden states.

    Both tensors are ``[B, S, H]``. Returns ``(mixed, own_fraction)``
    where ``own_fraction`` is a 0-dim float tensor measuring the observed
    fraction of rows kept as ``own`` (selected rows are exact copies, so
    bitwise equality probes the draw — catching RNG divergence in the
    field).

    Endpoints are structural (gate 2 of the v10 port): ``p_own >= 1``
    returns ``own`` itself (zero tensors touched); ``p_own <= 0`` returns
    ``teacher`` everywhere except invalid rows. The upstream
    invalid-row guard applies at every ``p``: all-zero ``teacher`` rows
    (right padding) always fall back to ``own``.
    """
    if own.shape != teacher.shape:
        raise ValueError(
            f"own/teacher shape mismatch: {tuple(own.shape)} vs {tuple(teacher.shape)}"
        )
    if p_own >= 1.0:
        return own, torch.tensor(1.0, device=own.device)
    with torch.no_grad():
        use_own = torch.rand(
            own.shape[:2], device=own.device, generator=generator
        ).lt(p_own)
        use_own = use_own.unsqueeze(-1)
        # Upstream invalid-row guard: a zero teacher row cannot replace own.
        use_own = use_own | ~teacher.any(dim=-1, keepdim=True)
    mixed = torch.where(use_own, own, teacher)
    with torch.no_grad():
        own_fraction = (mixed == own).all(dim=-1).float().mean()
    return mixed, own_fraction


def mix_hop_input(
    own: torch.Tensor,
    teacher: torch.Tensor,
    k: int,
    config: HSMConfig,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve the schedule at 1-based hop ``k`` and mix; see module docstring."""
    p = hsm_p_own(k, config.schedule, config.p_own)
    return mix_hidden_states(own, teacher, float(p), generator=generator)
