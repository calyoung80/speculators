"""Unit tests for MTP hidden-state mixing (HSM).

Ported from the GLM v10 stack's T1 suite (tests/test_v10_hsm.py), adapted
to the speculators batch-first layout, plain torch RNG, and config-knob
plumbing. Forward-level integration rides the ``mtp_model`` fixture.
"""

from fractions import Fraction

import pytest
import torch

from speculators.models.mtp.core import MTPDraftModel
from speculators.models.mtp.hsm import (
    hsm_p_own,
    mix_hidden_states,
    mix_hop_input,
    parse_hsm_config,
)

BATCH = 1
SEQ_LEN = 10


def _pair(seed: int = 0, batch: int = 2, seq: int = 64, hidden: int = 8):
    g = torch.Generator().manual_seed(seed)
    own = torch.randn(batch, seq, hidden, generator=g)
    teacher = torch.randn(batch, seq, hidden, generator=g)
    return own, teacher


# ===== Schedules =====


class TestSchedules:
    def test_unif_marginals(self):
        assert hsm_p_own(2, "unif") == Fraction(1, 2)
        assert hsm_p_own(3, "unif") == Fraction(2, 3)
        assert hsm_p_own(4, "unif") == Fraction(3, 4)
        assert hsm_p_own(5, "unif") == Fraction(4, 5)

    def test_esr_cumulative_dilution(self):
        assert hsm_p_own(2, "esr") == Fraction(1, 2)
        assert hsm_p_own(3, "esr") == Fraction(2, 3)
        assert hsm_p_own(4, "esr") == Fraction(11, 15)
        assert hsm_p_own(5, "esr") == Fraction(103, 135)

    def test_const_uses_p_own(self):
        assert hsm_p_own(3, "const", 0.25) == 0.25

    def test_hop_must_be_positive(self):
        with pytest.raises(ValueError):
            hsm_p_own(0, "unif")

    def test_unknown_schedule_raises(self):
        with pytest.raises(ValueError):
            hsm_p_own(3, "bogus")


# ===== Config parsing =====


class TestParseConfig:
    def test_off_forms(self):
        assert parse_hsm_config(None) is None
        assert parse_hsm_config(False) is None

    def test_true_uses_defaults(self):
        assert parse_hsm_config(True) == ("unif", 1.0)

    def test_dict_overrides(self):
        assert parse_hsm_config({"schedule": "esr"}) == ("esr", 1.0)
        assert parse_hsm_config({"schedule": "const", "p_own": 0.3}) == ("const", 0.3)

    def test_bad_schedule_raises(self):
        with pytest.raises(ValueError):
            parse_hsm_config({"schedule": "bogus"})

    def test_p_own_out_of_range_raises(self):
        with pytest.raises(ValueError):
            parse_hsm_config({"schedule": "const", "p_own": 1.5})

    def test_non_dict_raises(self):
        with pytest.raises(TypeError):
            parse_hsm_config("unif")


# ===== Mixing primitive =====


class TestMixHiddenStates:
    def test_bias_endpoint_own_is_identity(self):
        own, teacher = _pair()
        mixed, frac = mix_hidden_states(own, teacher, 1.0)
        assert mixed is own  # structural gate: zero tensors touched
        assert frac.item() == 1.0

    def test_bias_endpoint_zero_takes_teacher(self):
        own, teacher = _pair()
        mixed, frac = mix_hidden_states(own, teacher, 0.0)
        assert torch.equal(mixed, teacher)
        assert frac.item() == 0.0

    def test_zero_teacher_rows_fall_back_to_own(self):
        own, teacher = _pair()
        teacher = teacher.clone()
        teacher[:, -7:] = 0.0  # right padding
        mixed, _ = mix_hidden_states(own, teacher, 0.0)
        assert torch.equal(mixed[:, -7:], own[:, -7:])
        assert torch.equal(mixed[:, :-7], teacher[:, :-7])

    def test_statistical_frequency(self):
        own, teacher = _pair(batch=4, seq=50_000)
        _, frac = mix_hidden_states(own, teacher, 0.7)
        assert abs(frac.item() - 0.7) < 0.01

    def test_reproducible_under_seed(self):
        own, teacher = _pair()
        torch.manual_seed(123)
        m1, _ = mix_hidden_states(own, teacher, 0.5)
        torch.manual_seed(123)
        m2, _ = mix_hidden_states(own, teacher, 0.5)
        assert torch.equal(m1, m2)

    def test_grad_dual_path(self):
        own, teacher = _pair()
        a = own.detach().requires_grad_(True)
        b = teacher.detach().requires_grad_(True)
        torch.manual_seed(7)
        mixed, _ = mix_hidden_states(a, b, 1.0)
        mixed.sum().backward()
        assert a.grad is not None and a.grad.abs().sum() > 0
        assert b.grad is None
        a.grad = None
        torch.manual_seed(7)
        mixed, _ = mix_hidden_states(a, b, 0.0)
        mixed.sum().backward()
        assert b.grad is not None and b.grad.abs().sum() > 0
        # where's backward writes a ZERO grad to the unselected branch
        # (not None): no learning signal may leak, zeros are fine.
        assert a.grad is None or a.grad.abs().sum().item() == 0.0

    def test_mix_hop_input_resolves_schedule(self):
        own, teacher = _pair()
        torch.manual_seed(11)
        m1, f1 = mix_hop_input(own, teacher, 2, parse_hsm_config(True))
        torch.manual_seed(11)
        m2, f2 = mix_hidden_states(own, teacher, float(Fraction(1, 2)))
        assert torch.equal(m1, m2)
        assert f1.item() == f2.item()

    def test_shape_mismatch_raises(self):
        own, teacher = _pair()
        with pytest.raises(ValueError):
            mix_hidden_states(own, teacher[:, :-1], 0.5)


# ===== Forward integration =====


def _forward_batch(mtp_model):
    hidden_size = mtp_model.config.hidden_size
    vocab_size = mtp_model.config.vocab_size
    g = torch.Generator().manual_seed(42)
    input_ids = torch.randint(0, vocab_size, (BATCH, SEQ_LEN), generator=g)
    hidden_states = torch.randn(BATCH, SEQ_LEN, hidden_size, generator=g)
    return input_ids, hidden_states


@pytest.mark.skip(
    reason="HSM moved to glm_mtp; forward/trainer coverage lives in test_mtp_glm.py"
)
class TestForwardHSM:
    def test_hsm_none_is_bit_identical(self, mtp_model, seed):
        """No hsm kwarg vs explicit None: identical loss, logits, metrics."""
        input_ids, hidden_states = _forward_batch(mtp_model)
        with torch.no_grad():
            lg_a, loss_a, metrics_a = mtp_model(document_ids=torch.zeros_like(input_ids),
                input_ids=input_ids, hidden_states=hidden_states
            )
            lg_b, loss_b, metrics_b = mtp_model(document_ids=torch.zeros_like(input_ids),
                input_ids=input_ids, hidden_states=hidden_states, hsm=None
            )
        assert torch.equal(loss_a, loss_b)
        for x, y in zip(lg_a, lg_b, strict=True):
            assert torch.equal(x, y)
        assert set(metrics_a.keys()) == set(metrics_b.keys())
        # The loss keys of the vanilla path are preserved; upstream also reports
        # acceptance metrics alongside them.
        num_steps = mtp_model.config.num_speculative_steps
        assert {
            f"loss_step_{k}" for k in range(num_steps)
        } | {"loss_sum", "loss_total"} <= set(metrics_a.keys())

    def test_hsm_const_one_is_bit_identical(self, mtp_model, seed):
        """const p_own=1 short-circuits to own: structurally identical to off."""
        input_ids, hidden_states = _forward_batch(mtp_model)
        with torch.no_grad():
            _, loss_base, _ = mtp_model(document_ids=torch.zeros_like(input_ids),
                input_ids=input_ids, hidden_states=hidden_states
            )
            _, loss_hsm, metrics = mtp_model(document_ids=torch.zeros_like(input_ids),
                input_ids=input_ids,
                hidden_states=hidden_states,
                hsm={"schedule": "const", "p_own": 1.0},
            )
        assert torch.equal(loss_base, loss_hsm)
        for k in range(1, mtp_model.config.num_speculative_steps):
            assert metrics[f"hsm_own_frac_step_{k}"].item() == 1.0

    def test_hsm_unif_mixes_and_reports_own_fracs(self, mtp_model, seed):
        """unif schedule: hop-1 metric absent (never mixes), deeper hops
        report own-fractions matching (k-1)/k within sampling noise."""
        input_ids, hidden_states = _forward_batch(mtp_model)
        with torch.no_grad():
            _, loss, metrics = mtp_model(document_ids=torch.zeros_like(input_ids),
                input_ids=input_ids,
                hidden_states=hidden_states,
                hsm={"schedule": "unif"},
            )
        num_steps = mtp_model.config.num_speculative_steps
        assert torch.isfinite(loss)
        assert "hsm_own_frac_step_0" not in metrics
        for step in range(1, num_steps):
            expected = float(Fraction(step, step + 1))
            observed = metrics[f"hsm_own_frac_step_{step}"].item()
            # SEQ_LEN is tiny here; only assert the draw is interior.
            assert 0.0 <= observed <= 1.0
            assert observed > 0.0 or expected == 0.0
        # Vanilla loss keys are all still present alongside hsm keys.
        assert {f"loss_step_{k}" for k in range(num_steps)} <= set(metrics.keys())

    def test_hsm_bad_config_raises_in_forward(self, mtp_model, seed):
        input_ids, hidden_states = _forward_batch(mtp_model)
        with pytest.raises(ValueError):
            mtp_model(document_ids=torch.zeros_like(input_ids),
                input_ids=input_ids,
                hidden_states=hidden_states,
                hsm={"schedule": "bogus"},
            )


# ===== Trainer-kwargs plumbing =====


@pytest.mark.skip(
    reason="HSM moved to glm_mtp; trainer-kwargs coverage lives in test_mtp_glm.py"
)
class TestGetTrainerKwargs:
    def test_default_has_no_hsm(self):
        train_kwargs, val_kwargs = MTPDraftModel.get_trainer_kwargs(
            num_speculative_steps=3
        )
        assert "hsm" not in train_kwargs
        assert "hsm" not in val_kwargs

    def test_hsm_flags_flow_through(self):
        train_kwargs, val_kwargs = MTPDraftModel.get_trainer_kwargs(
            num_speculative_steps=3,
            hsm=True,
            hsm_schedule="esr",
            hsm_p_own=0.5,
        )
        assert train_kwargs["hsm"] == {"schedule": "esr", "p_own": 0.5}
        assert val_kwargs["hsm"] == train_kwargs["hsm"]

    def test_hsm_bad_schedule_raises_at_startup(self):
        with pytest.raises(ValueError):
            MTPDraftModel.get_trainer_kwargs(
                num_speculative_steps=3, hsm=True, hsm_schedule="bogus"
            )
