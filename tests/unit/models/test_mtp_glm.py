"""Unit tests for the GLM native-MTP draft model (glm_mtp).

Covers: layer numerics (RMSNorm formula, MLA shapes, degenerate-group
routing, MoE manual equivalence), chain forward semantics (hop alignment
via embed hooks + target CE recomputation, metrics contract, loss mask,
step weights), HSM integration (bit-identity when off, schedule metrics
when on), trainer kwargs, and the checkpoint converter round-trip on a
synthetic tiny GLM nextn shard.
"""

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from speculators import (
    SpeculatorModel,
    SpeculatorsConfig,
    VerifierConfig,
)
from speculators.models.glm_mtp import GLMMTPDraftModel, GLMMTPSpeculatorConfig
from speculators.models.glm_mtp.layers import (
    GLMMTPDecoderLayer,
    GLMMTPMLAAttention,
    GLMMTPMLP,
    GLMMTPMoE,
    GLMMTPRMSNorm,
    GLMMTPTopkRouter,
)
from speculators.models.glm_mtp.converter import GLMMTPConverter
from speculators.models.mtp.core import compute_step_weights

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

TINY = dict(
    hidden_size=64,
    num_attention_heads=4,
    q_lora_rank=32,
    kv_lora_rank=16,
    qk_nope_head_dim=8,
    qk_rope_head_dim=0,
    v_head_dim=8,
    rms_norm_eps=1e-5,
    vocab_size=128,
    n_routed_experts=4,
    n_shared_experts=1,
    num_experts_per_tok=2,
    moe_intermediate_size=16,
    routed_scaling_factor=2.5,
    n_group=1,
    topk_group=1,
    norm_topk_prob=True,
)


def tiny_speculators_config(num_steps: int = 3) -> SpeculatorsConfig:
    try:  # upstream layout
        from speculators.proposal_configs import GreedyTokenProposalConfig
    except ImportError:  # team fork layout
        from speculators.proposals.greedy import GreedyTokenProposalConfig

    return SpeculatorsConfig(
        algorithm="glm_mtp",
        proposal_methods=[
            GreedyTokenProposalConfig(speculative_tokens=num_steps)
        ],
        default_proposal_method="greedy",
        verifier=VerifierConfig(
            name_or_path="tiny-glm-test", architectures=["FakeForTest"]
        ),
    )


def tiny_config(num_steps: int = 3) -> GLMMTPSpeculatorConfig:
    return GLMMTPSpeculatorConfig(
        **TINY,
        speculators_config=tiny_speculators_config(num_steps),
        architectures=["GLMMTPDraftModel"],
    )


def tiny_model(num_steps: int = 3, seed: int = 0) -> GLMMTPDraftModel:
    torch.manual_seed(seed)
    model = GLMMTPDraftModel(tiny_config(num_steps))
    model.eval()
    return model


def fake_batch(bsz: int = 2, seq_len: int = 16, seed: int = 1):
    torch.manual_seed(seed)
    input_ids = torch.randint(0, TINY["vocab_size"], (bsz, seq_len))
    hidden = torch.randn(bsz, seq_len, TINY["hidden_size"])
    return input_ids, hidden


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class TestGLMMTPConfig:
    def test_registered_in_registry(self):
        assert "glm_mtp" in SpeculatorModel.registry
        assert SpeculatorModel.registry["glm_mtp"] is GLMMTPDraftModel

    def test_num_speculative_steps(self):
        assert tiny_config(3).num_speculative_steps == 3
        assert tiny_config(5).num_speculative_steps == 5

    def test_num_speculative_steps_requires_proposal_methods(self):
        config = GLMMTPSpeculatorConfig(**TINY)
        with pytest.raises(ValueError, match="num_speculative_steps"):
            _ = config.num_speculative_steps

    def test_model_type(self):
        assert tiny_config().speculators_model_type == "glm_mtp"


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------


class TestGLMMTPLayers:
    def test_rmsnorm_formula(self):
        torch.manual_seed(0)
        norm = GLMMTPRMSNorm(8, eps=1e-6)
        with torch.no_grad():
            norm.weight.copy_(torch.linspace(0.5, 2.0, 8))
        x = torch.randn(2, 5, 8)
        out = norm(x)
        x32 = x.float()
        expected = (
            norm.weight
            * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + 1e-6))
        ).to(x.dtype)
        torch.testing.assert_close(out, expected)

    def test_mla_shapes(self):
        attn = GLMMTPMLAAttention(tiny_config())
        x = torch.randn(2, 7, TINY["hidden_size"])
        out = attn(x)
        assert out.shape == (2, 7, TINY["hidden_size"])

    def test_mla_rejects_rope(self):
        cfg = tiny_config()
        cfg.qk_rope_head_dim = 64
        attn = GLMMTPMLAAttention(cfg)
        with pytest.raises(NotImplementedError, match="RoPE-free"):
            attn(torch.randn(1, 4, TINY["hidden_size"]))

    def test_mla_causality(self):
        """Future tokens must not influence past positions."""
        torch.manual_seed(0)
        attn = GLMMTPMLAAttention(tiny_config())
        attn.eval()
        x = torch.randn(1, 6, TINY["hidden_size"])
        with torch.no_grad():
            full = attn(x)
            masked = x.clone()
            masked[:, 4:] = torch.randn_like(masked[:, 4:]) * 7
            partial = attn(masked)
        torch.testing.assert_close(full[:, :4], partial[:, :4])

    def test_router_degenerate_group(self):
        """With n_group=1 routing reduces to sigmoid+bias top-k."""
        torch.manual_seed(0)
        router = GLMMTPTopkRouter(tiny_config())
        with torch.no_grad():
            router.weight.copy_(torch.randn_like(router.weight))
            router.e_score_correction_bias.copy_(
                torch.randn_like(router.e_score_correction_bias)
            )
        x = torch.randn(5, TINY["hidden_size"])
        logits, topk_weights, topk_indices = router(x)
        scores = torch.sigmoid(logits)
        scores_for_choice = scores + router.e_score_correction_bias
        expected_idx = torch.topk(
            scores_for_choice, k=router.top_k, dim=-1, sorted=False
        )[1]
        assert set(topk_indices[0].tolist()) == set(expected_idx[0].tolist())
        expected_w = scores.gather(1, expected_idx)
        expected_w = expected_w / (expected_w.sum(-1, keepdim=True) + 1e-20)
        expected_w = expected_w * router.routed_scaling_factor
        assert topk_weights.max().item() <= router.routed_scaling_factor + 1e-6
        torch.testing.assert_close(
            topk_weights.sum(-1), torch.full((5,), router.routed_scaling_factor)
        )

    def test_moe_manual_equivalence(self):
        torch.manual_seed(0)
        moe = GLMMTPMoE(tiny_config())
        moe.eval()
        x = torch.randn(1, 6, TINY["hidden_size"])
        with torch.no_grad():
            out = moe(x)
            # manual recomputation
            flat = x.reshape(-1, TINY["hidden_size"])
            _, topk_w, topk_idx = moe.gate(x)
            manual = torch.zeros_like(flat)
            for t in range(flat.shape[0]):
                for j in range(moe.gate.top_k):
                    e = int(topk_idx[t, j])
                    gate = torch.nn.functional.linear(
                        flat[t], moe.experts.gate_up_proj[e, : TINY["moe_intermediate_size"]]
                    )
                    up = torch.nn.functional.linear(
                        flat[t], moe.experts.gate_up_proj[e, TINY["moe_intermediate_size"] :]
                    )
                    h = torch.nn.functional.silu(gate) * up
                    manual[t] += (
                        torch.nn.functional.linear(h, moe.experts.down_proj[e])
                        * topk_w[t, j]
                    )
            manual = manual + moe.shared_experts(x).reshape(-1, TINY["hidden_size"])
        torch.testing.assert_close(
            out.reshape(-1, TINY["hidden_size"]), manual, rtol=1e-4, atol=1e-4
        )

    def test_shared_mlp(self):
        mlp = GLMMTPMLP(16, 32)
        out = mlp(torch.randn(2, 3, 16))
        assert out.shape == (2, 3, 16)

    def test_decoder_layer_shapes(self):
        layer = GLMMTPDecoderLayer(tiny_config())
        out = layer(torch.randn(2, 9, TINY["hidden_size"]))
        assert out.shape == (2, 9, TINY["hidden_size"])


# ---------------------------------------------------------------------------
# Forward: chain semantics
# ---------------------------------------------------------------------------


class TestGLMMTPForward:
    def test_metrics_contract(self):
        model = tiny_model()
        ids, hidden = fake_batch()
        with torch.no_grad():
            _, loss, metrics = model(ids, hidden)
        for k in range(3):
            assert f"loss_step_{k}" in metrics
        assert "loss_sum" in metrics
        assert "loss_total" in metrics
        assert metrics["loss_total"].item() == 1.0
        assert math.isfinite(loss.item())

    def test_logits_list_no_mask(self):
        # Logits are deliberately NOT materialized (checkpointed head+CE;
        # nothing consumes the returned draft tokens for glm_mtp), so the
        # forward returns an empty list on every path.
        model = tiny_model()
        ids, hidden = fake_batch()
        with torch.no_grad():
            logits_list, _, _ = model(ids, hidden)
        assert logits_list == []
        ids1 = ids[:1]
        hidden1 = hidden[:1]
        with torch.no_grad():
            logits_list, _, _ = model(ids1, hidden1)
        assert logits_list == []

    def test_hop_alignment_embeds(self):
        """hop k (1-based) must embed ids[t+k-1] over the trainable window."""
        model = tiny_model()
        seen = []
        handle = model.embed_tokens.register_forward_pre_hook(
            lambda mod, args: seen.append(args[0].clone())
        )
        try:
            ids, hidden = fake_batch(bsz=1, seq_len=12)
            with torch.no_grad():
                model(ids, hidden)
        finally:
            handle.remove()
        L = 12 - 3
        for step in range(3):
            expected = ids[:, step : step + L]
            torch.testing.assert_close(seen[step], expected)

    def test_hop_alignment_targets(self):
        """hop k (1-based) CE must target ids[t+k] on masked rows."""
        model = tiny_model()
        ids, hidden = fake_batch(bsz=1, seq_len=12, seed=3)
        mask = torch.zeros(1, 12, dtype=torch.bool)
        mask[0, 4:9] = True
        head_inputs = []
        handle = model.lm_head.register_forward_pre_hook(
            lambda mod, args: head_inputs.append(args[0].detach().clone())
        )
        try:
            with torch.no_grad():
                _, _, metrics = model(ids, hidden, loss_mask=mask)
        finally:
            handle.remove()
        L = 12 - 3
        sel = torch.nonzero(mask[0]).squeeze(-1)
        for step in range(3):
            # head_inputs[step] = d[0, sel_window] ([n_sel, H]); the selected
            # targets are ids[sel] — the mask aligns with TARGET positions,
            # so every hop's CE targets the same absolute tokens.
            logits = model.lm_head(head_inputs[step])
            tgt = ids[0, sel]
            ce = torch.nn.functional.cross_entropy(
                logits.float(), tgt, reduction="mean"
            )
            torch.testing.assert_close(
                metrics[f"loss_step_{step}"], ce, rtol=1e-5, atol=1e-6
            )

    def test_loss_mask_all_zero(self):
        model = tiny_model()
        ids, hidden = fake_batch()
        mask = torch.zeros_like(ids, dtype=torch.bool)
        with torch.no_grad():
            _, loss, metrics = model(ids, hidden, loss_mask=mask)
        assert loss.item() == 0.0
        for k in range(3):
            assert metrics[f"loss_step_{k}"].item() == 0.0

    def test_loss_mask_selects_rows(self):
        """Masked-mean over selected rows == masked mean over all rows."""
        model = tiny_model()
        ids, hidden = fake_batch(bsz=1, seq_len=12, seed=5)
        mask = torch.zeros(1, 12, dtype=torch.bool)
        mask[0, 3:11] = True
        with torch.no_grad():
            _, _, metrics = model(ids, hidden, loss_mask=mask)
        # reference: full logits path with -100 on unmasked positions
        with torch.no_grad():
            _, loss_full, metrics_full = _masked_mean_reference(
                model, ids, hidden, mask
            )
        torch.testing.assert_close(
            metrics["loss_step_0"], metrics_full["loss_step_0"],
            rtol=1e-4, atol=1e-5,
        )

    def test_step_weights_zero(self):
        model = tiny_model()
        ids, hidden = fake_batch()
        with torch.no_grad():
            _, loss, metrics = model(ids, hidden, step_weights=[1.0, 0.0, 0.0])
        assert metrics["loss_step_1"].item() == 0.0
        assert metrics["loss_step_2"].item() == 0.0
        torch.testing.assert_close(loss.detach(), metrics["loss_step_0"])

    def test_step_weights_length_validation(self):
        model = tiny_model()
        ids, hidden = fake_batch()
        with pytest.raises(ValueError, match="step_weights"):
            model(ids, hidden, step_weights=[1.0, 1.0])

    def test_sequence_too_short(self):
        model = tiny_model()
        ids = torch.randint(0, 128, (1, 1))
        hidden = torch.randn(1, 1, TINY["hidden_size"])
        with pytest.raises(ValueError, match="too short"):
            model(ids, hidden)

    def test_short_sequence_trims_steps(self):
        """S shorter than K degrades to the deepest trainable hop."""
        model = tiny_model()
        ids = torch.randint(0, 128, (1, 2))
        hidden = torch.randn(1, 2, TINY["hidden_size"])
        with torch.no_grad():
            _, loss, metrics = model(ids, hidden)
        assert "loss_step_0" in metrics
        assert "loss_step_1" not in metrics
        assert "loss_step_2" not in metrics

    def test_gradients_flow(self):
        model = tiny_model().train()
        ids, hidden = fake_batch(bsz=1, seq_len=10)
        mask = torch.ones(1, 10, dtype=torch.bool)
        _, loss, _ = model(ids, hidden, loss_mask=mask)
        loss.backward()
        assert model.embed_tokens.weight.grad is not None
        assert model.eh_proj.weight.grad is not None
        assert model.decoder_layer.self_attn.q_b_proj.weight.grad is not None
        assert (
            model.decoder_layer.mlp.experts.gate_up_proj.grad is not None
        )
        assert model.decoder_layer.mlp.gate.weight.grad is not None
        assert model.lm_head.weight.grad is not None

    def test_chain_state_is_post_norm(self):
        """h_prev at hop 2+ must be the previous hop's post-norm output."""
        model = tiny_model()
        ids, hidden = fake_batch(bsz=1, seq_len=10)
        states = []
        orig = model.final_norm.forward

        def spy(x):
            out = orig(x)
            states.append(out.detach().clone())
            return out

        model.final_norm.forward = spy
        try:
            with torch.no_grad():
                model(ids, hidden)
        finally:
            model.final_norm.forward = orig
        # hop-2 input equals hop-1 post-norm output over the same window
        with torch.no_grad():
            fused = torch.cat(
                (model.enorm(model.embed_tokens(ids[:, 1:8])), model.hnorm(states[0])),
                dim=-1,
            )
            x = model.eh_proj(fused)
            x = model.decoder_layer(x)
            expected = model.final_norm(x)
        torch.testing.assert_close(states[1], expected)


def _masked_mean_reference(model, ids, hidden, mask):
    """Full-window reference: apply -100 to unmasked targets."""
    L = ids.shape[1] - 3
    metrics = {}
    h_prev = hidden
    total = 0.0
    with torch.no_grad():
        for step in range(3):
            embeds = model.embed_tokens(ids[:, step : step + L])
            d = model._layer_forward(embeds, h_prev[:, :L])
            targets = ids[:, step + 1 : step + 1 + L]
            logits = model.lm_head(d)
            t = targets.clone()
            step_mask = mask[:, step + 1 : step + 1 + L]
            t[step_mask == 0] = -100
            ce = torch.nn.functional.cross_entropy(
                logits.permute(0, 2, 1).float(), t, ignore_index=-100,
                reduction="sum",
            )
            n = (t != -100).sum().item()
            metrics[f"loss_step_{step}"] = (ce / max(n, 1)).detach()
            h_prev = d
    return None, total, metrics


# ---------------------------------------------------------------------------
# HSM integration
# ---------------------------------------------------------------------------


class TestGLMMTPHSM:
    def test_off_is_bit_identical(self):
        ids, hidden = fake_batch(seed=7)
        model = tiny_model(seed=0)
        with torch.no_grad():
            _, loss_a, _ = model(ids, hidden)
            _, loss_b, _ = model(ids, hidden, hsm=None)
            _, loss_c, _ = model(ids, hidden, hsm=False)
            # a freshly seeded instance is also bit-identical (deterministic init)
            _, loss_d, _ = tiny_model(seed=0)(ids, hidden)
        assert loss_a.item() == loss_b.item() == loss_c.item()
        assert loss_a.item() == loss_d.item()

    def test_on_changes_loss_and_reports_fractions(self):
        ids, hidden = fake_batch(seed=7)
        model = tiny_model(seed=0)
        with torch.no_grad():
            _, loss_vanilla, _ = model(ids, hidden)
            _, loss_hsm, metrics = model(
                ids, hidden, hsm={"schedule": "unif", "p_own": 1.0}
            )
        assert loss_hsm.item() != loss_vanilla.item()
        # unif schedule: hop k P(own) = (k-1)/k -> step1 1/2, step2 2/3.
        # own_frac is the EMPIRICAL Bernoulli frequency over B*L tokens,
        # so compare within sampling tolerance, not exactly.
        assert "hsm_own_frac_step_1" in metrics
        assert "hsm_own_frac_step_2" in metrics
        assert "hsm_own_frac_step_0" not in metrics
        f1 = float(metrics["hsm_own_frac_step_1"])
        f2 = float(metrics["hsm_own_frac_step_2"])
        assert abs(f1 - 0.5) < 0.25
        assert abs(f2 - 2.0 / 3.0) < 0.25
        assert 0.0 <= f1 <= 1.0 and 0.0 <= f2 <= 1.0

    def test_bad_schedule_raises(self):
        ids, hidden = fake_batch(seed=7)
        with pytest.raises(Exception, match="schedule"):
            tiny_model()(ids, hidden, hsm={"schedule": "bogus", "p_own": 1.0})


# ---------------------------------------------------------------------------
# Trainer kwargs
# ---------------------------------------------------------------------------


class TestGLMMTPTrainerKwargs:
    def test_default_step_weights(self):
        train, val = GLMMTPDraftModel.get_trainer_kwargs(
            num_speculative_steps=3, step_weight_beta=0.6
        )
        assert train["step_weights"] == compute_step_weights(beta=0.6, num_steps=3)
        assert val == train

    def test_requires_num_steps(self):
        with pytest.raises(ValueError, match="num_speculative_steps"):
            GLMMTPDraftModel.get_trainer_kwargs()

    def test_hsm_dict(self):
        train, _ = GLMMTPDraftModel.get_trainer_kwargs(
            num_speculative_steps=3, hsm=True, hsm_schedule="esr"
        )
        assert train["hsm"] == {"schedule": "esr", "p_own": 1.0}

    def test_no_hsm_key_when_off(self):
        train, _ = GLMMTPDraftModel.get_trainer_kwargs(num_speculative_steps=3)
        assert "hsm" not in train


# ---------------------------------------------------------------------------
# Converter round-trip on a synthetic tiny checkpoint
# ---------------------------------------------------------------------------


def _build_fake_checkpoint(tmp_path: Path) -> Path:
    cfg = dict(TINY)
    cfg["num_hidden_layers"] = 45
    cfg["num_nextn_predict_layers"] = 1
    config = {
        "architectures": ["Glm5NextForCausalLM"],
        "model_type": "glm5_next_text",
        "text_config": cfg,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))

    p = "model.language_model.layers.45."
    H, V = cfg["hidden_size"], cfg["vocab_size"]
    I, E = cfg["moe_intermediate_size"], cfg["n_routed_experts"]
    tensors = {
        f"{p}enorm.weight": torch.randn(H),
        f"{p}hnorm.weight": torch.randn(H),
        f"{p}eh_proj.weight": torch.randn(H, 2 * H),
        f"{p}embed_tokens.weight": torch.randn(V, H),
        f"{p}input_layernorm.weight": torch.randn(H),
        f"{p}post_attention_layernorm.weight": torch.randn(H),
        f"{p}self_attn.q_a_proj.weight": torch.randn(cfg["q_lora_rank"], H),
        f"{p}self_attn.q_a_layernorm.weight": torch.randn(cfg["q_lora_rank"]),
        f"{p}self_attn.q_b_proj.weight": torch.randn(
            cfg["num_attention_heads"] * cfg["qk_nope_head_dim"], cfg["q_lora_rank"]
        ),
        f"{p}self_attn.kv_a_proj_with_mqa.weight": torch.randn(cfg["kv_lora_rank"], H),
        f"{p}self_attn.kv_a_layernorm.weight": torch.randn(cfg["kv_lora_rank"]),
        f"{p}self_attn.kv_b_proj.weight": torch.randn(
            cfg["num_attention_heads"]
            * (cfg["qk_nope_head_dim"] + cfg["v_head_dim"]),
            cfg["kv_lora_rank"],
        ),
        f"{p}self_attn.o_proj.weight": torch.randn(
            H, cfg["num_attention_heads"] * cfg["v_head_dim"]
        ),
        f"{p}self_attn.indexer.wq_b.weight": torch.randn(4, 4),  # dropped
        f"{p}self_attn.indexer.k_norm.weight": torch.randn(4),  # dropped
        f"{p}mlp.gate.weight": torch.randn(E, H),
        f"{p}mlp.gate.e_score_correction_bias": torch.randn(E).float(),
        f"{p}mlp.shared_experts.gate_proj.weight": torch.randn(I, H),
        f"{p}mlp.shared_experts.up_proj.weight": torch.randn(I, H),
        f"{p}mlp.shared_experts.down_proj.weight": torch.randn(H, I),
        f"{p}shared_head.norm.weight": torch.randn(H),
        f"{p}shared_head.head.weight": torch.randn(V, H),
    }
    for e in range(E):
        tensors[f"{p}mlp.experts.{e}.gate_proj.weight"] = torch.randn(I, H)
        tensors[f"{p}mlp.experts.{e}.up_proj.weight"] = torch.randn(I, H)
        tensors[f"{p}mlp.experts.{e}.down_proj.weight"] = torch.randn(H, I)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    return tmp_path


class TestGLMMTPConverter:
    def test_config_from_verifier(self, tmp_path):
        root = _build_fake_checkpoint(tmp_path)
        config = GLMMTPConverter.config_from_verifier(str(root), 5)
        assert config.hidden_size == TINY["hidden_size"]
        assert config.n_routed_experts == TINY["n_routed_experts"]
        assert config.num_speculative_steps == 5
        assert config.speculators_model_type == "glm_mtp"

    def test_extract_maps_and_stacks(self, tmp_path):
        root = _build_fake_checkpoint(tmp_path)
        state = GLMMTPConverter(str(root)).extract()
        assert "self_attn.indexer.wq_b.weight" not in str(state.keys())
        assert "decoder_layer.self_attn.q_b_proj.weight" in state
        assert "final_norm.weight" in state
        assert "lm_head.weight" in state
        gate_up = state["decoder_layer.mlp.experts.gate_up_proj"]
        down = state["decoder_layer.mlp.experts.down_proj"]
        assert gate_up.shape == (
            TINY["n_routed_experts"],
            2 * TINY["moe_intermediate_size"],
            TINY["hidden_size"],
        )
        assert down.shape == (
            TINY["n_routed_experts"],
            TINY["hidden_size"],
            TINY["moe_intermediate_size"],
        )

    def test_extract_incomplete_raises(self, tmp_path):
        root = _build_fake_checkpoint(tmp_path)
        import safetensors.torch as st

        tensors = st.load_file(str(root / "model.safetensors"))
        del tensors["model.language_model.layers.45.eh_proj.weight"]
        st.save_file(tensors, str(root / "model.safetensors"))
        with pytest.raises(ValueError, match="incomplete"):
            GLMMTPConverter(str(root)).extract()

    def test_no_mtp_raises(self, tmp_path):
        root = _build_fake_checkpoint(tmp_path)
        import safetensors.torch as st

        tensors = st.load_file(str(root / "model.safetensors"))
        tensors = {
            k: v
            for k, v in tensors.items()
            if not k.startswith("model.language_model.layers.45.")
        }
        st.save_file(tensors, str(root / "model.safetensors"))
        with pytest.raises(ValueError, match="No MTP tensors"):
            GLMMTPConverter(str(root)).extract()

    def test_round_trip_strict_load(self, tmp_path):
        root = _build_fake_checkpoint(tmp_path)
        state = GLMMTPConverter(str(root)).extract()
        model = GLMMTPDraftModel(GLMMTPConverter.config_from_verifier(str(root), 3))
        model.load_state_dict(state, strict=True)
        # spot-check value fidelity through the mapping
        st = __import__(
            "safetensors.torch", fromlist=["load_file"]
        ).load_file(str(root / "model.safetensors"))
        torch.testing.assert_close(
            model.eh_proj.weight,
            st["model.language_model.layers.45.eh_proj.weight"],
        )
        torch.testing.assert_close(
            model.decoder_layer.mlp.experts.down_proj[2],
            st["model.language_model.layers.45.mlp.experts.2.down_proj.weight"],
        )
        torch.testing.assert_close(
            model.lm_head.weight,
            st["model.language_model.layers.45.shared_head.head.weight"],
        )

    def test_from_training_args(self, tmp_path):
        root = _build_fake_checkpoint(tmp_path)
        model = GLMMTPDraftModel.from_training_args(
            None,
            verifier_name_or_path=str(root),
            num_speculative_steps=3,
        )
        ids, hidden = fake_batch(bsz=1, seq_len=12)
        with torch.no_grad():
            _, loss, _ = model(ids, hidden)
        assert math.isfinite(loss.item())
