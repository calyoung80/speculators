"""GLM native-MTP layer components (training port).

Mirrors the GLM-5.3 ``layers.{num_hidden_layers}`` nextn module as served by
vllm-ascend's ``glm5next/mtp.py`` and trained by the megatron v10 stack:
MLA attention (``qk_rope_head_dim=0`` — the MTP head carries no RoPE) and a
full MoE FFN (sigmoid + noaux_tc routing). The DSA sparse-attention indexer
is deliberately NOT ported: training runs dense attention over the full
window (the proven v10 recipe — every existing GLM MTP checkpoint was
trained this way and served with the indexer), so indexer weights are
ignored during training and left untouched in the checkpoint.

Norm convention: T5-style ``weight * x_norm`` computed in fp32 (matches
transformers' ``GlmMoeDsaRMSNorm`` and mcore's GLM RMSNorm).
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from transformers.modeling_layers import GradientCheckpointingLayer

__all__ = [
    "GLMMTPRMSNorm",
    "GLMMTPMLAAttention",
    "GLMMTPMLP",
    "GLMMTPTopkRouter",
    "GLMMTPExperts",
    "GLMMTPMoE",
    "GLMMTPDecoderLayer",
]


class GLMMTPRMSNorm(nn.Module):
    """T5-style RMSNorm: ``weight * x / rms(x)``, fp32 internal math."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class GLMMTPMLAAttention(GradientCheckpointingLayer):
    """Dense MLA attention (no RoPE, no DSA indexer).

    Projection layout matches the checkpoint exactly:
    ``q_a_proj`` H->q_lora, ``q_a_layernorm``, ``q_b_proj`` q_lora->H*nope,
    ``kv_a_proj_with_mqa`` H->kv_lora (rope part is 0 for the MTP layer),
    ``kv_a_layernorm``, ``kv_b_proj`` kv_lora->H*(nope+v), ``o_proj``.

    Inherits GradientCheckpointingLayer so the trainer's
    ``--gradient-checkpointing`` checkpoints this module's own forward via
    ``super().__call__``: keeping the checkpoint boundary and the FSDP unit
    on the same module (this module is wrapped as its own unit; see
    GLMMTPDraftModel.layers) is what lets the backward recompute re-arm
    the unit's unshard hooks instead of hitting "mixed torch.Tensor and
    DTensor".
    """

    def __init__(self, config) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.scaling = self.qk_head_dim**-0.5
        hidden = config.hidden_size

        self.q_a_proj = nn.Linear(hidden, self.q_lora_rank, bias=False)
        self.q_a_layernorm = GLMMTPRMSNorm(self.q_lora_rank, config.rms_norm_eps)
        self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(hidden, self.kv_lora_rank + self.qk_rope_head_dim, bias=False)
        self.kv_a_layernorm = GLMMTPRMSNorm(self.kv_lora_rank, config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.qk_rope_head_dim != 0:
            raise NotImplementedError(
                "GLM MTP attention is RoPE-free (qk_rope_head_dim=0 in every "
                f"shipped checkpoint); got qk_rope_head_dim={self.qk_rope_head_dim}."
            )
        bsz, seq_len, _ = hidden_states.shape
        q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        query_states = (
            self.q_b_proj(q_resid)
            .view(bsz, seq_len, self.num_heads, self.qk_head_dim)
            .transpose(1, 2)
        )

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        k_pass, _ = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_states = self.kv_b_proj(self.kv_a_layernorm(k_pass)).view(
            bsz, seq_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        )
        key_states, value_states = torch.split(
            kv_states, [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        # Long windows: flash-style streaming causal SDPA (ported from v10's
        # code_128k_fix sequence_parallel._StreamingSDPAFn): Q-chunk x
        # KV-chunk online softmax, explicit autograd boundary -- the
        # [H,S,S] scores are never materialized. Short windows use plain
        # SDPA (top-left is_causal == true causal there).
        from .streaming_attn import streaming_causal_attention

        try:
            from speculators.train.distributed import get_sp_size

            sp = get_sp_size()
        except Exception:
            sp = 1
        if sp > 1:
            # Ulysses: [B,H,S_local,D] -> [B,H/sp,S_full,D] for attention,
            # then back. Inside the scattered view the sequence is FULL, so
            # causal semantics are unchanged (and NPU top-left is_causal is
            # exact when q_len == kv_len).
            from speculators.train.sequence_parallel import (
                maybe_replicate_kv_heads,
                ulysses_gather,
                ulysses_scatter,
            )

            key_states, value_states = maybe_replicate_kv_heads(
                key_states, value_states, sp
            )
            q_s = ulysses_scatter(query_states)
            k_s = ulysses_scatter(key_states)
            v_s = ulysses_scatter(value_states)
            out = streaming_causal_attention(
                q_s, k_s, v_s, self.scaling, q_s.shape[2]
            )
            attn_output = ulysses_gather(out)
        else:
            attn_output = streaming_causal_attention(
                query_states, key_states, value_states, self.scaling, seq_len
            )
        attn_output = attn_output.transpose(1, 2).reshape(bsz, seq_len, self.num_heads * self.v_head_dim)
        return self.o_proj(attn_output)


class GLMMTPMLP(nn.Module):
    """SwiGLU MLP (shared experts / dense FFN)."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class GLMMTPTopkRouter(nn.Module):
    """Sigmoid + noaux_tc routing (DeepSeek-V3 style).

    With ``n_group=1, topk_group=1`` (the GLM-5.3 config) the group logic
    degenerates to plain top-k over ``sigmoid(logits) + e_score_correction_bias``.
    The general form is kept to mirror the checkpoint numerics exactly.
    """

    def __init__(self, config) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))
        self.routed_scaling_factor = config.routed_scaling_factor
        self.num_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.register_buffer(
            "e_score_correction_bias", torch.zeros(self.num_experts, dtype=torch.float32)
        )

    def forward(self, hidden_states: torch.Tensor):
        hidden_states = hidden_states.view(-1, self.hidden_dim)
        router_logits = F.linear(
            hidden_states.type(torch.float32), self.weight.type(torch.float32)
        )
        scores = router_logits.sigmoid()
        scores_for_choice = scores + self.e_score_correction_bias
        group_scores = (
            scores_for_choice.view(-1, self.num_group, self.num_experts // self.num_group)
            .topk(2, dim=-1)[0]
            .sum(dim=-1)
        )
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, self.num_group, self.num_experts // self.num_group)
            .reshape(-1, self.num_experts)
        )
        scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
        topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights /= denominator
        topk_weights = topk_weights * self.routed_scaling_factor
        return router_logits, topk_weights, topk_indices


class GLMMTPExperts(nn.Module):
    """Routed experts as stacked 3D tensors (HF glm_moe_dsa layout).

    Unlike HF (which relies on the checkpoint loader filling every
    parameter), the buffers are explicitly initialized so freshly built
    models are deterministic and finite; ``load_state_dict`` overwrites
    them when warm-starting.
    """

    def __init__(self, config) -> None:
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim)
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
        )
        self.act_fn = nn.SiLU()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # small-scaled init: the stacked-GEMM layout has fan_in = hidden_dim
        for param in (self.gate_up_proj, self.down_proj):
            nn.init.normal_(param, mean=0.0, std=0.02)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate, up = F.linear(current_state, self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = F.linear(current_hidden_states, self.down_proj[expert_idx])
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )
        return final_hidden_states


class GLMMTPMoE(GradientCheckpointingLayer):
    """Routed experts + shared expert (no outer residual — the decoder layer adds it).

    Same GradientCheckpointingLayer reasoning as GLMMTPMLAAttention: this
    module is its own FSDP unit and its own checkpoint boundary.
    """

    def __init__(self, config) -> None:
        super().__init__()
        self.experts = GLMMTPExperts(config)
        self.gate = GLMMTPTopkRouter(config)
        self.shared_experts = GLMMTPMLP(
            config.hidden_size, config.moe_intermediate_size * config.n_shared_experts
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        _, topk_weights, topk_indices = self.gate(hidden_states)
        flat = hidden_states.view(-1, hidden_states.shape[-1])
        routed = self.experts(flat, topk_indices, topk_weights).view(*orig_shape)
        return routed + self.shared_experts(hidden_states)


class GLMMTPDecoderLayer(nn.Module):
    """One GLM MTP transformer block: LN -> MLA -> +res -> LN -> MoE -> +res.

    Deliberately a plain nn.Module: it is neither FSDP-wrapped nor
    checkpointed itself (only its self_attn/mlp children are, each matching
    its own FSDP unit). Inheriting GradientCheckpointingLayer here as well
    would nest a second checkpoint around the children's -- HF's
    ``_set_gradient_checkpointing`` flips the flag on every module that
    carries it, and a checkpoint-inside-checkpoint recompute corrupts the
    FSDP unshard ordering, raising "mixed torch.Tensor and DTensor".
    """

    def __init__(self, config) -> None:
        super().__init__()
        self.self_attn = GLMMTPMLAAttention(config)
        self.mlp = GLMMTPMoE(config)
        self.input_layernorm = GLMMTPRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = GLMMTPRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states
