"""Configuration for the GLM native-MTP speculator model."""

from typing import Literal

from pydantic import Field

from speculators import SpeculatorModelConfig

__all__ = ["GLMMTPSpeculatorConfig"]


@SpeculatorModelConfig.register("glm_mtp")
class GLMMTPSpeculatorConfig(SpeculatorModelConfig):
    """GLM-5.3 native MTP (nextn) draft head.

    Architecture: one full GLM decoder layer (MLA attention without RoPE +
    sigmoid/noaux-tc MoE) behind an ``eh_proj`` that fuses
    ``[enorm(embed); hnorm(hidden)]``, with its own ``embed_tokens`` and
    ``shared_head`` (norm + lm head). All dims mirror the verifier's
    ``layers.{num_hidden_layers}`` nextn module; see
    ``speculators.models.glm_mtp.layers`` for the exact forward.

    The draft is trained teacher-forced over ``num_speculative_steps`` hops,
    chaining its own post-final-norm output (the same state the vLLM proposer
    recycles between draft steps).
    """

    speculators_model_type: Literal["glm_mtp"] = "glm_mtp"
    architectures: list[str] = Field(
        default_factory=lambda: ["GLMMTPDraftModel"],
        description="Model architectures that can load these weights",
    )

    hidden_size: int = Field(default=4096, description="Verifier hidden size.")
    num_attention_heads: int = Field(default=64, description="MLA head count.")
    q_lora_rank: int = Field(default=1536, description="MLA query lora rank.")
    kv_lora_rank: int = Field(default=512, description="MLA kv lora rank.")
    qk_nope_head_dim: int = Field(default=256, description="MLA nope head dim.")
    qk_rope_head_dim: int = Field(
        default=0,
        description="MLA rope head dim (0 in every shipped GLM MTP head: RoPE-free).",
    )
    v_head_dim: int = Field(default=256, description="MLA value head dim.")
    rms_norm_eps: float = Field(default=1e-5, description="RMSNorm epsilon.")
    vocab_size: int = Field(default=154880, description="Draft vocabulary size.")

    n_routed_experts: int = Field(default=288, description="Routed expert count.")
    n_shared_experts: int = Field(default=1, description="Shared expert count.")
    num_experts_per_tok: int = Field(default=8, description="Experts activated per token.")
    moe_intermediate_size: int = Field(default=2048, description="Expert FFN width.")
    routed_scaling_factor: float = Field(default=2.5, description="Routing scale.")
    n_group: int = Field(default=1, description="Routing group count.")
    topk_group: int = Field(default=1, description="Selected routing groups.")
    norm_topk_prob: bool = Field(default=True, description="Normalize top-k weights.")
    num_nextn_predict_layers: int = Field(
        default=1,
        description="Number of MTP heads in the checkpoint (vLLM reads this; only 1 shipped).",
    )

    @property
    def transformer_layer_config(self) -> "GLMMTPSpeculatorConfig":
        """Community-main code reads config.transformer_layer_config
        (HF-style). GLM MTP keeps all fields on this pydantic config,
        so resolve to self. Not serialized (pydantic property)."""
        return self

    @property
    def draft_vocab_size(self) -> int:
        return self.vocab_size

    @property
    def num_speculative_steps(self) -> int:
        if (
            self.speculators_config is None
            or not self.speculators_config.proposal_methods
        ):
            raise ValueError(
                "Cannot determine num_speculative_steps: "
                "speculators_config is missing or has no proposal_methods. "
                "Provide a SpeculatorsConfig with at least one proposal method."
            )
        return self.speculators_config.proposal_methods[0].speculative_tokens  # type: ignore[union-attr,attr-defined]
