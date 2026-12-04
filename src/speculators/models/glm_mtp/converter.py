"""Weight extraction for the GLM native-MTP draft model.

Extracts the ``model.language_model.layers.{num_hidden_layers}.*`` nextn
tensors from a GLM-5.3(-Flash) checkpoint (the MTP module is stored
un-quantized BF16 even in w8a8 checkpoints) and remaps them onto
:class:`~speculators.models.glm_mtp.GLMMTPDraftModel` parameter names.

Mapping (checkpoint key -> model parameter):

- ``enorm.weight`` / ``hnorm.weight``                     -> same
- ``eh_proj.weight``                                     -> same
- ``embed_tokens.weight``                                -> same
- ``input_layernorm.weight``                             -> ``decoder_layer.*``
- ``post_attention_layernorm.weight``                    -> ``decoder_layer.*``
- ``self_attn.{q_a_proj,q_b_proj,kv_a_proj_with_mqa,
   kv_b_proj,o_proj}.weight`` + layernorms               -> ``decoder_layer.self_attn.*``
- ``mlp.gate.weight`` / ``mlp.gate.e_score_correction_bias`` -> ``decoder_layer.mlp.gate.*``
- ``mlp.shared_experts.{gate,up,down}_proj.weight``      -> ``decoder_layer.mlp.shared_experts.*``
- ``mlp.experts.{i}.{gate,up,down}_proj.weight``         -> stacked 3D
  ``decoder_layer.mlp.experts.gate_up_proj[i]`` / ``down_proj[i]``
- ``shared_head.norm.weight``                            -> ``final_norm.weight``
- ``shared_head.head.weight``                            -> ``lm_head.weight``

DSA-indexer tensors (``self_attn.indexer.*``) are intentionally dropped:
training runs dense attention (the v10 recipe); the indexer weights stay
untouched in the serving checkpoint.
"""

import json
import logging
import re
from pathlib import Path

import torch
from safetensors import safe_open

from speculators import SpeculatorsConfig, VerifierConfig

try:  # upstream layout
    from speculators.proposal_configs import GreedyTokenProposalConfig
except ImportError:  # team fork layout
    from speculators.proposals.greedy import GreedyTokenProposalConfig

from speculators.models.glm_mtp.config import GLMMTPSpeculatorConfig

logger = logging.getLogger(__name__)

__all__ = ["GLMMTPConverter"]

_LAYER_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.(.*)$"
)
_EXPERT_RE = re.compile(r"^mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")


def _read_text_config(verifier_name_or_path: str | Path) -> dict:
    """Read config.json directly (GLM's glm5_next_text is not in AutoConfig's
    registry; json keeps the converter free of remote-code loading)."""
    path = Path(verifier_name_or_path)
    data = json.loads((path / "config.json").read_text())
    text = data.get("text_config", data)
    return text


class GLMMTPConverter:
    """Extract GLM MTP (nextn) weights from a verifier checkpoint."""

    def __init__(self, verifier_name_or_path: str) -> None:
        self.verifier_name_or_path = verifier_name_or_path
        self._files = self._resolve_shard_files(Path(verifier_name_or_path))

    @staticmethod
    def _resolve_shard_files(root: Path) -> list[Path]:
        idx = root / "model.safetensors.index.json"
        if idx.exists():
            index = json.loads(idx.read_text())
            shards = sorted(set(index["weight_map"].values()))
            return [root / s for s in shards]
        single = root / "model.safetensors"
        if single.exists():
            return [single]
        # MindIE-style exports (e.g. w8a8): quant_model_weights-00001-of-00084
        # with no index.json -- glob every shard; safe_open reads only the
        # keys we ask for.
        shards = sorted(root.glob("*.safetensors"))
        if shards:
            return shards
        raise FileNotFoundError(
            f"No safetensors index or file under {root}"
        )

    @classmethod
    def config_from_verifier(
        cls,
        verifier_name_or_path: str,
        num_speculative_steps: int = 5,
    ) -> GLMMTPSpeculatorConfig:
        """Build the draft config from the verifier's config.json."""
        text = _read_text_config(verifier_name_or_path)
        return GLMMTPSpeculatorConfig(
            hidden_size=int(text["hidden_size"]),
            num_attention_heads=int(text["num_attention_heads"]),
            q_lora_rank=int(text["q_lora_rank"]),
            kv_lora_rank=int(text["kv_lora_rank"]),
            qk_nope_head_dim=int(text["qk_nope_head_dim"]),
            qk_rope_head_dim=int(text.get("qk_rope_head_dim", 0) or 0),
            v_head_dim=int(text["v_head_dim"]),
            rms_norm_eps=float(text.get("rms_norm_eps", 1e-5)),
            vocab_size=int(text["vocab_size"]),
            n_routed_experts=int(text["n_routed_experts"]),
            n_shared_experts=int(text["n_shared_experts"]),
            num_experts_per_tok=int(text["num_experts_per_tok"]),
            moe_intermediate_size=int(text["moe_intermediate_size"]),
            routed_scaling_factor=float(text.get("routed_scaling_factor", 2.5)),
            n_group=int(text.get("n_group", 1) or 1),
            topk_group=int(text.get("topk_group", 1) or 1),
            norm_topk_prob=bool(text.get("norm_topk_prob", True)),
            num_nextn_predict_layers=int(
                text.get("num_nextn_predict_layers", 1) or 1
            ),
            speculators_config=SpeculatorsConfig(
                algorithm="glm_mtp",
                proposal_methods=[
                    GreedyTokenProposalConfig(
                        speculative_tokens=num_speculative_steps
                    )
                ],
                default_proposal_method="greedy",
                verifier=VerifierConfig.from_pretrained(verifier_name_or_path),
            ),
            architectures=["GLMMTPDraftModel"],
        )

    def extract(self) -> dict[str, torch.Tensor]:
        """Load the nextn tensors, remapped onto GLMMTPDraftModel names."""
        text = _read_text_config(self.verifier_name_or_path)
        layer_idx = int(text["num_hidden_layers"])
        prefix = f"model.language_model.layers.{layer_idx}."

        raw: dict[str, torch.Tensor] = {}
        for shard in self._files:
            # safe_open: reads only the shard header + the keys we request,
            # so scanning all 84 MindIE shards costs nothing on misses.
            with safe_open(str(shard), framework="pt") as f:
                for key in f.keys():
                    if key.startswith(prefix):
                        raw[key[len(prefix) :]] = f.get_tensor(key)

        if not raw:
            raise ValueError(
                f"No MTP tensors under {prefix}* in "
                f"{self.verifier_name_or_path}"
            )

        state: dict[str, torch.Tensor] = {}
        experts_gate_up: dict[int, dict[str, torch.Tensor]] = {}
        experts_down: dict[int, torch.Tensor] = {}
        dropped: list[str] = []

        for key, value in raw.items():
            match = _EXPERT_RE.match(key)
            if match is not None:
                idx, part = int(match.group(1)), match.group(2)
                if part in ("gate", "up"):
                    experts_gate_up.setdefault(idx, {})[part] = value
                else:
                    experts_down[idx] = value
                continue
            if key.startswith("self_attn.indexer."):
                dropped.append(key)
                continue
            new_key = self._map_key(key)
            if new_key is None:
                dropped.append(key)
                continue
            state[new_key] = value

        if experts_gate_up or experts_down:
            n_experts = max(experts_down) + 1
            inter = experts_down[0].shape[1]
            hidden = experts_down[0].shape[0]
            gate_up = torch.empty(n_experts, 2 * inter, hidden, dtype=experts_down[0].dtype)
            down = torch.empty(n_experts, hidden, inter, dtype=experts_down[0].dtype)
            for idx in range(n_experts):
                gate_up[idx, :inter] = experts_gate_up[idx]["gate"]
                gate_up[idx, inter:] = experts_gate_up[idx]["up"]
                down[idx] = experts_down[idx]
            state["decoder_layer.mlp.experts.gate_up_proj"] = gate_up
            state["decoder_layer.mlp.experts.down_proj"] = down

        if dropped:
            logger.info(
                "GLM MTP extraction dropped %d non-trainable tensors "
                "(DSA indexer / unknown): %s%s",
                len(dropped),
                ", ".join(sorted(dropped)[:4]),
                ", ..." if len(dropped) > 4 else "",
            )
        missing = self._expected_keys() - set(state)
        if missing:
            raise ValueError(
                f"MTP checkpoint incomplete: missing {sorted(missing)}"
            )
        return state

    @staticmethod
    def _map_key(key: str) -> str | None:
        if key in ("enorm.weight", "hnorm.weight", "eh_proj.weight", "embed_tokens.weight"):
            return key
        if key == "shared_head.norm.weight":
            return "final_norm.weight"
        if key == "shared_head.head.weight":
            return "lm_head.weight"
        if key.startswith(("input_layernorm.", "post_attention_layernorm.")):
            return f"decoder_layer.{key}"
        if key.startswith("self_attn."):
            sub = key[len("self_attn.") :]
            return f"decoder_layer.self_attn.{sub}"
        if key.startswith("mlp.gate."):
            return f"decoder_layer.{key}"
        if key.startswith("mlp.shared_experts."):
            return f"decoder_layer.mlp.{key[len('mlp.') :]}"
        if key.startswith("mlp.experts."):
            return None  # handled via stacking
        return None

    def _expected_keys(self) -> set[str]:
        return {
            "embed_tokens.weight",
            "enorm.weight",
            "hnorm.weight",
            "eh_proj.weight",
            "decoder_layer.input_layernorm.weight",
            "decoder_layer.post_attention_layernorm.weight",
            "decoder_layer.self_attn.q_a_proj.weight",
            "decoder_layer.self_attn.q_a_layernorm.weight",
            "decoder_layer.self_attn.q_b_proj.weight",
            "decoder_layer.self_attn.kv_a_proj_with_mqa.weight",
            "decoder_layer.self_attn.kv_a_layernorm.weight",
            "decoder_layer.self_attn.kv_b_proj.weight",
            "decoder_layer.self_attn.o_proj.weight",
            "decoder_layer.mlp.gate.weight",
            "decoder_layer.mlp.gate.e_score_correction_bias",
            "decoder_layer.mlp.shared_experts.gate_proj.weight",
            "decoder_layer.mlp.shared_experts.up_proj.weight",
            "decoder_layer.mlp.shared_experts.down_proj.weight",
            "decoder_layer.mlp.experts.gate_up_proj",
            "decoder_layer.mlp.experts.down_proj",
            "final_norm.weight",
            "lm_head.weight",
        }
