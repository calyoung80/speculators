"""Helpers for released deploy-format DFlash-family draft checkpoints.

Released draft directories use a flat vLLM deploy ``config.json`` with an
additional ``dflash_config`` or ``dspark_config`` section and no
``speculators_config``.  This module parses that layout into a normalised
description that the loader and tests can consume without duplicating the
merge rules.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

__all__ = ["read_released_draft_config"]

# Layer-index prefix of the draft decoder ("layers.0.", "layers.12.", ...).
_LAYER_KEY_RE = re.compile(r"^layers\.(\d+)\.")


def read_released_draft_config(released_dir: str | Path) -> dict[str, Any]:
    """Parse and normalise a released deploy-format ``config.json``.

    The released files duplicate some keys across the top level, the
    ``dflash_config`` section and (DSpark) the ``dspark_config`` section; the
    top level wins, then ``dflash_config``, then ``dspark_config``.  The
    returned dict is flat and architecture-neutral so callers never have to
    re-implement the merge order.
    """
    path = Path(released_dir)
    config_path = path / "config.json"
    if not config_path.is_file():
        raise ValueError(
            f"--from-released: '{path}' has no config.json; a released "
            "deploy-format checkpoint directory is required (flat qwen3-style "
            "config.json + model.safetensors)"
        )
    top = json.loads(config_path.read_text())
    if not isinstance(top, dict):
        raise ValueError(
            f"--from-released: '{config_path}' does not contain a JSON object"
        )
    dflash_cfg = top.get("dflash_config") or {}
    dspark_cfg = top.get("dspark_config") or {}
    if not isinstance(dflash_cfg, dict) or not isinstance(dspark_cfg, dict):
        raise ValueError(
            f"--from-released: 'dflash_config'/'dspark_config' in "
            f"'{config_path}' must be JSON objects"
        )
    merged: dict[str, Any] = {**dspark_cfg, **dflash_cfg, **top}

    required = (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "target_layer_ids",
    )
    missing = [key for key in required if key not in merged]
    if missing:
        raise ValueError(
            f"--from-released: '{config_path}' is missing required draft "
            f"dimensions: {missing}"
        )

    target_layer_ids = merged["target_layer_ids"]
    if not isinstance(target_layer_ids, list) or not target_layer_ids:
        raise ValueError(
            "--from-released: released 'target_layer_ids' must be a non-empty "
            "list of auxiliary hidden-state layer ids"
        )

    return {
        # Decoder dimensions.
        "vocab_size": int(merged["vocab_size"]),
        "hidden_size": int(merged["hidden_size"]),
        "intermediate_size": int(merged["intermediate_size"]),
        "num_hidden_layers": int(merged["num_hidden_layers"]),
        "num_attention_heads": int(merged["num_attention_heads"]),
        "num_key_value_heads": int(merged["num_key_value_heads"]),
        "head_dim": merged.get("head_dim"),
        "hidden_act": merged.get("hidden_act", "silu"),
        "max_position_embeddings": merged.get("max_position_embeddings", 4096),
        "initializer_range": merged.get("initializer_range", 0.02),
        "rms_norm_eps": merged.get("rms_norm_eps", 1e-5),
        "sliding_window": merged.get("sliding_window", 2048),
        "layer_types": list(merged.get("layer_types") or []),
        "rope_theta": merged.get("rope_theta", 10000.0),
        "rope_parameters": merged.get("rope_parameters"),
        "is_causal": merged.get("is_causal", True),
        # Speculator-level fields (dflash_config / dspark_config / top level).
        "draft_vocab_size": int(merged.get("draft_vocab_size", merged["vocab_size"])),
        "block_size": int(merged.get("block_size", 8)),
        "mask_token_id": merged.get("mask_token_id"),
        "target_layer_ids": [int(i) for i in target_layer_ids],
        # DSpark extras.
        "markov_rank": int(merged.get("markov_rank", 256)),
        "markov_head_type": merged.get("markov_head_type", "vanilla"),
        "enable_confidence_head": bool(merged.get("enable_confidence_head", True)),
        "confidence_head_with_markov": bool(
            merged.get("confidence_head_with_markov", True)
        ),
        # DFlash2 extras.
        "conv_kernel_size": int(merged.get("conv_kernel_size", 2)),
        "conv_group_size": int(merged.get("conv_group_size", 16)),
        "selector_rank": int(merged.get("selector_rank", 256)),
        "selector_top_k": int(merged.get("selector_top_k", 16)),
    }


def _released_shard_paths(released_dir: Path) -> list[Path]:
    """Weight files of a released checkpoint (sharded via index, or single)."""
    index_path = released_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        return sorted({released_dir / name for name in set(weight_map.values())})
    single = released_dir / "model.safetensors"
    if single.is_file():
        return [single]
    raise ValueError(
        f"--from-released: no model.safetensors (or shard index) under '{released_dir}'"
    )


def _shard_key_shape(handle: Any, key: str) -> tuple[int, ...]:
    """Shape of ``key`` inside an open safetensors shard, without loading it."""
    try:
        return tuple(handle.get_slice(key).get_shape())
    except Exception:  # noqa: BLE001 - older safetensors without slice access
        return tuple(handle.get_tensor(key).shape)


def _load_released_tensors(
    model: torch.nn.Module,
    shards: list[Path],
    built_layers: int,
) -> tuple[dict[str, torch.Tensor], list[str], list[str], list[str], int]:
    """Load released tensors by exact name and shape.

    Returns ``(usable, unknown, layer_reduction, shape_skipped, total)`` where
    ``unknown`` are released keys the model does not define at all (always an
    error), ``layer_reduction`` are keys of draft layers beyond ``built_layers``
    (legitimate for a reduced-layer smoke profile), and ``shape_skipped`` are
    keys that exist on both sides with different shapes.
    """
    own = model.state_dict()
    usable: dict[str, torch.Tensor] = {}
    unknown: list[str] = []
    layer_reduction: list[str] = []
    shape_skipped: list[str] = []
    total = 0
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for key in handle.keys():  # noqa: SIM118
                total += 1
                own_tensor = own.get(key)
                if own_tensor is None:
                    match = _LAYER_KEY_RE.match(key)
                    if match and int(match.group(1)) >= built_layers:
                        layer_reduction.append(key)
                    else:
                        unknown.append(key)
                    continue
                if tuple(own_tensor.shape) != _shard_key_shape(handle, key):
                    shape_skipped.append(key)
                    continue
                usable[key] = handle.get_tensor(key)

    result = model.load_state_dict(usable, strict=False)
    if result.unexpected_keys:  # pragma: no cover - filtered by construction
        raise RuntimeError(
            "internal: shape-filtered released load produced unexpected keys "
            f"{result.unexpected_keys[:5]}"
        )
    return usable, unknown, layer_reduction, shape_skipped, total


def _nonfinite_tensors(
    model: torch.nn.Module,
) -> list[tuple[str, torch.Tensor]]:
    """Floating-point parameters/buffers that still hold non-finite values."""
    nonfinite: list[tuple[str, torch.Tensor]] = []
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            nonfinite.append((name, tensor))
    return nonfinite
