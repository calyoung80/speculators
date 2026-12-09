"""Tests for the released-checkpoint model builder and CLI wiring."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from safetensors.torch import save_file

from speculators.train import cli
from speculators.train.config import TrainConfig
from speculators.train.released_draft import (
    _build_decoder_config,
    build_draft_from_released,
)


def _desc(**overrides):
    desc = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 16,
        "hidden_act": "silu",
        "max_position_embeddings": 4096,
        "initializer_range": 0.02,
        "rms_norm_eps": 1e-5,
        "sliding_window": 2048,
        "layer_types": ["sliding_attention"],
        "rope_theta": 10000.0,
        "rope_parameters": None,
        "is_causal": True,
        "draft_vocab_size": 128,
        "block_size": 8,
        "mask_token_id": 7,
        "target_layer_ids": [1, 3],
        "markov_rank": 256,
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
    }
    desc.update(overrides)
    return desc


def test_decoder_config_uses_released_layers_and_attention(monkeypatch):
    cfg = _build_decoder_config(_desc(), num_layers=1, draft_attn_impl="eager")

    assert cfg.num_hidden_layers == 1
    assert cfg.layer_types == ["sliding_attention"]
    assert cfg.sliding_window == 2048
    assert cfg._attn_implementation == "eager"


def test_decoder_config_rejects_too_few_layer_types():
    with pytest.raises(ValueError, match="layer_types has 1 entries"):
        _build_decoder_config(_desc(), num_layers=2, draft_attn_impl=None)


def test_builder_rejects_unsupported_speculator_type():
    with pytest.raises(ValueError, match="supports speculator types"):
        build_draft_from_released(
            speculator_type="eagle3", released_dir=Path("/does/not/matter")
        )


def test_builder_rejects_unknown_init_policy():
    with pytest.raises(ValueError, match="init_unloaded must be"):
        build_draft_from_released(
            speculator_type="dspark",
            released_dir=Path("/does/not/matter"),
            init_unloaded="typo",  # type: ignore[arg-type]
        )


def test_builder_rejects_more_layers_than_released(monkeypatch):
    monkeypatch.setattr(
        "speculators.train.released_draft.read_released_draft_config",
        lambda _: _desc(),
    )
    monkeypatch.setattr(
        "speculators.train.released_draft._released_shard_paths",
        lambda _: [Path("model.safetensors")],
    )

    with pytest.raises(ValueError, match="exceeds the released"):
        build_draft_from_released(
            speculator_type="dspark", released_dir=Path("release"), num_layers=3
        )


def test_builder_rejects_pruned_dflash2_vocab(monkeypatch):
    monkeypatch.setattr(
        "speculators.train.released_draft.read_released_draft_config",
        lambda _: _desc(),
    )
    monkeypatch.setattr(
        "speculators.train.released_draft._released_shard_paths",
        lambda _: [Path("model.safetensors")],
    )

    with pytest.raises(ValueError, match="DFlash2 requires the full verifier"):
        build_draft_from_released(
            speculator_type="dflash2",
            released_dir=Path("release"),
            draft_vocab_size=64,
        )


def test_cli_routes_from_released(monkeypatch):
    fake_model = SimpleNamespace(config=SimpleNamespace(draft_vocab_size=128))
    calls = {}

    def fake_build(**kwargs):
        calls.update(kwargs)
        return fake_model, object()

    monkeypatch.setattr(cli, "build_draft_from_released", fake_build)
    args = SimpleNamespace(
        from_released="release",
        speculator_type="dspark",
        verifier_name_or_path="verifier",
        target_layer_ids=[1, 3],
        draft_attn_impl="eager",
        trust_remote_code=True,
        draft_vocab_size=None,
        num_layers=None,
    )

    assert cli.build_draft_model(args, object, None, None, None) is fake_model
    assert calls["released_dir"] == "release"
    assert calls["target_layer_ids"] == [1, 3]
    assert calls["trust_remote_code"] is True
    assert args.draft_vocab_size == 128


def test_schema_keeps_num_layers_unset_for_from_released():
    cfg = TrainConfig(speculator_type="dspark", draft={"from_released": "release"})

    assert cfg.draft.num_layers is None


def test_schema_rejects_multiple_draft_init_sources():
    with pytest.raises(ValidationError, match="mutually exclusive"):
        TrainConfig(
            speculator_type="dspark",
            draft={"from_released": "release", "from_pretrained": "ckpt"},
        )


def test_schema_rejects_from_released_for_unsupported_type():
    with pytest.raises(ValidationError, match="only supported for speculator_type"):
        TrainConfig(speculator_type="eagle3", draft={"from_released": "release"})


def test_builder_builds_tiny_released_draft_with_random_fill(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "vocab_size": 128,
                "hidden_size": 64,
                "intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "head_dim": 16,
                "hidden_act": "silu",
                "mask_token_id": 7,
                "target_layer_ids": [1, 3],
                "draft_vocab_size": 128,
                "block_size": 4,
                "markov_rank": 16,
                "dspark_config": {
                    "markov_rank": 16,
                    "enable_confidence_head": False,
                },
            }
        )
    )
    save_file({}, tmp_path / "model.safetensors")

    model, stats = build_draft_from_released(
        speculator_type="dspark",
        released_dir=tmp_path,
        init_unloaded="random",
    )

    assert type(model).__name__ == "DSparkDraftModel"
    assert stats.released_tensors == 0
    assert stats.loaded_tensors == 0
    assert set(stats.random_filled) == {
        "embed_tokens.weight",
        "lm_head.weight",
        "verifier_lm_head.weight",
    }
