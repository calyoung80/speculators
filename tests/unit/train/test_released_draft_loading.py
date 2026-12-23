"""Tests for released-checkpoint shard discovery and tensor loading."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file

from speculators.train.released_draft import (
    _load_released_tensors,
    _nonfinite_tensors,
    _released_shard_paths,
)


class _TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)]
        )


def test_single_shard_is_discovered(tmp_path):
    shard = tmp_path / "model.safetensors"
    save_file({"layers.0.weight": torch.zeros(2, 2)}, shard)

    assert _released_shard_paths(tmp_path) == [shard]


def test_sharded_index_returns_unique_sorted_shards(tmp_path):
    for name in ("a.safetensors", "b.safetensors"):
        save_file({"x": torch.zeros(1)}, tmp_path / name)
    index = {
        "weight_map": {
            "layers.0.weight": "a.safetensors",
            "layers.1.weight": "b.safetensors",
            "layers.2.weight": "a.safetensors",
        }
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

    assert _released_shard_paths(tmp_path) == [
        tmp_path / "a.safetensors",
        tmp_path / "b.safetensors",
    ]


def test_missing_weights_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="no model.safetensors"):
        _released_shard_paths(tmp_path)


def test_load_reports_matching_unknown_reduced_and_shape_skipped(tmp_path):
    shard = tmp_path / "model.safetensors"
    save_file(
        {
            "layers.0.weight": torch.ones(2, 2),
            "layers.1.weight": torch.ones(3, 2),
            "layers.2.weight": torch.ones(2, 2),
            "unexpected": torch.ones(1),
        },
        shard,
    )
    model = _TinyModel()

    usable, unknown, reduced, skipped, total = _load_released_tensors(
        model, [shard], built_layers=2
    )

    assert usable == {"layers.0.weight": usable["layers.0.weight"]}
    assert unknown == ["unexpected"]
    assert reduced == ["layers.2.weight"]
    assert skipped == ["layers.1.weight"]
    assert total == 4
    assert torch.equal(model.layers[0].weight, torch.ones(2, 2))


def test_nonfinite_tensors_are_reported():
    model = torch.nn.Linear(2, 2)
    with torch.no_grad():
        model.weight[0, 0] = float("nan")

    assert [name for name, _ in _nonfinite_tensors(model)] == ["weight"]
