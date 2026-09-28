# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GPUModelRunner._gather_mm_embeddings (model runner V1).

Mirrors tests/v1/worker/test_encoder_runner.py (the V2 runner): the EAGLE/MTP
drafter reads one position ahead of the target (shift_computed_tokens=1). The
+1 look-ahead feature past the processed boundary is used when its encoder
output is present and tolerated (token-embedding fallback) when it is not,
while a miss within the processed range still fails loudly.

`_gather_mm_embeddings` only uses CPU-side state, so it is exercised against a
lightweight stub for `self` instead of a full (CUDA-only) runner.
"""

from __future__ import annotations

import ast
import bisect
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

# 加载真实 CPU 调度方法，避免导入 CUDA runner 的重型依赖。
_ROOT = Path(__file__).resolve().parents[3]
_PRODUCTION = {
    "__name__": __name__,
    "torch": torch,
    "bisect": bisect,
    "dataclass": dataclass,
    "cached_property": cached_property,
    "PIN_MEMORY": False,
}


def _load_nodes(path, names, methods=None):
    tree = ast.parse((_ROOT / path).read_text(encoding="utf-8"))
    nodes = [node for node in tree.body if getattr(node, "name", None) in names]
    if methods is not None:
        for node in nodes:
            node.bases = []
            node.decorator_list = []
            node.body = [m for m in node.body if getattr(m, "name", None) in methods]
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(module, str(_ROOT / path), "exec"), _PRODUCTION)


_load_nodes(
    "vllm/multimodal/inputs.py", {"PlaceholderRange", "MultiModalPositionSlice"}
)
_load_nodes(
    "vllm/multimodal/utils.py",
    {
        "get_mm_features_in_window",
        "set_mm_embedding_modality",
        "copy_mm_embedding_modality",
    },
)
_load_nodes(
    "vllm/v1/worker/gpu_model_runner.py", {"GPUModelRunner"}, {"_gather_mm_embeddings"}
)
_load_nodes(
    "vllm/v1/worker/gpu/model_states/mm_pruning.py",
    {"MultiModalPruner"},
    {
        "__init__",
        "strip",
        "recompute",
        "_window_position_slices",
    },
)
PlaceholderRange = _PRODUCTION["PlaceholderRange"]
MultiModalPositionSlice = _PRODUCTION["MultiModalPositionSlice"]
MultiModalFeatureSpec = SimpleNamespace
GPUModelRunner = _PRODUCTION["GPUModelRunner"]
MultiModalPruner = _PRODUCTION["MultiModalPruner"]

pytestmark = pytest.mark.cpu_test

HIDDEN = 4


def _feature(identifier: str, offset: int, length: int) -> MultiModalFeatureSpec:
    return MultiModalFeatureSpec(
        data=None,
        modality="image",
        identifier=identifier,
        mm_position=PlaceholderRange(offset=offset, length=length),
    )


def _gather(features, cached, *, num_scheduled, shift, num_computed=0):
    encoder_cache = {
        f.identifier: torch.arange(
            f.mm_position.length * HIDDEN, dtype=torch.float32
        ).reshape(f.mm_position.length, HIDDEN)
        for f in cached
    }
    req_state = SimpleNamespace(num_computed_tokens=num_computed, mm_features=features)
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(req_ids=["req0"]),
        requests={"req0": req_state},
        encoder_cache=encoder_cache,
        _get_encoder_output_from_cache=lambda mm_hash: encoder_cache.get(mm_hash),
        is_multimodal_pruning_enabled=False,
        uses_mrope=False,
    )
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=num_scheduled,
        num_scheduled_tokens={"req0": num_scheduled},
    )
    return GPUModelRunner._gather_mm_embeddings(
        runner, scheduler_output, shift_computed_tokens=shift
    )


def test_draft_shift_uses_boundary_feature_when_cached():
    """The drafter's +1 look-ahead reaches the feature at offset ==
    processed_end; when it is already cached it is used for the look-ahead
    position rather than ignored."""
    f0 = _feature("h0", offset=0, length=8)
    f1 = _feature("h1", offset=8, length=8)  # starts exactly at processed_end
    mm_embeds, is_mm_embed = _gather([f0, f1], [f0, f1], num_scheduled=8, shift=1)

    # f0 covers positions 0..6 (+1 skew); f1's first embed covers position 7.
    assert len(mm_embeds) == 2
    assert bool(is_mm_embed[7])
    assert int(is_mm_embed.sum()) == 8


def test_draft_shift_tolerates_missing_boundary_feature():
    """When the +1 look-ahead feature past the processed boundary is not yet
    encoded, fall back to the token embedding instead of raising."""
    f0 = _feature("h0", offset=0, length=8)
    f1 = _feature("h1", offset=8, length=8)  # boundary feature, not cached
    mm_embeds, is_mm_embed = _gather([f0, f1], [f0], num_scheduled=8, shift=1)

    assert len(mm_embeds) == 1  # only f0; f1's boundary position falls back
    assert not bool(is_mm_embed[7])
    assert int(is_mm_embed.sum()) == 7


def test_draft_shift_raises_on_interior_miss():
    """A miss for a feature within the processed range (not the look-ahead
    boundary) is a real invariant violation, even on the drafter path."""
    f0 = _feature("h0", offset=0, length=8)  # interior, within processed range
    with pytest.raises(RuntimeError, match="Encoder cache miss"):
        _gather([f0], [], num_scheduled=8, shift=1)


def test_target_path_raises_on_encoder_cache_miss():
    """On the target path (no shift) a miss is a real invariant violation."""
    f0 = _feature("h0", offset=0, length=8)
    with pytest.raises(RuntimeError, match="Encoder cache miss"):
        _gather([f0], [], num_scheduled=8, shift=0)


def _pruning_model(use_layout=True):
    def recompute(**kwargs):
        return (
            [mm[:, :HIDDEN] for mm in kwargs["multimodal_embeddings"]],
            kwargs["mrope_positions"] + 100,
            kwargs.get("mrope_position_delta", 0) + 7,
        )

    model = SimpleNamespace(
        recompute_mrope_positions=Mock(side_effect=recompute),
        recompute_mrope_positions_with_layout=Mock(side_effect=recompute),
    )
    if use_layout:
        model.supports_mrope_position_slices = True
    return model


def _pruning_features():
    sparse = _feature("sparse", 3, 9)
    sparse.modality = "video"
    sparse.mm_position = PlaceholderRange(
        3, 9, torch.tensor([False, True, True, False, False, True, False, True, False])
    )
    dense = _feature("dense", 15, 6)
    dense.modality = "video"
    return [sparse, dense]


def _pruning_runner(features, model, computed=4):
    cache = {
        f.identifier: torch.arange(f.mm_position.get_num_embeds() * (HIDDEN + 5))
        .reshape(-1, HIDDEN + 5)
        .float()
        for f in features
    }
    req = SimpleNamespace(
        num_computed_tokens=computed,
        mm_features=features,
        prompt_token_ids=list(range(24)),
        mrope_position_delta=37,
        mrope_positions=torch.arange(24).expand(3, -1).clone(),
    )
    runner = SimpleNamespace(
        model=model,
        input_batch=SimpleNamespace(req_ids=["req0"]),
        requests={"req0": req},
        encoder_cache=cache,
        _get_encoder_output_from_cache=cache.get,
        is_multimodal_pruning_enabled=True,
        uses_mrope=True,
        inputs_embeds_size=HIDDEN,
        _calc_mrope_positions=Mock(),
        mrope_positions=SimpleNamespace(copy_to_gpu=Mock()),
    )
    return runner, req


def _schedule(count):
    return SimpleNamespace(
        total_num_scheduled_tokens=count, num_scheduled_tokens={"req0": count}
    )


@pytest.mark.parametrize("use_layout", [False, True])
def test_v1_pruning_layout_and_legacy_dispatch(use_layout):
    features = _pruning_features()
    model = _pruning_model(use_layout)
    runner, req = _pruning_runner(features, model)
    original_positions = req.mrope_positions.clone()
    original_cache = {key: value.clone() for key, value in runner.encoder_cache.items()}
    embeds, mask = GPUModelRunner._gather_mm_embeddings(runner, _schedule(13))
    callback = (
        model.recompute_mrope_positions_with_layout
        if use_layout
        else model.recompute_mrope_positions
    )
    kwargs = callback.call_args.kwargs
    assert kwargs["num_computed_tokens"] == 4
    assert [e.shape for e in embeds] == [(4, HIDDEN), (2, HIDDEN)]
    assert all(e.modality == "video" for e in embeds)
    assert mask.nonzero().flatten().tolist() == [0, 1, 4, 6, 11, 12]
    if use_layout:
        model.recompute_mrope_positions.assert_not_called()
        assert kwargs["mrope_position_delta"] == 37
        slices = kwargs["mm_position_slices"]
        assert [(s.start, s.end) for s in slices] == [(1, 9), (0, 2)]
        assert all(isinstance(s, MultiModalPositionSlice) for s in slices)
        assert slices[0].mm_position is features[0].mm_position
        assert slices[1].mm_position is features[1].mm_position
        assert req.mrope_position_delta == 44
    else:
        model.recompute_mrope_positions_with_layout.assert_not_called()
        assert kwargs["input_ids"] is req.prompt_token_ids
        assert req.mrope_position_delta == 7
    torch.testing.assert_close(req.mrope_positions, original_positions + 100)
    runner._calc_mrope_positions.assert_called_once()
    runner.mrope_positions.copy_to_gpu.assert_called_once_with(13)
    for key, cached in runner.encoder_cache.items():
        torch.testing.assert_close(cached, original_cache[key])


def test_v1_draft_strips_without_position_writeback():
    model = _pruning_model()
    runner, req = _pruning_runner(_pruning_features(), model)
    positions = req.mrope_positions.clone()
    embeds, mask = GPUModelRunner._gather_mm_embeddings(
        runner, _schedule(13), shift_computed_tokens=1
    )
    assert [e.shape for e in embeds] == [(3, HIDDEN), (3, HIDDEN)]
    assert all(e.modality == "video" for e in embeds)
    assert int(mask.sum()) == 6
    model.recompute_mrope_positions.assert_not_called()
    model.recompute_mrope_positions_with_layout.assert_not_called()
    runner._calc_mrope_positions.assert_not_called()
    runner.mrope_positions.copy_to_gpu.assert_not_called()
    torch.testing.assert_close(req.mrope_positions, positions)
    assert req.mrope_position_delta == 37


def test_v1_sparse_text_only_chunk_needs_no_encoder_cache():
    model = _pruning_model()
    runner, req = _pruning_runner(_pruning_features(), model, computed=6)
    runner.encoder_cache.clear()
    embeds, mask = GPUModelRunner._gather_mm_embeddings(runner, _schedule(2))
    assert embeds == [] and not mask.any()
    model.recompute_mrope_positions_with_layout.assert_not_called()
    assert req.mrope_position_delta == 37


@pytest.mark.parametrize("use_layout", [False, True])
def test_v2_request_mapping_layout_and_delta(use_layout):
    features = _pruning_features()
    model = _pruning_model(use_layout)
    positions = torch.arange(24).expand(3, -1).clone()
    rope = SimpleNamespace(
        prefill_delta=SimpleNamespace(np=np.array([0, 71, 0, 37])),
        read_prefill_positions=Mock(return_value=positions),
        update_prefill_positions=Mock(),
    )
    cache = SimpleNamespace(mm_features={"r0": features, "r1": [features[1]]})
    pruner = MultiModalPruner(model, rope, cache, HIDDEN)
    batch = SimpleNamespace(
        req_ids=["r0", "r1"],
        idx_mapping_np=np.array([3, 1]),
        prefill_len_np=np.array([24, 24]),
        num_computed_prefill_tokens_np=np.array([4, 16]),
        num_scheduled_tokens=np.array([13, 3]),
    )
    states = SimpleNamespace(all_token_ids=SimpleNamespace(gpu=torch.zeros(4, 24)))
    inputs = [torch.zeros(n, HIDDEN + 5) for n in [4, 2, 3]]
    for mm in inputs:
        mm.modality = "video"
    outputs = pruner.recompute(inputs, batch, states)
    assert [mm.shape for mm in outputs] == [(4, HIDDEN), (2, HIDDEN), (3, HIDDEN)]
    assert all(mm.modality == "video" for mm in outputs)
    callback = (
        model.recompute_mrope_positions_with_layout
        if use_layout
        else model.recompute_mrope_positions
    )
    assert callback.call_count == 2
    first, second = [call.kwargs for call in callback.call_args_list]
    if use_layout:
        assert [first["mrope_position_delta"], second["mrope_position_delta"]] == [
            37,
            71,
        ]
        assert [(s.start, s.end) for s in first["mm_position_slices"]] == [
            (1, 9),
            (0, 2),
        ]
        assert [(s.start, s.end) for s in second["mm_position_slices"]] == [(1, 4)]
        model.recompute_mrope_positions.assert_not_called()
    else:
        model.recompute_mrope_positions_with_layout.assert_not_called()
        assert first["input_ids"].shape == (24,)
    assert [call.args[0] for call in rope.update_prefill_positions.call_args_list] == [
        3,
        1,
    ]
    assert [call.args[2] for call in rope.update_prefill_positions.call_args_list] == (
        [44, 78] if use_layout else [7, 7]
    )
    torch.testing.assert_close(inputs[0], torch.zeros(4, HIDDEN + 5))


def test_v2_empty_sparse_window_and_draft_strip():
    model = _pruning_model()
    rope = SimpleNamespace(update_prefill_positions=Mock())
    pruner = MultiModalPruner(
        model, rope, SimpleNamespace(mm_features={"r0": _pruning_features()}), HIDDEN
    )
    batch = SimpleNamespace(
        req_ids=["r0"],
        idx_mapping_np=np.array([3]),
        prefill_len_np=np.array([24]),
        num_computed_prefill_tokens_np=np.array([6]),
        num_scheduled_tokens=np.array([2]),
    )
    assert pruner.recompute([], batch, SimpleNamespace()) == []
    inputs = [torch.ones(2, HIDDEN + 5)]
    inputs[0].modality = "video"
    outputs = pruner.strip(inputs)
    assert outputs[0].shape == (2, HIDDEN) and outputs[0].modality == "video"
    model.recompute_mrope_positions_with_layout.assert_not_called()
    rope.update_prefill_positions.assert_not_called()
