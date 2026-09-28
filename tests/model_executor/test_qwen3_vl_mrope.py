# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import ast
import dataclasses
import random
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

# 直接执行生产方法的 AST，避免纯位置测试依赖模型加载和 CUDA 扩展。
_ROOT = Path(__file__).resolve().parents[2]
_PRODUCTION = {
    "__name__": __name__,
    "torch": torch,
    "np": np,
    "dataclass": dataclass,
    "cached_property": cached_property,
    "MultiModalFeatureSpec": SimpleNamespace,
    "MultiModalFieldElem": SimpleNamespace,
    "MultiModalKwargsItem": dict,
    "gpu_sync_allowed": nullcontext,
    "_cached_tensor": lambda value, **kwargs: torch.tensor(value, **kwargs),
    "PromptUpdateDetails": SimpleNamespace(
        from_seq=lambda ids: SimpleNamespace(full=ids),
        select_token_id=lambda ids, token: SimpleNamespace(full=ids),
    ),
}


def _load_nodes(path, names, class_methods=None):
    tree = ast.parse((_ROOT / path).read_text(encoding="utf-8"))
    nodes = [node for node in tree.body if getattr(node, "name", None) in names]
    if class_methods is not None:
        for node in nodes:
            node.bases = []
            node.decorator_list = []
            node.body = [
                method
                for method in node.body
                if getattr(method, "name", None) in class_methods
            ]
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(module, str(_ROOT / path), "exec"), _PRODUCTION)


_load_nodes(
    "vllm/multimodal/inputs.py", {"PlaceholderRange", "MultiModalPositionSlice"}
)
MultiModalFeatureSpec = MultiModalFieldElem = SimpleNamespace
MultiModalKwargsItem = dict
_load_nodes(
    "vllm/multimodal/video_prune/evs.py",
    {"recompute_mrope_positions_from_slices"},
)
_load_nodes(
    "vllm/model_executor/models/qwen3_vl.py",
    {"Qwen3VLForConditionalGeneration"},
    {
        "_iter_mm_grid_hw",
        "_get_mrope_input_positions",
        "_get_pruned_mrope_input_positions",
        "get_mrope_input_positions",
        "recompute_mrope_positions_with_layout",
        "_get_expanded_positions",
    },
)
_load_nodes(
    "vllm/model_executor/models/qwen3_vl.py",
    {"Qwen3VLMultiModalProcessor"},
    {"get_video_repl"},
)
Qwen3VLForConditionalGeneration = _PRODUCTION["Qwen3VLForConditionalGeneration"]
PlaceholderRange = _PRODUCTION["PlaceholderRange"]
MultiModalPositionSlice = _PRODUCTION["MultiModalPositionSlice"]
pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True, scope="module")
def _force_cpu_default_device():
    # _get_mrope_input_positions returns CPU tensors (via torch.from_numpy).
    # Ensure the default device is CPU so the rest of the test tensors match.
    original = torch.get_default_device()
    torch.set_default_device("cpu")
    yield
    torch.set_default_device(original)


IMAGE_TOKEN_ID = 999
VIDEO_TOKEN_ID = 888
VISION_START_TOKEN_ID = 777
VISION_END_TOKEN_ID = 778


@dataclass
class DummyVisionConfig:
    spatial_merge_size: int = 1


@dataclass
class DummyConfig:
    image_token_id: int = IMAGE_TOKEN_ID
    video_token_id: int = VIDEO_TOKEN_ID
    vision_start_token_id: int = VISION_START_TOKEN_ID
    vision_end_token_id: int = VISION_END_TOKEN_ID
    vision_config: DummyVisionConfig = dataclasses.field(
        default_factory=DummyVisionConfig
    )


def make_video_embedding(
    t, h, w, interleave_text_tokens: tuple[int, int], video_pruning_rate: float = 0.0
):
    """
    Helper function to make a video embedding for a given video size and pruning rate.

    Args:
        t: Number of frames.
        h: Number of rows.
        w: Number of columns.
        interleave_text_tokens: Tuple of minimum and maximum number of text tokens to
            interleave with the video.
        video_pruning_rate: Pruning rate for the video.

    Returns:
        Tuple of (unpruned_tokens_sequence, pruned_tokens_sequence, retention_mask)
    """
    unpruned_tokens_sequence = []
    population = list(range(1, 100))

    for _ in range(t):
        num_prefix_tokens = random.randint(
            interleave_text_tokens[0], interleave_text_tokens[1]
        )

        prefix_tokens = random.choices(population, k=num_prefix_tokens)
        vision_tokens = (
            [VISION_START_TOKEN_ID] + [VIDEO_TOKEN_ID] * h * w + [VISION_END_TOKEN_ID]
        )

        unpruned_tokens_sequence.extend(prefix_tokens)
        unpruned_tokens_sequence.extend(vision_tokens)

    unpruned_tokens_sequence = torch.tensor(unpruned_tokens_sequence, dtype=torch.long)
    video_token_mask = unpruned_tokens_sequence == VIDEO_TOKEN_ID

    pruning_mask = torch.bernoulli(video_token_mask.float() * video_pruning_rate).bool()  # type: ignore[attr-defined]
    # Sanity check that we don't prune what should not be pruned.
    assert not pruning_mask[~video_token_mask].any()

    retention_mask = ~pruning_mask
    pruned_tokens_sequence = unpruned_tokens_sequence[retention_mask]
    return unpruned_tokens_sequence, pruned_tokens_sequence, retention_mask


@pytest.mark.parametrize("spatial_merge_size", [1, 2])
@pytest.mark.parametrize("grid_thw", [[3, 8, 7], [128, 10, 12]])
@pytest.mark.parametrize("num_prefix_tokens", [1, 11])
@pytest.mark.parametrize("num_suffix_tokens", [0, 7])
@pytest.mark.parametrize("video_pruning_rate", [0, 0.25, 0.75])
@pytest.mark.parametrize("interleave_text_tokens", [(0, 0), (1, 4)])
def test_match_qwen3vl_mrope_evs_on(
    spatial_merge_size: int,
    num_prefix_tokens: int,
    grid_thw: tuple[int, int, int],
    num_suffix_tokens: int,
    video_pruning_rate: float,
    interleave_text_tokens: tuple[int, int],
):
    hf_config = DummyConfig()
    hf_config.vision_config.spatial_merge_size = spatial_merge_size

    t, h, w = grid_thw
    population = list(range(1, 100))
    prefix_tokens = random.choices(population, k=num_prefix_tokens)
    suffix_tokens = random.choices(population, k=num_suffix_tokens)

    video_tokens, video_tokens_pruned, retention_mask = make_video_embedding(
        t,
        h // spatial_merge_size,
        w // spatial_merge_size,
        interleave_text_tokens=interleave_text_tokens,
        video_pruning_rate=video_pruning_rate,
    )
    assert len(video_tokens) == len(retention_mask)

    input_tokens = prefix_tokens + video_tokens.tolist() + suffix_tokens
    input_tokens_pruned = prefix_tokens + video_tokens_pruned.tolist() + suffix_tokens

    whole_sequence_retention_mask = torch.cat(
        [
            torch.ones(len(prefix_tokens), dtype=torch.bool),
            retention_mask,
            torch.ones(len(suffix_tokens), dtype=torch.bool),
        ],
        dim=0,
    )

    # Build the GT mrope for unpruned input.
    mm_feature = MultiModalFeatureSpec(
        data=MultiModalKwargsItem(
            {
                "video_grid_thw": MultiModalFieldElem(
                    data=torch.tensor(grid_thw),
                    field=None,  # HACK.
                ),
            }
        ),
        modality="video",
        identifier="DUMMY",
        mm_position=PlaceholderRange(offset=0, length=len(input_tokens)),
    )
    expected_mrope, _ = Qwen3VLForConditionalGeneration._get_mrope_input_positions(
        input_tokens=input_tokens,
        mm_features=[mm_feature],
        config=hf_config,
    )

    # Compute mrope for a video-only media (unpruned).
    mm_feature = MultiModalFeatureSpec(
        data=MultiModalKwargsItem(
            {
                "video_grid_thw": MultiModalFieldElem(
                    data=torch.tensor(grid_thw),
                    field=None,  # HACK.
                ),
            }
        ),
        modality="video",
        identifier="DUMMY",
        mm_position=PlaceholderRange(offset=0, length=video_tokens.numel()),
    )
    video_mrope, _ = Qwen3VLForConditionalGeneration._get_mrope_input_positions(
        input_tokens=video_tokens.tolist(),
        mm_features=[mm_feature],
        config=hf_config,
    )
    video_mrope = video_mrope.permute(1, 0)  # [N, 3]
    hidden_size = 16

    is_video_embed = torch.isin(
        video_tokens_pruned, torch.tensor([VIDEO_TOKEN_ID], dtype=torch.long)
    )

    expanded_positions = torch.full(
        (len(video_tokens_pruned), 5),
        fill_value=-100,
        device=video_mrope.device,
        dtype=torch.long,
    )
    expanded_positions[is_video_embed, :3] = video_mrope[retention_mask][is_video_embed]
    expanded_positions[~is_video_embed, :3] = video_mrope[retention_mask][
        ~is_video_embed
    ]

    is_vision_start = video_tokens_pruned == VISION_START_TOKEN_ID
    expanded_positions[..., 3] = is_vision_start
    expanded_positions[..., 4] = is_video_embed

    # Check that all positions were filled, since we initialized them as negative.
    assert (expanded_positions >= 0).all()

    video_embeddings = torch.empty(
        (len(video_tokens_pruned), hidden_size), device=video_mrope.device
    )

    video_embeddings = torch.cat(
        [
            video_embeddings,
            expanded_positions.float(),
        ],
        dim=1,
    )
    multimodal_embeddings = [video_embeddings]

    expected_mrope_masked = expected_mrope[:, whole_sequence_retention_mask]

    # 与 runner 一致，使用完整初始化表及真实媒体占位符，而非未初始化的内存。
    placeholder = PlaceholderRange(len(prefix_tokens), len(video_tokens_pruned))
    mm_feature.mm_position = placeholder
    computed_mrope, delta = (
        Qwen3VLForConditionalGeneration._get_pruned_mrope_input_positions(
            input_tokens_pruned, [mm_feature], hf_config
        )
    )
    _, actual_mrope, actual_delta = (
        Qwen3VLForConditionalGeneration.recompute_mrope_positions_with_layout(
            multimodal_embeddings=multimodal_embeddings,
            mrope_positions=computed_mrope,
            mrope_position_delta=delta,
            num_computed_tokens=len(prefix_tokens),
            mm_position_slices=[
                MultiModalPositionSlice(placeholder, 0, placeholder.length)
            ],
        )
    )
    assert actual_delta == delta

    assert torch.equal(actual_mrope, expected_mrope_masked)


def _video_case(kept, *, sparse=False, wrapper=True, height=2, width=3, merge=1):
    config = DummyConfig(vision_config=DummyVisionConfig(merge))
    prefix = [11, 12, 13] + ([VISION_START_TOKEN_ID] if wrapper else [])
    suffix = ([VISION_END_TOKEN_ID] if wrapper else []) + [21, 22]
    full, actual, placeholder_tokens, keep_rows = [], [], [], []
    grid = [len(kept), height * merge, width * merge]
    counts = [len(indices) for indices in kept]
    placeholder_counts = counts if sparse else [sum(counts)] + [0] * (len(kept) - 1)
    for frame, indices in enumerate(kept):
        timestamp = [31 + frame] * (6 + frame % 2)
        head = timestamp + [VISION_START_TOKEN_ID]
        tail = [VISION_END_TOKEN_ID]
        full.extend(head + [VIDEO_TOKEN_ID] * height * width + tail)
        actual.extend(head + [VIDEO_TOKEN_ID] * len(indices) + tail)
        placeholder_tokens.extend(
            head + [VIDEO_TOKEN_ID] * placeholder_counts[frame] + tail
        )
        keep_rows.extend(
            [True] * len(head) + [i in indices for i in range(height * width)] + [True]
        )
    full_feature = MultiModalFeatureSpec(
        modality="video",
        data={"video_grid_thw": SimpleNamespace(data=torch.tensor(grid))},
        mm_position=PlaceholderRange(len(prefix), len(full)),
    )
    original, original_delta = (
        Qwen3VLForConditionalGeneration._get_mrope_input_positions(
            prefix + full + suffix, [full_feature], config
        )
    )
    retained_rows = torch.tensor(keep_rows)
    expected = original[
        :, torch.tensor([True] * len(prefix) + keep_rows + [True] * len(suffix))
    ]
    actual_ids = torch.tensor(actual)
    is_video = actual_ids == VIDEO_TOKEN_ID
    placeholder = PlaceholderRange(
        len(prefix), len(actual), is_video if sparse else None
    )
    feature = SimpleNamespace(
        modality="video", data=full_feature.data, mm_position=placeholder
    )
    prompt = prefix + placeholder_tokens + suffix
    initial, delta = Qwen3VLForConditionalGeneration._get_pruned_mrope_input_positions(
        prompt, [feature], config
    )
    local = original[:, len(prefix) : len(prefix) + len(full)][
        :, retained_rows
    ].T - len(prefix)
    metadata = torch.cat(
        [local, (actual_ids == VISION_START_TOKEN_ID)[:, None], is_video[:, None]],
        dim=1,
    )
    embeds = torch.cat(
        [torch.arange(len(actual) * 4).reshape(-1, 4), metadata], dim=1
    ).float()
    if sparse:
        embeds = embeds[is_video]
    assert delta == original_delta + len(full) - len(actual)
    return SimpleNamespace(
        initial=initial,
        expected=expected,
        delta=delta,
        embeds=embeds,
        placeholder=placeholder,
        feature=feature,
        prompt=prompt,
        config=config,
        grid=grid,
        actual_ids=actual_ids,
        metadata=metadata,
        retention_mask=torch.tensor(
            [i in indices for indices in kept for i in range(height * width)]
        ),
    )


def _recompute_window(case, positions, start, end):
    placeholder = case.placeholder
    lo = max(0, start - placeholder.offset)
    hi = min(placeholder.length, end - placeholder.offset)
    if lo >= hi:
        slices, embeds = [], []
    else:
        first, last = placeholder.get_embeds_indices_in_range(lo, hi)
        slices = [MultiModalPositionSlice(placeholder, lo, hi)]
        embeds = [case.embeds[first:last]]
    cleaned, updated, delta = (
        Qwen3VLForConditionalGeneration.recompute_mrope_positions_with_layout(
            embeds, positions, case.delta, start, slices
        )
    )
    assert delta == case.delta
    for before, after in zip(embeds, cleaned):
        torch.testing.assert_close(after, before[:, :-5])
    torch.testing.assert_close(updated[:, :start], positions[:, :start])
    return updated


@pytest.mark.parametrize(
    "kept",
    [
        [[], [0, 5], [2]],
        [[], [], [1, 5]],
        [[1, 5], [0], [3]],
        [[], list(range(6)), list(range(6))],
        [[], [], []],
    ],
)
@pytest.mark.parametrize("wrapper", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 7, 19, 1000])
def test_pruned_layout_and_chunked_prefill(kept, wrapper, sparse, chunk_size):
    case = _video_case(kept, sparse=sparse, wrapper=wrapper)
    original_cache = case.embeds.clone()
    positions = case.initial.clone()
    for start in range(0, len(case.prompt), chunk_size):
        end = min(len(case.prompt), start + chunk_size)
        positions = _recompute_window(case, positions, start, end)
        torch.testing.assert_close(positions[:, start:end], case.expected[:, start:end])
    torch.testing.assert_close(positions, case.expected)
    torch.testing.assert_close(case.embeds, original_cache)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("start", [0, 4, 11, 12, 19, 22, 29, 32])
def test_cold_prefix_cache_inside_or_after_media(sparse, start):
    case = _video_case([[], [], [1, 5]], sparse=sparse)
    positions = _recompute_window(case, case.initial, start, len(case.prompt))
    torch.testing.assert_close(positions[:, start:], case.expected[:, start:])
    torch.testing.assert_close(positions[:, :start], case.initial[:, :start])


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("merge", [1, 2])
@pytest.mark.parametrize("height,width", [(1, 5), (5, 1), (2, 3)])
def test_expanded_metadata_matches_original_grid(sparse, merge, height, width):
    kept = [[], [0, height * width - 1], [1]]
    case = _video_case(kept, sparse=sparse, height=height, width=width, merge=merge)
    model = Qwen3VLForConditionalGeneration()
    model.config = case.config
    model.is_multimodal_pruning_enabled = True
    model.visual = SimpleNamespace(spatial_merge_size=merge)
    model._tokenizer = SimpleNamespace(
        encode=lambda text, **kwargs: (
            [31 + int(float(text[1:].split()[0]))]
            * (6 + int(float(text[1:].split()[0])) % 2)
        )
    )
    metadata = model._get_expanded_positions(
        device="cpu",
        seq_len=len(case.actual_ids),
        video_grid_thw=case.grid,
        num_tokens_per_frame=[len(indices) for indices in kept],
        timestamps=[0, 1, 2],
        is_video_embed=case.actual_ids == VIDEO_TOKEN_ID,
        is_vision_start=case.actual_ids == VISION_START_TOKEN_ID,
        retention_mask=case.retention_mask,
    )
    torch.testing.assert_close(metadata, case.metadata)
    positions = _recompute_window(case, case.initial, 0, len(case.prompt))
    torch.testing.assert_close(positions, case.expected)


@pytest.mark.parametrize("sparse", [False, True])
def test_multiple_videos_keep_independent_origins(sparse):
    first = _video_case([[], [0, 5]], sparse=sparse)
    second = _video_case([[], [], [1, 5]], sparse=sparse)
    gap = [41, 42, 43]
    offset = len(first.prompt) + len(gap)
    second.placeholder = dataclasses.replace(
        second.placeholder, offset=second.placeholder.offset + offset
    )
    second.feature.mm_position = second.placeholder
    prompt = first.prompt + gap + second.prompt
    initial, delta = Qwen3VLForConditionalGeneration._get_pruned_mrope_input_positions(
        prompt, [second.feature, first.feature], first.config
    )
    next_position = int(first.expected.max()) + 1
    expected = torch.cat(
        [
            first.expected,
            torch.arange(len(gap)).expand(3, -1) + next_position,
            second.expected + next_position + len(gap),
        ],
        dim=1,
    )
    positions = initial.clone()
    for case in [first, second]:
        case.delta = delta
        positions = _recompute_window(case, positions, 0, len(prompt))
    torch.testing.assert_close(positions, expected)
    assert delta == int(expected.max()) + 1 - len(prompt)


@pytest.mark.parametrize("height,width", [(4, 2), (2, 4), (5, 1)])
@pytest.mark.parametrize("with_suffix", [False, True])
def test_image_origin_and_reserved_delta(height, width, with_suffix):
    placeholder = PlaceholderRange(0, 1)
    feature = SimpleNamespace(
        modality="image",
        mm_position=placeholder,
        data={"image_grid_thw": SimpleNamespace(data=torch.tensor([1, height, width]))},
    )
    prompt = [IMAGE_TOKEN_ID] + ([VISION_END_TOKEN_ID, 21] if with_suffix else [])
    positions, delta = (
        Qwen3VLForConditionalGeneration._get_pruned_mrope_input_positions(
            prompt, [feature], DummyConfig()
        )
    )
    # 第四通道为图像网格宽度，即使为 1 也不能当成帧开始标记。
    embed = torch.tensor([[1, 2, 3, 4, 0, height - 1, 0, width, 0.0]])
    cleaned, updated, actual_delta = (
        Qwen3VLForConditionalGeneration.recompute_mrope_positions_with_layout(
            [embed], positions, delta, 0, [MultiModalPositionSlice(placeholder, 0, 1)]
        )
    )
    assert actual_delta == max(height, width) - 1
    torch.testing.assert_close(updated[:, 0], torch.tensor([0, height - 1, 0]))
    torch.testing.assert_close(updated[:, 1:], positions[:, 1:])
    assert cleaned[0].shape == (1, 4)
    _, repeated, _ = (
        Qwen3VLForConditionalGeneration.recompute_mrope_positions_with_layout(
            [embed], updated, delta, 0, [MultiModalPositionSlice(placeholder, 0, 1)]
        )
    )
    torch.testing.assert_close(repeated, updated)


@pytest.mark.parametrize("start,end", [(-1, 1), (2, 1), (0, 4)])
def test_invalid_slice_bounds(start, end):
    with pytest.raises(ValueError, match="slice bounds"):
        MultiModalPositionSlice(PlaceholderRange(0, 3), start, end)


def test_layout_validation_and_empty_inputs():
    method = Qwen3VLForConditionalGeneration.recompute_mrope_positions_with_layout
    positions = torch.arange(5).expand(3, -1).clone()
    layout = MultiModalPositionSlice(PlaceholderRange(1, 2), 0, 2)
    with pytest.raises(ValueError, match="position layout"):
        method([torch.zeros(2, 9)], positions, 0, 0, [])
    with pytest.raises(ValueError, match="rows do not match"):
        method([torch.zeros(1, 9)], positions, 0, 0, [layout])
    with pytest.raises(ValueError, match="outside the prompt"):
        method(
            [torch.zeros(2, 9)],
            positions,
            0,
            0,
            [MultiModalPositionSlice(PlaceholderRange(-1, 2), 0, 2)],
        )
    with pytest.raises(ValueError, match="invalid length"):
        method(
            [torch.zeros(2, 9)],
            positions,
            0,
            0,
            [MultiModalPositionSlice(PlaceholderRange(1, 2, torch.ones(3)), 0, 2)],
        )
    with pytest.raises(ValueError, match="5 position channels"):
        method([torch.zeros(2, 4)], positions, 0, 0, [layout])
    empty_layout = MultiModalPositionSlice(PlaceholderRange(5, 0), 0, 0)
    cleaned, updated, delta = method(
        [torch.zeros(0, 9)], positions, 3, 0, [empty_layout]
    )
    assert cleaned[0].shape == (0, 4)
    torch.testing.assert_close(updated, positions)
    assert delta == 3
    empty, empty_delta = (
        Qwen3VLForConditionalGeneration._get_pruned_mrope_input_positions(
            [], [], DummyConfig()
        )
    )
    assert empty.shape == (3, 0) and empty_delta == 0
