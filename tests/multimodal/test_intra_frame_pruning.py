# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.config.multimodal import MultiModalConfig
from vllm.multimodal.video_prune.evs import (
    compute_retained_tokens_count as evs_retained_count,
)
from vllm.multimodal.video_prune.evs import (
    compute_retention_mask as evs_retention_mask,
)
from vllm.multimodal.video_prune.intra_frame import (
    compose_retention_masks,
    compute_intra_retained_tokens_per_frame,
    compute_intra_retention_mask,
)
from vllm.multimodal.video_prune.vidcom2 import (
    compute_retained_tokens_count as vidcom2_retained_count,
)
from vllm.multimodal.video_prune.vidcom2 import (
    compute_retention_mask as vidcom2_retention_mask,
)

MERGE = 2
ROWS, COLS = 6, 8
TPF = ROWS * COLS
HIDDEN = 32


def _fake_scores(num_frames: int, tokens_per_frame: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(num_frames * tokens_per_frame, generator=g)


def _positional_embeds(num_frames: int, tokens_per_frame: int) -> torch.Tensor:
    """Embeddings whose first channel encodes the spatial slot index.

    Lets a test assert that the surviving tokens still line up across frames.
    """
    slot = torch.arange(tokens_per_frame, dtype=torch.float32)
    embeds = torch.zeros(num_frames * tokens_per_frame, HIDDEN)
    embeds[:, 0] = slot.repeat(num_frames)
    embeds[:, 1] = torch.arange(num_frames, dtype=torch.float32).repeat_interleave(
        tokens_per_frame
    )
    return embeds


# --------------------------------------------------------------------------- #
# Retained-token count (drives placeholder sizing on the CPU side)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("q", [None, 0.0])
def test_intra_count_disabled_is_identity(q: float | None) -> None:
    assert compute_intra_retained_tokens_per_frame(TPF, q) == TPF


def test_intra_count_truncates_like_visionzip() -> None:
    assert compute_intra_retained_tokens_per_frame(48, 0.6) == 19  # int(48 * 0.4)
    assert compute_intra_retained_tokens_per_frame(48, 0.5) == 24
    assert compute_intra_retained_tokens_per_frame(48, 0.25) == 36


def test_intra_count_floors_at_one_token() -> None:
    assert compute_intra_retained_tokens_per_frame(48, 0.999) == 1


def test_intra_count_empty_frame_stays_empty() -> None:
    assert compute_intra_retained_tokens_per_frame(0, 0.5) == 0


# --------------------------------------------------------------------------- #
# Intra-frame mask
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("mode", ["shared", "per_frame"])
@pytest.mark.parametrize("q", [0.25, 0.5, 0.75, 0.9])
@pytest.mark.parametrize("num_frames", [1, 4, 16])
def test_intra_mask_keeps_exactly_k_per_frame(
    mode: str, q: float, num_frames: int
) -> None:
    """Placeholder sizing is only exact if every frame keeps the same count."""
    mask = compute_intra_retention_mask(
        _fake_scores(num_frames, TPF),
        num_frames=num_frames,
        tokens_per_frame=TPF,
        q=q,
        mode=mode,
    )
    expected_k = compute_intra_retained_tokens_per_frame(TPF, q)
    assert mask.dtype == torch.bool
    assert mask.shape == (num_frames * TPF,)
    per_frame = mask.view(num_frames, TPF).sum(dim=1)
    assert (per_frame == expected_k).all(), per_frame.tolist()


def test_intra_mask_disabled_keeps_everything() -> None:
    mask = compute_intra_retention_mask(
        _fake_scores(4, TPF), num_frames=4, tokens_per_frame=TPF, q=0.0
    )
    assert bool(mask.all())


def test_shared_mode_uses_identical_slots_in_every_frame() -> None:
    num_frames = 5
    mask = compute_intra_retention_mask(
        _fake_scores(num_frames, TPF),
        num_frames=num_frames,
        tokens_per_frame=TPF,
        q=0.5,
        mode="shared",
    )
    mask_2d = mask.view(num_frames, TPF)
    assert (mask_2d == mask_2d[0]).all()


def test_shared_mode_preserves_frame_correspondence() -> None:
    """The survivors must still form a regular grid, which is what EVS needs."""
    num_frames = 5
    q = 0.5
    mask = compute_intra_retention_mask(
        _fake_scores(num_frames, TPF),
        num_frames=num_frames,
        tokens_per_frame=TPF,
        q=q,
        mode="shared",
    )
    k = compute_intra_retained_tokens_per_frame(TPF, q)
    kept = _positional_embeds(num_frames, TPF)[mask].reshape(num_frames, k, HIDDEN)
    # Same spatial slot at every (frame, position) pair...
    assert (kept[:, :, 0] == kept[0, :, 0]).all()
    # ...and frames are still in order along the time axis.
    assert kept[:, :, 1].unique(dim=1).flatten().tolist() == list(range(num_frames))


def test_shared_mode_ranks_by_time_averaged_score() -> None:
    num_frames = 4
    scores = torch.full((num_frames, TPF), 0.1)
    # Slot 3 is unimportant in the first frame but dominant afterwards, so a
    # time-averaged ranking must still keep it.
    scores[0, 3] = 0.0
    scores[1:, 3] = 1.0
    mask = compute_intra_retention_mask(
        scores.reshape(-1),
        num_frames=num_frames,
        tokens_per_frame=TPF,
        q=0.9,
        mode="shared",
    )
    assert bool(mask.view(num_frames, TPF)[:, 3].all())


def test_per_frame_mode_picks_each_frame_own_top_k() -> None:
    num_frames = 3
    scores = torch.zeros(num_frames, TPF)
    winners = [5, 11, 2]
    for frame, slot in enumerate(winners):
        scores[frame, slot] = 1.0
    mask = compute_intra_retention_mask(
        scores.reshape(-1),
        num_frames=num_frames,
        tokens_per_frame=TPF,
        q=0.999,
        mode="per_frame",
    )
    mask_2d = mask.view(num_frames, TPF)
    assert mask_2d.sum(dim=1).tolist() == [1, 1, 1]
    assert mask_2d.nonzero()[:, 1].tolist() == winners


def test_intra_mask_rejects_mismatched_score_count() -> None:
    with pytest.raises(ValueError, match="expected"):
        compute_intra_retention_mask(
            torch.rand(4 * TPF - 1), num_frames=4, tokens_per_frame=TPF, q=0.5
        )


# --------------------------------------------------------------------------- #
# Mask composition
# --------------------------------------------------------------------------- #


def test_compose_matches_sequential_indexing() -> None:
    """`emb[combined]` must equal `emb[intra][inter]`, values *and* order."""
    num_frames, q_intra, q_inter = 4, 0.5, 0.5
    total = num_frames * TPF
    emb = _positional_embeds(num_frames, TPF)
    intra_mask = compute_intra_retention_mask(
        _fake_scores(num_frames, TPF),
        num_frames=num_frames,
        tokens_per_frame=TPF,
        q=q_intra,
    )
    stage1 = emb[intra_mask]
    k = compute_intra_retained_tokens_per_frame(TPF, q_intra)
    inter_mask = evs_retention_mask(
        stage1,
        (num_frames, ROWS * MERGE, COLS * MERGE),
        spatial_merge_size=MERGE,
        q=q_inter,
        tokens_per_frame=k,
    )
    combined = compose_retention_masks(intra_mask, inter_mask, total, emb.device)
    assert combined.shape == (total,)
    assert torch.equal(emb[combined], stage1[inter_mask])


def test_compose_handles_disabled_stages() -> None:
    total = 8
    intra = torch.tensor([True, False, True, False, True, False, True, False])
    inter = torch.tensor([True, False, True, False])

    assert torch.equal(compose_retention_masks(intra, None, total, intra.device), intra)
    assert torch.equal(compose_retention_masks(None, inter, total, intra.device), inter)
    assert bool(compose_retention_masks(None, None, total, intra.device).all())

    combined = compose_retention_masks(intra, inter, total, intra.device)
    assert combined.tolist() == [
        True,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
    ]


# --------------------------------------------------------------------------- #
# Inter-frame stages accept an explicit tokens_per_frame
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("q", [0.0, 0.25, 0.5, 0.75])
@pytest.mark.parametrize(
    "mask_fn", [evs_retention_mask, vidcom2_retention_mask], ids=["evs", "vidcom2"]
)
def test_explicit_tokens_per_frame_matches_default(mask_fn, q: float) -> None:
    """Regression guard: passing the full grid size must be a no-op."""
    num_frames = 6
    g = torch.Generator().manual_seed(3)
    embeds = torch.randn(num_frames * TPF, HIDDEN, generator=g)
    size = (num_frames, ROWS * MERGE, COLS * MERGE)
    implicit = mask_fn(embeds, size, spatial_merge_size=MERGE, q=q)
    explicit = mask_fn(
        embeds, size, spatial_merge_size=MERGE, q=q, tokens_per_frame=TPF
    )
    assert torch.equal(implicit, explicit)


@pytest.mark.parametrize("q_inter", [0.25, 0.5, 0.75])
@pytest.mark.parametrize("q_intra", [0.25, 0.5, 0.75])
@pytest.mark.parametrize(
    ("mask_fn", "count_fn"),
    [
        (evs_retention_mask, evs_retained_count),
        (vidcom2_retention_mask, vidcom2_retained_count),
    ],
    ids=["evs", "vidcom2"],
)
def test_cascade_total_matches_placeholder_count(
    mask_fn, count_fn, q_intra: float, q_inter: float
) -> None:
    """The two-stage total must match what the processor sized placeholders to."""
    num_frames = 6
    total = num_frames * TPF
    g = torch.Generator().manual_seed(7)
    embeds = torch.randn(total, HIDDEN, generator=g)
    intra_mask = compute_intra_retention_mask(
        _fake_scores(num_frames, TPF),
        num_frames=num_frames,
        tokens_per_frame=TPF,
        q=q_intra,
    )
    stage1 = embeds[intra_mask]
    k = compute_intra_retained_tokens_per_frame(TPF, q_intra)
    assert stage1.shape[0] == num_frames * k

    inter_mask = mask_fn(
        stage1,
        (num_frames, ROWS * MERGE, COLS * MERGE),
        spatial_merge_size=MERGE,
        q=q_inter,
        tokens_per_frame=k,
    )
    expected = count_fn(tokens_per_frame=k, num_frames=num_frames, q=q_inter)
    assert int(inter_mask.sum().item()) == expected

    combined = compose_retention_masks(intra_mask, inter_mask, total, embeds.device)
    assert int(combined.sum().item()) == expected
    # Per-frame counts are read off the combined mask by the model runner.
    per_frame = combined.view(num_frames, ROWS, COLS).sum(dim=(1, 2))
    assert int(per_frame.sum().item()) == expected


def test_evs_still_retains_a_full_first_frame_after_intra_pruning() -> None:
    num_frames, q_intra = 5, 0.5
    g = torch.Generator().manual_seed(11)
    embeds = torch.randn(num_frames * TPF, HIDDEN, generator=g)
    intra_mask = compute_intra_retention_mask(
        _fake_scores(num_frames, TPF),
        num_frames=num_frames,
        tokens_per_frame=TPF,
        q=q_intra,
    )
    stage1 = embeds[intra_mask]
    k = compute_intra_retained_tokens_per_frame(TPF, q_intra)
    inter_mask = evs_retention_mask(
        stage1,
        (num_frames, ROWS * MERGE, COLS * MERGE),
        spatial_merge_size=MERGE,
        q=0.9,
        tokens_per_frame=k,
    )
    assert bool(inter_mask.view(num_frames, k)[0].all())


# --------------------------------------------------------------------------- #
# Config plumbing
# --------------------------------------------------------------------------- #


def test_per_frame_mode_rejected_with_evs() -> None:
    with pytest.raises(ValueError, match="per_frame"):
        MultiModalConfig(
            video_intra_pruning_rate=0.5,
            video_intra_pruning_mode="per_frame",
            video_pruning_rate=0.5,
            video_pruning_method="evs",
        )


def test_per_frame_mode_allowed_with_vidcom2() -> None:
    cfg = MultiModalConfig(
        video_intra_pruning_rate=0.5,
        video_intra_pruning_mode="per_frame",
        video_pruning_rate=0.5,
        video_pruning_method="vidcom2",
    )
    assert cfg.get_video_intra_pruning_spec() == ("per_frame", 0.5)


def test_per_frame_mode_allowed_without_inter_stage() -> None:
    cfg = MultiModalConfig(
        video_intra_pruning_rate=0.5, video_intra_pruning_mode="per_frame"
    )
    assert cfg.get_video_pruning_spec() is None


def test_intra_pruning_auto_enables_vit_scores() -> None:
    cfg = MultiModalConfig(video_intra_pruning_rate=0.5)
    assert cfg.extract_vit_attention_score
    assert cfg.is_video_intra_pruning_enabled()
    assert cfg.is_multimodal_pruning_enabled()


def test_inter_pruning_alone_does_not_enable_vit_scores() -> None:
    cfg = MultiModalConfig(video_pruning_rate=0.5)
    assert not cfg.extract_vit_attention_score
    assert not cfg.is_video_intra_pruning_enabled()
    assert cfg.get_video_intra_pruning_spec() is None


def test_intra_pruning_disabled_by_default() -> None:
    cfg = MultiModalConfig()
    assert not cfg.is_video_intra_pruning_enabled()
    assert not cfg.is_multimodal_pruning_enabled()
    assert cfg.video_intra_pruning_mode == "shared"


def test_engine_args_kwargs_are_accepted_by_model_config() -> None:
    """Guard the `EngineArgs` -> `ModelConfig` -> `MultiModalConfig` wiring.

    `ModelConfig` relays each multimodal option through three separate places
    (an `InitVar` declaration, a `__post_init__` parameter and the
    `mm_config_kwargs` forwarding). Missing any of them makes
    `create_model_config()` raise `TypeError: unexpected keyword argument` on
    startup, and no config-level test notices because those build
    `MultiModalConfig` directly. Compare the two signatures statically so this
    cannot regress for any option, not just the pruning ones.
    """
    import ast
    import inspect
    import textwrap

    from vllm.config.model import ModelConfig
    from vllm.engine.arg_utils import EngineArgs

    tree = ast.parse(
        textwrap.dedent(inspect.getsource(EngineArgs.create_model_config))
    )
    passed: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "ModelConfig"
        ):
            passed |= {kw.arg for kw in node.keywords if kw.arg is not None}

    # Sanity check that the AST walk actually found the constructor call.
    assert "video_intra_pruning_rate" in passed
    assert "video_intra_pruning_mode" in passed

    accepted = set(inspect.signature(ModelConfig).parameters)
    accepted |= set(getattr(ModelConfig, "__dataclass_fields__", {}))
    assert not (passed - accepted), (
        "EngineArgs passes keyword arguments that ModelConfig does not accept: "
        f"{sorted(passed - accepted)}"
    )
