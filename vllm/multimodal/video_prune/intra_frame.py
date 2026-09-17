# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VisionZip-style intra-frame pruning of video tokens.

Inter-frame algorithms (EVS, VidCom2) remove *temporally* redundant tokens.
This module removes *spatially* unimportant tokens inside every frame, using
the ViT attention importance scores, and is meant to run first so the two
compose:

    (T, tokens_per_frame) --intra--> (T, k) --inter--> retained tokens

Two selection modes:
  - "shared": scores are aggregated over the time axis and the same `k`
    spatial positions are kept in every frame. The survivors still form a
    regular `(T, k)` grid, which is what lets EVS keep comparing a token
    against the token at the same spatial slot in the previous frame.
  - "per_frame": every frame keeps its own top-`k`. Closer to VisionZip, but
    the frame-to-frame spatial correspondence is gone, so this must not be
    chained into EVS (rejected by `MultiModalConfig` validation).

Both modes return a boolean mask over the *original* flat token order, so the
caller can compose masks and recover mrope positions by plain indexing.
"""

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.config.multimodal import VideoIntraPruningMode


def compute_intra_retained_tokens_per_frame(
    tokens_per_frame: int,
    q: float | None,
) -> int:
    """Number of tokens kept in each frame after intra-frame pruning.

    Deterministic in `tokens_per_frame` alone, so the prompt-processing stage
    can size video placeholders without running the ViT.

    Args:
        tokens_per_frame: Post-merger tokens per frame before pruning.
        q: Fraction of each frame's tokens to prune, in [0, 1). `None` or
            `0.0` disables pruning.

    Returns:
        Retained tokens per frame; at least 1 whenever `tokens_per_frame > 0`.
    """
    if q is None or q <= 0.0 or tokens_per_frame <= 0:
        return tokens_per_frame
    return max(1, int(tokens_per_frame * (1.0 - q)))


def compute_intra_retention_mask(
    scores: torch.Tensor,
    num_frames: int,
    tokens_per_frame: int,
    q: float,
    mode: "VideoIntraPruningMode" = "shared",
) -> torch.Tensor:
    """Compute the intra-frame retention mask for a single video.

    Args:
        scores: `(num_frames * tokens_per_frame,)` per-token ViT importance
            scores, in the same flat order as the video embeddings.
        num_frames: Number of frames (`T` of the grid).
        tokens_per_frame: Post-merger tokens per frame before pruning.
        q: Fraction of each frame's tokens to prune, in [0, 1).
        mode: `"shared"` or `"per_frame"`, see module docstring.

    Returns:
        Flat bool tensor of shape `(num_frames * tokens_per_frame,)`, True for
        retained tokens. Exactly
        `compute_intra_retained_tokens_per_frame()` tokens are True per frame,
        in both modes, so placeholder counts stay exact.
    """
    total_tokens = num_frames * tokens_per_frame
    if scores.numel() != total_tokens:
        raise ValueError(
            f"intra-frame pruning expected {total_tokens} scores "
            f"({num_frames} frames x {tokens_per_frame} tokens), "
            f"got {scores.numel()}"
        )

    keep_per_frame = compute_intra_retained_tokens_per_frame(tokens_per_frame, q)
    if keep_per_frame >= tokens_per_frame:
        return torch.ones(total_tokens, dtype=torch.bool, device=scores.device)

    scores_2d = scores.reshape(num_frames, tokens_per_frame)
    mask_2d = torch.zeros(
        num_frames, tokens_per_frame, dtype=torch.bool, device=scores.device
    )

    if mode == "shared":
        # One spatial layout for the whole clip: average the importance of
        # each spatial slot across time before ranking.
        aggregated = scores_2d.mean(dim=0)
        _, topk_indices = torch.topk(aggregated, keep_per_frame, sorted=False)
        mask_2d[:, topk_indices] = True
    else:
        _, topk_indices = torch.topk(scores_2d, keep_per_frame, dim=1, sorted=False)
        mask_2d.scatter_(1, topk_indices, True)

    return mask_2d.reshape(-1)


def compose_retention_masks(
    intra_mask: torch.Tensor | None,
    inter_mask: torch.Tensor | None,
    total_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    """Fold a two-stage cascade back into one mask over the original tokens.

    `inter_mask` is indexed against the tokens that survived `intra_mask`, so
    it cannot be used directly to look up mrope positions of the unpruned
    grid. Scattering it back keeps every downstream consumer (positions,
    per-frame token counts) working on the original flat token order.

    Args:
        intra_mask: `(total_tokens,)` stage-1 mask, or None if stage 1 is off.
        inter_mask: `(intra_mask.sum(),)` stage-2 mask, or None if stage 2 is
            off.
        total_tokens: Token count of the unpruned video.
        device: Device for the fallback all-True mask.

    Returns:
        `(total_tokens,)` bool mask of the finally retained tokens.
    """
    if intra_mask is None:
        if inter_mask is None:
            return torch.ones(total_tokens, dtype=torch.bool, device=device)
        return inter_mask
    if inter_mask is None:
        return intra_mask

    combined = torch.zeros_like(intra_mask)
    # Advanced-index assignment walks the True positions of `intra_mask` in
    # ascending order, which is the exact order `emb[intra_mask]` produced.
    combined[intra_mask] = inter_mask
    return combined
