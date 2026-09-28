# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import typing
from collections.abc import Sequence

import torch

if typing.TYPE_CHECKING:
    from vllm.multimodal.inputs import MultiModalPositionSlice


def compute_retained_tokens_count(
    tokens_per_frame: int, num_frames: int, q: float
) -> int:
    """
    Compute the number of retained tokens for a given video.
    Method ensures that we retain all the tokens from the first frame
    regardless of the pruning rate.

    Args:
        tokens_per_frame: The number of tokens per frame.
        num_frames: The total number of frames.
        q: The pruning rate.

    Returns:
        The number of retained tokens.
    """
    total_tokens = tokens_per_frame * num_frames
    evs_num_tokens = int(total_tokens * (1 - q))
    min_num_tokens = tokens_per_frame
    return max(min_num_tokens, evs_num_tokens)


def compute_retention_mask(
    video_embeds: torch.Tensor,
    video_size_thw: torch.LongTensor | tuple[int, int, int],
    spatial_merge_size: int,
    q: float,
    tokens_per_frame: int | None = None,
) -> torch.Tensor:
    """
    Computes the retention mask for input video embeddings.

    Args:
        video_embeds (`torch.Tensor`): The input video embeddings
            of shape `(T * tokens_per_frame, hidden_size)`
        video_size_thw (`torch.LongTensor` of shape `(3)`):
            The temporal, height and width of video.
        spatial_merge_size: Size reduction for rows & cols dimensions.
        q: (`float`): Pruning rate factor [0,1)
        tokens_per_frame: Tokens per frame actually present in
            `video_embeds`. Defaults to the full post-merger grid
            `H // spatial_merge_size * W // spatial_merge_size`; pass an
            explicit value when an earlier stage (intra-frame pruning) already
            reduced each frame to a smaller, but still uniform, token count.

    Returns:
        `torch.Tensor`: The retention mask for the video embeddings of
            `(T * tokens_per_frame)` shape.
    """
    T, H, W = map(int, video_size_thw)

    if tokens_per_frame is None:
        tokens_per_frame = (H // spatial_merge_size) * (W // spatial_merge_size)

    # Use reshape instead of einops to avoid graph breaks.
    # Rows and cols are collapsed into one axis: EVS only ever compares a
    # token against the token at the same flat offset in the previous frame,
    # so the 2D spatial layout is never needed.
    video_embeds = video_embeds.reshape(
        T,
        tokens_per_frame,
        video_embeds.size(-1),
    )
    # Core EVS
    similarity = torch.nn.functional.cosine_similarity(
        video_embeds[1:, ...], video_embeds[:-1, ...], dim=-1
    )
    dissimilarity = 1 - similarity

    # Always ensure we include all tokens from the first frame
    dissimilarity = torch.cat(
        [255 * torch.ones_like(video_embeds[:1, :, 0]), dissimilarity], dim=0
    )

    dissimilarity_flat = dissimilarity.view(-1)
    order = torch.argsort(dissimilarity_flat, dim=-1, descending=True, stable=True)
    retain_num_tokens = compute_retained_tokens_count(
        tokens_per_frame=tokens_per_frame, num_frames=T, q=q
    )
    topk_indices = order[:retain_num_tokens]

    retention_mask = torch.zeros_like(dissimilarity_flat, dtype=torch.bool)
    retention_mask.index_fill_(0, topk_indices, True)
    retention_mask = retention_mask.reshape(dissimilarity.size())

    mask = retention_mask.view(-1)  # "T H W -> (T H W)"
    return mask


def compute_mrope_for_media(
    video_size_thw: torch.LongTensor,
    spatial_merge_size: int,
    tokens_per_second: float = 1.0,
    video_second_per_grid: float = 1.0,
) -> torch.Tensor:
    """
    Computes the mrope for video embeddings based on the grid dimensions.
    Computed mrope positions match original qwen 2.5 implementation,
    but positions are built for media being the first element in sequence.

    Args:
        video_size_thw: Media size (num frames, rows, cols)
        spatial_merge_size: Size reduction for rows & cols dimensions.
        tokens_per_second: Number of tokens per second.
        video_second_per_grid: Number of seconds per video.

    Returns:
        Tensor of shape `(T * H * W, 4)` where last dimension
        represents mrope positions [0:3), while the last channel
        contains value of llm_grid_w repeated for all positions.
    """
    llm_grid_t = video_size_thw[0]
    llm_grid_h = video_size_thw[1] // spatial_merge_size
    llm_grid_w = video_size_thw[2] // spatial_merge_size

    t_index = (
        (
            torch.arange(llm_grid_t)
            .view(-1, 1)
            .expand(-1, llm_grid_h * llm_grid_w)
            .mul(tokens_per_second * video_second_per_grid)
        )
        .long()
        .flatten()
    )
    h_index = (
        torch.arange(llm_grid_h)
        .view(1, -1, 1)
        .expand(llm_grid_t, -1, llm_grid_w)
        .flatten()
    )
    w_index = (
        torch.arange(llm_grid_w)
        .view(1, 1, -1)
        .expand(llm_grid_t, llm_grid_h, -1)
        .flatten()
    )
    llm_grid_w = (
        torch.tensor([llm_grid_w])
        .view(1, 1, 1)
        .expand(llm_grid_t, llm_grid_h, llm_grid_w)
        .flatten()
    )

    positions = torch.stack([t_index, h_index, w_index, llm_grid_w], dim=1)
    return positions


def recompute_mrope_positions_from_slices(
    multimodal_positions: Sequence[torch.Tensor],
    mrope_positions: torch.Tensor,
    num_computed_tokens: int,
    mm_position_slices: Sequence["MultiModalPositionSlice"],
) -> torch.Tensor:
    """按真实布局写回完整媒体相对坐标，保留已计算前缀及非媒体位置。"""
    if len(multimodal_positions) != len(mm_position_slices):
        raise ValueError("Each multimodal embedding slice needs a position layout")
    if mrope_positions.ndim != 2 or mrope_positions.shape[0] != 3:
        raise ValueError("Expected M-RoPE positions with shape (3, prompt_length)")

    positions = mrope_positions.clone()
    prompt_length = positions.shape[1]
    for local_positions, layout in zip(multimodal_positions, mm_position_slices):
        placeholder = layout.mm_position
        if not (
            0
            <= placeholder.offset
            <= placeholder.offset + placeholder.length
            <= prompt_length
        ):
            raise ValueError("Multimodal placeholder is outside the prompt")

        targets = torch.arange(layout.start, layout.end, device=positions.device)
        if placeholder.is_embed is not None:
            if placeholder.is_embed.shape != (placeholder.length,):
                raise ValueError("Multimodal embedding mask has an invalid length")
            mask = placeholder.is_embed[layout.start : layout.end].to(
                device=positions.device, dtype=torch.bool
            )
            targets = targets[mask]
        targets = targets + placeholder.offset
        if local_positions.shape != (3, targets.numel()):
            raise ValueError(
                "Multimodal position rows do not match the placeholder slice: "
                f"positions={tuple(local_positions.shape)}, "
                f"targets={targets.numel()}, offset={placeholder.offset}, "
                f"start={layout.start}, end={layout.end}"
            )
        if targets.numel() == 0:
            continue

        # 使用完整媒体的时间维原点，避免跨片重复叠加前面帧的位置跨度。
        base = mrope_positions[0, placeholder.offset]
        values = local_positions.to(device=positions.device, dtype=positions.dtype)
        writable = targets >= num_computed_tokens
        positions[:, targets[writable]] = values[:, writable] + base

    return positions


def recompute_mrope_positions(
    input_ids: torch.LongTensor,
    multimodal_positions: list[torch.Tensor],
    mrope_positions: torch.LongTensor,
    num_computed_tokens: int,
    vision_start_token_id: int,
    image_token_id: int,
    video_token_id: int,
) -> tuple[torch.LongTensor, int]:
    """
    Update part of input mrope positions.
    Original mrope_positions are computed incorrectly, so once we prune media
    tokens we should reflect this in the mrope positions for the LLM.

    This method supports chunked prefill approach where
    multimodal_embeddings are passed to LLM in chunks, so input
    multimodal_embeddings may contain zero, some or even some part of all
    multimodal_embeddings for a given prompt.

    Each multimodal_positions has 4 or 5 extra channels
    (first 3 channels correspond to the original 3 mrope positions;
    remaining channels vary by model — see below). Provided multimodal_positions
    do not reflect location of media position in sequence - they are computed
    like the media is in the 0-th position in the sequence.

    Method works as follows: it recomputes mrope_positions starting from the
    `num_computed_tokens` for `total_len_of_multimodal_embeddings` and then
    shifts all text tokens that goes after total_len_of_multimodal_embeddings.

    It also handles case when multimodal_embeddings is partial
    (e.g. one media is split into two prefill stages)

    Args:
        input_ids: (N,) All input tokens of the prompt (entire sequence).
        multimodal_positions: List of mrope positions for each media.
            If a given element is of shape (4, N), it is assumed to only describe
            positions for video / image embeddings. This is the case of e.g. Qwen2.5 VL,
            where each multimodal input is a contiguous chunk of embeddings.
            The expected channels are [t, h, w, max_width].
            If it is of shape (5, N), it is assumed to possibly describe positions for
            both video / image embeddings, as well as text embeddings. This is the case
            of e.g. Qwen3 VL, where each video inputs are comprised of individual
            frames' embeddings, interleaved with embeddings for timestamp tokens,
            and vision start / end tokens. The expected channels are
            [t, h, w, is_vision_start, is_vision].
        mrope_positions: Existing mrope positions (4, N) for entire sequence.
        num_computed_tokens: A number of computed tokens so far.
        vision_start_token_id: Token indicating start of vision media.
        image_token_id: Image token id
        video_token_id: Video token id

    Returns:
        Tuple of (mrope_positions, mrope_position_delta).
    """

    # Tensors
    positions: torch.LongTensor = typing.cast(
        torch.LongTensor, mrope_positions.clone()
    )  # (3, N)
    N = input_ids.numel()

    image_mask = input_ids.eq(image_token_id)
    video_mask = input_ids.eq(video_token_id)
    media_mask = image_mask | video_mask
    text_mask = ~media_mask

    # Early exit: no media in this chunk
    if len(multimodal_positions) == 0:
        delta = int((positions.max().item() + 1) - N) if positions.numel() else -N
        return positions, delta

    total_mm_tokens = torch.count_nonzero(media_mask)
    seen_mm_tokens = torch.count_nonzero(media_mask[:num_computed_tokens])

    # Early exit: we've updated positions for all media tokens
    # (and consequently - for all remaining text tokens)
    if seen_mm_tokens == total_mm_tokens:
        delta = int((positions.max().item() + 1) - N) if positions.numel() else -N
        return positions, delta

    vision_start_indices = (input_ids == vision_start_token_id).nonzero(as_tuple=True)[
        0
    ]

    def _get_next_media_start(
        vis_start_idx: torch.Tensor, num_computed: int
    ) -> tuple[int, int]:
        """Find the next media segment start position.

        Returns (global_mm_start, mm_embeddings_seen). Falls back to
        the first media token when no vision_start_token_id is found
        (e.g. image pruning with reduced placeholders).
        """
        candidate = vis_start_idx[vis_start_idx >= num_computed]
        if candidate.numel() > 0:
            return int(candidate[0].item()), 0
        arange = torch.arange(N, device=input_ids.device)
        media_after = (media_mask & (arange >= num_computed)).nonzero(as_tuple=True)[0]
        if media_after.numel() == 0:
            raise IndexError(
                "recompute_mrope_positions: no vision_start_token_id and no "
                "media tokens >= num_computed_tokens"
            )
        first_media = int(media_after[0].item())
        return max(0, first_media - 1), first_media - max(0, first_media - 1) - 1

    for mm_pos in multimodal_positions:
        # Each mm_pos can be a complete embedding for single media
        # or it can be a part of a single media (due to chunked prefill)

        # Cases to cover
        # - Current prefill chunk has no vision start indexes at all
        # - Vision start token appeared in previous prefill round
        # - Regular case
        has_video_tokens = False
        num_timestamp_tokens = 0
        if mm_pos.shape[0] == 5 and mm_pos.shape[1] > 0:
            # mm_pos[4, :] indicates which positions are for video embeddings.
            # If there are no video embeddings, skip timestamp adjustment.
            has_video_tokens = torch.any(mm_pos[4, :]).item()
            if has_video_tokens:
                # Channel 3 flags VISION_START tokens.  Timestamp tokens
                # precede the first VISION_START, so its index gives us the
                # exact timestamp count.  This is robust even when early
                # frames have all their video tokens pruned (which would
                # push argmax(channel 4) far into a later frame).
                first_vs = (mm_pos[3, :] == 1).nonzero(as_tuple=True)[0]
                num_timestamp_tokens = first_vs[0].item() if len(first_vs) > 0 else 0

        seen_vision_start_indices = vision_start_indices[
            vision_start_indices < num_computed_tokens
        ]

        if len(seen_vision_start_indices):
            # If we have encountered some vision start indexes,
            # then we should check the condition:
            # | --- prefill 1 ------| ---- prefill 2 ----- |
            # | TTTTTTTTTSVVVVVVVVVV|VVVVVVTTTTTTTTTTTTTTTT|
            last_vision_start_token = seen_vision_start_indices[-1]
            seem_mm_tokens_before_last_vision_start = torch.count_nonzero(
                media_mask[:last_vision_start_token]
            )
            in_the_middle_of_media = (
                seen_mm_tokens > seem_mm_tokens_before_last_vision_start
            )
            # For Qwen3 VL, we can be inside a media segment even before any
            # video tokens appear (timestamp tokens are text). If we've passed
            # the last vision_start token but haven't reached the first video
            # embedding, treat this as "in the middle of media".
            if (
                not in_the_middle_of_media
                and has_video_tokens
                and num_computed_tokens > last_vision_start_token
                and num_computed_tokens
                <= last_vision_start_token + num_timestamp_tokens + 1
            ):
                in_the_middle_of_media = True

            if in_the_middle_of_media:
                mm_embeddings_seen = (
                    seen_mm_tokens - seem_mm_tokens_before_last_vision_start
                )
                global_mm_start = last_vision_start_token
            else:
                # We have completed previous mm_embedding part and
                # ready to start a new one
                global_mm_start, mm_embeddings_seen = _get_next_media_start(
                    vision_start_indices, num_computed_tokens
                )

        else:
            # If there were no vision start indexes so far,
            # find first vision start index or fallback to first media token
            global_mm_start, mm_embeddings_seen = _get_next_media_start(
                vision_start_indices, num_computed_tokens
            )

        # Qwen3-VL's newer HF processor preserves the outer vision markers
        # while expanding the bare video token into timestamp-prefixed frame
        # blocks. Consequently, the first vision_start in input_ids may be the
        # outer wrapper rather than the first frame marker. Align the mixed
        # embedding block by its first actual video row instead; this works for
        # both the old format (no outer wrapper) and the new nested format.
        adjusted_for_timestamps = False
        first_video_row = None
        if (
            mm_pos.shape[0] == 5
            and mm_embeddings_seen == 0
            and has_video_tokens
            and num_timestamp_tokens > 0
        ):
            first_video_row = int((mm_pos[4, :] == 1).nonzero(as_tuple=True)[0][0])
            search_from = max(num_computed_tokens, global_mm_start)
            arange = torch.arange(N, device=input_ids.device)
            video_after = (video_mask & (arange >= search_from)).nonzero(as_tuple=True)[
                0
            ]
            if video_after.numel() == 0:
                raise IndexError(
                    "recompute_mrope_positions: no video token found for "
                    "timestamp-prefixed Qwen3-VL media block"
                )
            local_start = int(video_after[0].item()) - first_video_row
            adjusted_for_timestamps = True

        # Offset calculation depends on whether we aligned a timestamp-prefixed block.
        if adjusted_for_timestamps:
            # Start from the position immediately before the first timestamp.
            base = (
                positions[-1, local_start - 1] + 1
                if local_start > 0
                else positions.new_tensor(0)
            )
        else:
            # Original logic: start after vision_start_token
            base = positions[-1, global_mm_start] + 1
            local_start = global_mm_start + 1 + mm_embeddings_seen

        local_end = local_start + mm_pos.shape[1]
        if not (0 <= local_start <= local_end <= N):
            raise RuntimeError(
                f"recompute_mrope_positions: position slice out of bounds. "
                f"local_start={local_start}, local_end={local_end}, N={N}, "
                f"mm_pos.shape={list(mm_pos.shape)}, "
                f"global_mm_start={global_mm_start}, "
                f"mm_embeddings_seen={mm_embeddings_seen}, "
                f"adjusted_for_timestamps={adjusted_for_timestamps}, "
                f"num_timestamp_tokens={num_timestamp_tokens}, "
                f"first_video_row={first_video_row}, "
                f"has_video_tokens={has_video_tokens}, "
                f"num_computed_tokens={num_computed_tokens}, "
                f"positions.shape={list(positions.shape)}, "
                f"vision_start_indices={vision_start_indices.tolist()}, "
                f"total_mm_tokens={total_mm_tokens}, "
                f"seen_mm_tokens={seen_mm_tokens}, "
                f"media_mask.sum()={media_mask.sum().item()}, "
                f"input_ids[:20]={input_ids[:20].tolist()}, "
                f"len(multimodal_positions)={len(multimodal_positions)}"
            )
        positions[:, local_start:local_end] = mm_pos[0:3] + base

        # For Qwen3 VL (5-channel), use the maximum position reached across
        # all tokens (both video and text) in all dimensions (t, h, w).
        # For Qwen2.5 VL (4-channel), mm_pos[3, 0] is the max width.
        if mm_pos.shape[0] == 5:
            offset = mm_pos[0:3, :].max() + base + 1
        else:
            offset = mm_pos[3, 0] + base

        text_pos_sum = torch.cumsum(text_mask[local_end:].long(), dim=0)

        positions[:, local_end:N] = text_pos_sum + offset - 1

        # Include distance to the next vision start token
        num_computed_tokens += mm_pos.shape[1]

    mrope_positions_delta = (positions.max() + 1 - N).item()
    return positions, mrope_positions_delta
