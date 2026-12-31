import atexit
import copy
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import torch
from transformers.image_processing_backends import TorchvisionBackend
from transformers.image_utils import SizeDict
from transformers.models.qwen3_vl import Qwen3VLVideoProcessor
from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize


@lru_cache(maxsize=None)
def _resize_executor(workers: int) -> ThreadPoolExecutor:
    executor = ThreadPoolExecutor(max_workers=workers)
    atexit.register(executor.shutdown)
    return executor


class ParallelQwen3VLVideoProcessor(Qwen3VLVideoProcessor):
    def __init__(self, mm_resize_num_workers: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.mm_resize_num_workers = mm_resize_num_workers

    def resize(
        self,
        videos,
        size,
        resample,
        factor,
        temporal_factor,
        cap_pixels_per_frame=None,
        **kwargs,
    ):
        workers = self.mm_resize_num_workers
        num_frames = videos.shape[1]
        if workers == 1 or videos.device.type != "cpu" or num_frames < workers:
            return super().resize(
                videos, size, resample, factor, temporal_factor,
                cap_pixels_per_frame=cap_pixels_per_frame, **kwargs,
            )
        if not size.shortest_edge or not size.longest_edge:
            raise ValueError(
                "size must contain nonzero shortest_edge and longest_edge"
            )
        max_pixels = size.longest_edge
        if cap_pixels_per_frame:
            frame_cap = self.max_video_tokens * factor * factor
            pixels_per_frame = max(
                min(frame_cap, size.longest_edge // num_frames),
                int(size.shortest_edge * 1.05),
            )
            max_pixels = pixels_per_frame * num_frames
        # The full clip determines resolution, not each chunk's frame count.
        height, width = smart_resize(
            num_frames=num_frames,
            height=videos.shape[-2],
            width=videos.shape[-1],
            temporal_factor=temporal_factor,
            factor=factor,
            min_pixels=size.shortest_edge,
            max_pixels=max_pixels,
        )
        if (height, width) == tuple(videos.shape[-2:]):
            return videos
        target = SizeDict(height=height, width=width)
        chunk_size = (num_frames + workers - 1) // workers

        def resize_chunk(start):
            return TorchvisionBackend.resize(
                self,
                videos[:, start : start + chunk_size],
                size=target,
                resample=resample,
                **kwargs,
            )

        parts = list(
            _resize_executor(workers).map(
                resize_chunk, range(0, num_frames, chunk_size)
            )
        )
        return torch.cat(parts, dim=1)


@lru_cache(maxsize=8)
def parallel_qwen3_vl_processor(processor, workers: int):
    result = copy.copy(processor)
    result.video_processor = ParallelQwen3VLVideoProcessor.from_dict(
        processor.video_processor.to_dict()
    )
    result.video_processor.mm_resize_num_workers = workers
    return result
