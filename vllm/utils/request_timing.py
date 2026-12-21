# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lightweight per-request timing for stages outside engine metrics.

Enabled by ``VLLM_REQUEST_TIMING_LOG=1``. Records API-process wall-clock
stages (HTTP body parse, rendering, video read/decode, multimodal
preprocessing, response building) that engine per-request metrics do not
cover, logs a single summary line per request, and injects the snapshot into
the non-streaming chat completion response body under ``request_timing``.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, TypeVar

from vllm import envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Receive, Scope, Send

logger = init_logger(__name__)

_F = TypeVar("_F", bound=Callable[..., Any])

_INSTRUMENTED_PATHS = ("/v1/chat/completions",)

# Disjoint stages; video_* stages are subsets of chat_parse.
_DISJOINT_STAGES = (
    "http_recv_parse",
    "chat_parse",
    "tokenize",
    "mm_preprocess",
    "response_build",
)


class RequestTimer:
    def __init__(self, request_id: str | None = None) -> None:
        self.start = time.perf_counter()
        self.request_id = request_id
        self.stages: dict[str, float] = {}
        self._lock = threading.Lock()
        self._http_recv_done = False
        self.response_build_start: float | None = None
        self.engine_span: float = 0.0
        self.body_built_ts: float | None = None
        self.body_snapshot: dict[str, float] | None = None
        self._logged = False

    def add(self, stage: str, elapsed: float) -> None:
        with self._lock:
            self.stages[stage] = self.stages.get(stage, 0.0) + elapsed

    def mark_http_recv_done(self) -> None:
        with self._lock:
            if self._http_recv_done:
                return
            self._http_recv_done = True
            self.stages["http_recv_parse"] = time.perf_counter() - self.start

    def mark_response_build_start(self) -> None:
        self.response_build_start = time.perf_counter()

    def note_engine_metrics(self, metrics: Any) -> None:
        if metrics is None:
            return
        end = getattr(metrics, "last_token_ts", 0.0) or 0.0
        start = getattr(metrics, "queued_ts", 0.0) or 0.0
        if start <= 0:
            start = getattr(metrics, "scheduled_ts", 0.0) or 0.0
        if end > 0 and start > 0 and end >= start:
            self.engine_span = end - start

    def build_body_snapshot(self) -> dict[str, float]:
        now = time.perf_counter()
        if self.response_build_start is not None:
            self.add("response_build", now - self.response_build_start)
            self.response_build_start = None
        with self._lock:
            stages = dict(self.stages)
        total = now - self.start
        accounted = sum(stages.get(name, 0.0) for name in _DISJOINT_STAGES)
        unaccounted = total - accounted - self.engine_span
        snapshot = {
            "total_s": round(total, 4),
            "http_recv_parse_s": round(stages.get("http_recv_parse", 0.0), 4),
            "chat_parse_s": round(stages.get("chat_parse", 0.0), 4),
            "video_load_s": round(stages.get("video_load", 0.0), 4),
            "video_read_s": round(stages.get("video_read", 0.0), 4),
            "video_decode_s": round(stages.get("video_decode", 0.0), 4),
            "tokenize_s": round(stages.get("tokenize", 0.0), 4),
            "mm_preprocess_s": round(stages.get("mm_preprocess", 0.0), 4),
            "response_build_s": round(stages.get("response_build", 0.0), 4),
            "unaccounted_s": round(max(unaccounted, 0.0), 4),
        }
        self.body_built_ts = now
        self.body_snapshot = snapshot
        return snapshot

    def log_summary(self) -> None:
        if self._logged:
            return
        self._logged = True
        now = time.perf_counter()
        snapshot = self.body_snapshot
        if snapshot is None:
            snapshot = self.build_body_snapshot()
        record: dict[str, Any] = {
            "pid": os.getpid(),
            "request_id": self.request_id,
            **snapshot,
            "http_total_s": round(now - self.start, 4),
            "serialize_send_s": (
                round(now - self.body_built_ts, 4)
                if self.body_built_ts is not None
                else 0.0
            ),
        }
        logger.info("[REQ_TIMING] %s", json.dumps(record, ensure_ascii=False))


_current_timer: ContextVar[RequestTimer | None] = ContextVar(
    "vllm_request_timing", default=None
)


def current_timer() -> RequestTimer | None:
    return _current_timer.get()


def mark_http_recv_done() -> None:
    timer = _current_timer.get()
    if timer is not None:
        timer.mark_http_recv_done()


def set_request_id(request_id: str) -> None:
    timer = _current_timer.get()
    if timer is not None:
        timer.request_id = request_id


@contextlib.contextmanager
def stage(name: str) -> Iterator[None]:
    timer = _current_timer.get()
    if timer is None:
        yield
        return
    start = time.perf_counter()
    try:
        yield
    finally:
        timer.add(name, time.perf_counter() - start)


def record_video_io(read_s: float, decode_s: float) -> None:
    timer = _current_timer.get()
    if timer is None:
        return
    timer.add("video_read", read_s)
    timer.add("video_decode", decode_s)


def mark_response_build_start() -> None:
    timer = _current_timer.get()
    if timer is not None:
        timer.mark_response_build_start()


def note_engine_metrics(metrics: Any) -> None:
    timer = _current_timer.get()
    if timer is not None:
        timer.note_engine_metrics(metrics)


def inject_into_body(content: dict[str, Any]) -> None:
    timer = _current_timer.get()
    if timer is not None:
        content["request_timing"] = timer.build_body_snapshot()


def bind_timer_context(func: _F) -> _F:
    """Capture the current request timer so worker threads can record stages."""
    timer = _current_timer.get()
    if timer is None:
        return func

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        token = _current_timer.set(timer)
        try:
            return func(*args, **kwargs)
        finally:
            _current_timer.reset(token)

    return wrapper  # type: ignore[return-value]


class RequestTimingMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or not envs.VLLM_REQUEST_TIMING_LOG
            or scope.get("path", "") not in _INSTRUMENTED_PATHS
        ):
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers") or [])
        raw_request_id = headers.get(b"x-request-id")
        timer = RequestTimer(
            request_id=raw_request_id.decode("latin-1") if raw_request_id else None
        )
        token = _current_timer.set(timer)
        try:
            await self.app(scope, receive, send)
        finally:
            timer.log_summary()
            _current_timer.reset(token)
