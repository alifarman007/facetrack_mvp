"""Timed camera-source probe, shared by `facetrack camera test` and the API."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from facetrack.service.capture import open_cv2_source, resolve_capture_source


@dataclass(frozen=True, slots=True)
class ProbeResult:
    ok: bool
    message: str
    width: int = 0
    height: int = 0
    fps: float = 0.0
    first_frame_seconds: float = 0.0
    frames_read: int = 0
    duration: float = 0.0


def probe_source(
    source: str,
    duration: float = 5.0,
    on_frame: Callable[[object], bool] | None = None,
) -> ProbeResult:
    """Open a source, read frames for ``duration`` seconds, measure FPS.

    ``on_frame`` (CLI --show) gets each frame; returning False stops early.
    Note: a webcam already owned by the running service cannot be opened a
    second time on Windows - the probe then reports "could not open".
    """
    started = time.perf_counter()
    capture = open_cv2_source(resolve_capture_source(source))
    if not capture.isOpened():
        return ProbeResult(
            ok=False,
            message=f"could not open source '{source}' (busy or unreachable - is the "
            "service using this camera?)",
        )
    try:
        grabbed, frame = capture.read()
        first_latency = time.perf_counter() - started
        if not grabbed or frame is None:
            return ProbeResult(
                ok=False,
                message=f"source '{source}' opened but delivered no frame",
                first_frame_seconds=first_latency,
            )
        height, width = frame.shape[:2]

        frames = 0
        stalled = False
        probe_started = time.perf_counter()
        while time.perf_counter() - probe_started < duration:
            grabbed, frame = capture.read()
            if not grabbed:
                stalled = True
                break
            frames += 1
            if on_frame is not None and not on_frame(frame):
                break
        elapsed = max(time.perf_counter() - probe_started, 1e-6)
    finally:
        capture.release()

    if stalled:
        return ProbeResult(
            ok=False,
            message=f"stream stopped delivering after {frames} frame(s) ({elapsed:.1f}s in)",
            width=width,
            height=height,
            frames_read=frames,
            first_frame_seconds=first_latency,
            duration=elapsed,
        )
    return ProbeResult(
        ok=True,
        message="source OK",
        width=width,
        height=height,
        fps=frames / elapsed,
        first_frame_seconds=first_latency,
        frames_read=frames,
        duration=elapsed,
    )
