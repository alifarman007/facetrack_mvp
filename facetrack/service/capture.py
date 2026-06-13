"""Latest-frame-only capture threads with auto-reconnect.

Each camera gets one CaptureThread. It reads as fast as the source delivers
and keeps ONLY the newest frame - stale frames are dropped, which is critical
for RTSP where OS/ffmpeg buffering otherwise grows latency unboundedly.

Network sources reconnect with exponential backoff
(reconnect_base_seconds * 2^n, capped at reconnect_max_seconds). ``file``
sources play once and end. Health transitions (UP/DOWN/RECONNECTING) are
logged at INFO.
"""

from __future__ import annotations

import logging
import threading
import time
from enum import Enum
from typing import Any, Callable, Protocol

import numpy as np

from facetrack.config import CaptureSettings

logger = logging.getLogger(__name__)

_READ_FAILURES_BEFORE_DOWN = 5  # tolerate transient decode hiccups


class CameraHealth(str, Enum):
    CONNECTING = "connecting"
    UP = "up"
    DOWN = "down"
    RECONNECTING = "reconnecting"
    ENDED = "ended"  # file sources only
    FAILED = "failed"  # capture thread crashed - camera dead until restart


class VideoSource(Protocol):
    def isOpened(self) -> bool: ...
    def read(self) -> tuple[bool, Any]: ...
    def release(self) -> None: ...


_NETWORK_TIMEOUT_MS = 10_000


def open_cv2_source(source: int | str) -> VideoSource:
    import cv2

    if isinstance(source, str) and source.lower().startswith(
        ("rtsp://", "rtsps://", "http://", "https://")
    ):
        # Without timeouts, ffmpeg's open()/read() can block for minutes on a
        # stalled connection - the camera would freeze with health stuck UP
        # and stop() could not interrupt the blocked call.
        return cv2.VideoCapture(
            source,
            cv2.CAP_FFMPEG,
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                _NETWORK_TIMEOUT_MS,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                _NETWORK_TIMEOUT_MS,
            ],
        )
    return cv2.VideoCapture(source)


def resolve_capture_source(source: str) -> int | str:
    """DB camera.source string -> cv2.VideoCapture argument."""
    return int(source) if source.strip().isdigit() else source


class CaptureThread(threading.Thread):
    """Owns one video source; exposes the newest frame to exactly one consumer."""

    def __init__(
        self,
        camera_name: str,
        source: int | str,
        settings: CaptureSettings,
        *,
        is_file: bool = False,
        open_fn: Callable[[int | str], VideoSource] = open_cv2_source,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        super().__init__(name=f"capture-{camera_name}", daemon=True)
        self.camera_name = camera_name
        self.source = source
        self.settings = settings
        self.is_file = is_file
        self._open_fn = open_fn
        self._clock = clock
        self._stop_event = threading.Event()
        # interruptible sleep so stop() never waits out a long backoff
        self._sleeper = sleeper or (lambda seconds: self._stop_event.wait(seconds))

        self._condition = threading.Condition()
        self._frame: np.ndarray | None = None
        self._sequence = 0
        self._health = CameraHealth.CONNECTING
        self._reconnect_attempt = 0
        self._last_frame_at: float | None = None

    # -------------------------------------------------------------- consumer

    @property
    def health(self) -> CameraHealth:
        return self._health

    @property
    def ended(self) -> bool:
        return self._health is CameraHealth.ENDED

    @property
    def finished(self) -> bool:
        """Terminal: no more frames will ever arrive (file EOF or crash)."""
        return self._health in (CameraHealth.ENDED, CameraHealth.FAILED)

    @property
    def last_frame_age(self) -> float | None:
        """Seconds since the most recent frame arrived (None: never)."""
        if self._last_frame_at is None:
            return None
        return self._clock() - self._last_frame_at

    def wait_for_frame(
        self, last_sequence: int, timeout: float
    ) -> tuple[int, np.ndarray] | None:
        """Block until a frame newer than ``last_sequence`` arrives, or timeout.

        Returns (sequence, frame) - always the NEWEST frame, never a backlog.
        """
        deadline = self._clock() + timeout
        with self._condition:
            while self._sequence <= last_sequence:
                remaining = deadline - self._clock()
                if remaining <= 0 or self._stop_event.is_set() or self.finished:
                    return None
                self._condition.wait(remaining)
            return self._sequence, self._frame

    def stop(self) -> None:
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()

    # --------------------------------------------------------------- thread

    def run(self) -> None:  # pragma: no cover - exercised via _run_loop in tests
        try:
            self._run_loop()
        except Exception:
            # Terminal FAILED (not DOWN): the loop is gone, so the paired
            # worker must stop polling instead of waiting forever for frames.
            logger.exception("[%s] capture thread crashed - camera dead until "
                             "service restart", self.camera_name)
            self._set_health(CameraHealth.FAILED)
        finally:
            with self._condition:
                self._condition.notify_all()

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            capture = self._open_fn(self.source)
            if not capture.isOpened():
                capture.release()
                if self.is_file:
                    logger.error("[%s] could not open file source", self.camera_name)
                    self._set_health(CameraHealth.ENDED)
                    return
                self._backoff()
                continue

            failures = 0
            delivered = False
            while not self._stop_event.is_set():
                grabbed, frame = capture.read()
                if grabbed and frame is not None:
                    if not delivered:
                        # UP (and backoff reset) only once a frame actually
                        # arrives: a source that opens but never delivers
                        # (broken RTSP handshake, webcam grabbed by another
                        # app) must keep escalating backoff, not flap UP/DOWN
                        # while hammering the camera at the base delay.
                        delivered = True
                        self._reconnect_attempt = 0
                        self._set_health(CameraHealth.UP)
                    failures = 0
                    self._publish(frame)
                    continue
                if self.is_file:
                    capture.release()
                    logger.info("[%s] file source finished", self.camera_name)
                    self._set_health(CameraHealth.ENDED)
                    return
                failures += 1
                if failures >= _READ_FAILURES_BEFORE_DOWN:
                    break
            capture.release()
            if self._stop_event.is_set():
                return
            self._set_health(CameraHealth.DOWN)
            self._backoff()
        # loop exited via stop()

    # -------------------------------------------------------------- internal

    def _publish(self, frame: np.ndarray) -> None:
        with self._condition:
            self._frame = frame
            self._sequence += 1
            self._last_frame_at = self._clock()
            self._condition.notify_all()

    def _backoff(self) -> None:
        # 2**attempt is an unbounded int; at attempt 1024 the float multiply
        # raises OverflowError and kills the thread (~17h of continuous
        # downtime at defaults). Clamp the exponent - the delay hits
        # reconnect_max_seconds long before 2**30 for any sane base.
        exponent = min(self._reconnect_attempt, 30)
        delay = min(
            self.settings.reconnect_base_seconds * (2**exponent),
            self.settings.reconnect_max_seconds,
        )
        self._reconnect_attempt += 1
        self._set_health(CameraHealth.RECONNECTING)
        logger.info(
            "[%s] reconnecting in %.1fs (attempt %d)",
            self.camera_name,
            delay,
            self._reconnect_attempt,
        )
        self._sleeper(delay)

    def _set_health(self, health: CameraHealth) -> None:
        if health is self._health:
            return
        logger.info("[%s] camera %s -> %s", self.camera_name, self._health.value, health.value)
        self._health = health
        if health in (CameraHealth.ENDED, CameraHealth.FAILED):
            with self._condition:
                self._condition.notify_all()
