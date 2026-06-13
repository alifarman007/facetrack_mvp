"""FrameHub: annotated frames for browser live view, with viewer refcounts.

Workers ask ``wants(camera)`` before annotating - with zero connected viewers
the entire annotate+push path is skipped, so idle live view costs nothing.
JPEG encoding happens in the streaming endpoint, never here.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class _CameraSlot:
    condition: threading.Condition = field(default_factory=threading.Condition)
    frame: np.ndarray | None = None
    sequence: int = 0
    viewers: int = 0


class FrameHub:
    """Per-camera latest annotated frame; satisfies the worker FrameSink protocol."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._lock = threading.Lock()
        self._slots: dict[str, _CameraSlot] = {}
        self._clock = clock

    def _slot(self, camera_name: str) -> _CameraSlot:
        with self._lock:
            slot = self._slots.get(camera_name)
            if slot is None:
                slot = self._slots[camera_name] = _CameraSlot()
            return slot

    # ------------------------------------------------------- worker side

    def wants(self, camera_name: str) -> bool:
        return self._slot(camera_name).viewers > 0

    def push(self, camera_name: str, frame: np.ndarray) -> None:
        slot = self._slot(camera_name)
        with slot.condition:
            slot.frame = frame
            slot.sequence += 1
            slot.condition.notify_all()

    # ------------------------------------------------------- viewer side

    def register_viewer(self, camera_name: str) -> None:
        slot = self._slot(camera_name)
        with slot.condition:
            slot.viewers += 1

    def unregister_viewer(self, camera_name: str) -> None:
        slot = self._slot(camera_name)
        with slot.condition:
            slot.viewers = max(0, slot.viewers - 1)
            if slot.viewers == 0:
                slot.frame = None  # free the last frame when nobody watches

    def latest(self, camera_name: str, last_sequence: int) -> tuple[int, np.ndarray] | None:
        """Non-blocking newest frame newer than last_sequence (async streaming)."""
        slot = self._slot(camera_name)
        with slot.condition:
            if slot.sequence > last_sequence and slot.frame is not None:
                return slot.sequence, slot.frame
            return None
