"""CaptureThread tests with scripted sources - no cameras, no real sleeping."""

from __future__ import annotations

import numpy as np
import pytest

from facetrack.config import CaptureSettings
from facetrack.service.capture import CameraHealth, CaptureThread


def frame(value: int) -> np.ndarray:
    return np.full((4, 4, 3), value, dtype=np.uint8)


class ScriptedSource:
    """Delivers a fixed list of frames, then fails every read."""

    def __init__(self, frames: list[np.ndarray], opened: bool = True) -> None:
        self._frames = list(frames)
        self._opened = opened

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        if self._frames:
            return True, self._frames.pop(0)
        return False, None

    def release(self) -> None:
        pass


def make_thread(sources, settings=None, is_file=False, sleeper=None):
    """CaptureThread whose open_fn pops scripted sources; stops when exhausted."""
    queue = list(sources)

    def open_fn(_source):
        if not queue:
            thread.stop()  # script exhausted - end the loop
            return ScriptedSource([], opened=False)
        return queue.pop(0)

    thread = CaptureThread(
        "test-cam",
        0,
        settings or CaptureSettings(reconnect_base_seconds=2, reconnect_max_seconds=60),
        is_file=is_file,
        open_fn=open_fn,
        sleeper=sleeper or (lambda seconds: None),
    )
    return thread


def test_backoff_sequence_is_exponential_and_capped() -> None:
    delays: list[float] = []

    def sleeper(seconds: float) -> None:
        delays.append(seconds)
        if len(delays) >= 7:
            thread.stop()

    never_opens = [ScriptedSource([], opened=False) for _ in range(10)]
    thread = make_thread(never_opens, sleeper=sleeper)
    thread._run_loop()

    assert delays[:7] == [2, 4, 8, 16, 32, 60, 60]  # capped at reconnect_max


def test_backoff_resets_after_successful_connection() -> None:
    delays: list[float] = []

    def sleeper(seconds: float) -> None:
        delays.append(seconds)
        if len(delays) >= 3:
            thread.stop()

    sources = [
        ScriptedSource([], opened=False),  # fail -> 2s
        ScriptedSource([], opened=False),  # fail -> 4s
        ScriptedSource([frame(1)] * 6),  # connects, delivers, then read-fails -> DOWN
        ScriptedSource([], opened=False),  # the reset backoff -> 2s again
    ]
    thread = make_thread(sources, sleeper=sleeper)
    thread._run_loop()

    assert delays[:3] == [2, 4, 2]


def test_health_transitions_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    import logging

    sources = [ScriptedSource([], opened=False), ScriptedSource([frame(1)] * 10)]

    def sleeper(seconds: float) -> None:
        pass

    thread = make_thread(sources, sleeper=sleeper)

    # Stop once UP is reached: hook the publish path.
    original_publish = thread._publish

    def publish_and_stop(f) -> None:
        original_publish(f)
        thread.stop()

    thread._publish = publish_and_stop
    with caplog.at_level(logging.INFO, logger="facetrack.service.capture"):
        thread._run_loop()

    transitions = [r.message for r in caplog.records if "->" in r.message]
    assert any("connecting -> reconnecting" in t for t in transitions)
    assert any("reconnecting -> up" in t for t in transitions)


def test_consumer_sees_only_the_latest_frame() -> None:
    frames = [frame(i) for i in range(1, 6)]
    thread = make_thread([ScriptedSource(frames)], is_file=True)
    thread._run_loop()  # file source: publishes all 5, then ENDED

    assert thread.ended
    result = thread.wait_for_frame(0, timeout=0.1)
    assert result is not None
    sequence, latest = result
    assert sequence == 5  # frames 1-4 were dropped, only the newest is kept
    assert latest[0, 0, 0] == 5


def test_file_source_ends_without_reconnect() -> None:
    delays: list[float] = []
    thread = make_thread(
        [ScriptedSource([frame(1)])], is_file=True, sleeper=lambda s: delays.append(s)
    )
    thread._run_loop()

    assert thread.health is CameraHealth.ENDED
    assert delays == []  # no backoff for files


def test_wait_for_frame_times_out_cleanly() -> None:
    thread = make_thread([])
    assert thread.wait_for_frame(0, timeout=0.05) is None


def test_backoff_does_not_overflow_after_long_outage() -> None:
    """attempt 1024 used to raise OverflowError and kill the thread (~17h)."""
    delays: list[float] = []
    thread = make_thread([], sleeper=delays.append)
    for attempt in (1023, 1024, 10_000_000):
        thread._reconnect_attempt = attempt
        thread._backoff()  # must not raise
        assert delays[-1] == thread.settings.reconnect_max_seconds


def test_backoff_escalates_when_source_opens_but_never_delivers() -> None:
    """Open-OK-but-no-frames must NOT reset the counter (broken RTSP stream,
    webcam grabbed by another app) - backoff escalates, no UP/DOWN flapping."""
    delays: list[float] = []

    def sleeper(seconds: float) -> None:
        delays.append(seconds)
        if len(delays) >= 8:
            thread.stop()

    class OpensButNeverDelivers:
        def isOpened(self) -> bool:
            return True

        def read(self):
            return False, None

        def release(self) -> None:
            pass

    sources = [OpensButNeverDelivers() for _ in range(20)]
    thread = make_thread(sources, sleeper=sleeper)
    thread._run_loop()

    assert delays[:8] == [2, 4, 8, 16, 32, 60, 60, 60]
    assert thread.health is not CameraHealth.UP  # never claimed UP without a frame


def test_crashed_capture_reaches_terminal_failed_state() -> None:
    """A capture crash must leave the camera FINISHED so the worker exits
    instead of polling a dead thread forever."""

    def exploding_open(_source):
        raise RuntimeError("boom")

    thread = CaptureThread(
        "crash-cam", 0, CaptureSettings(), open_fn=exploding_open, sleeper=lambda s: None
    )
    thread.run()  # runs the crash path synchronously

    assert thread.health is CameraHealth.FAILED
    assert thread.finished
    assert thread.wait_for_frame(0, timeout=0.05) is None


def test_network_timeout_constants_exist_in_cv2() -> None:
    """open_cv2_source relies on these (OpenCV >= 4.5 ffmpeg backend)."""
    import cv2

    assert hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC")
    assert hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC")
    assert hasattr(cv2, "CAP_FFMPEG")
