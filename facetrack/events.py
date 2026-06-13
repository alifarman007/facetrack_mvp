"""Recognition-event logging with per-identity cooldown debouncing.

TEMPORARY DESIGN NOTE: the time-based cooldown below is a Phase 2 stand-in.
Phase 3 replaces it with tracker-based debouncing (one event per ByteTrack
track), which handles people lingering in frame, multiple simultaneous
unknowns, and brief occlusions far better than any timer can. Do not extend
this mechanism - replace it.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Callable

from sqlalchemy.orm import Session, sessionmaker

from facetrack.core.engine import RecognitionResult
from facetrack.db.models import utcnow
from facetrack.db.repo import insert_event

logger = logging.getLogger(__name__)

UNKNOWN_KEY = "__unknown__"
WRITE_FAILURE_BACKOFF_SECONDS = 3.0


class EventDebouncer:
    """Suppress repeat events for the same identity within a cooldown window.

    Keys are person_id strings; all unknown faces share one key per debouncer
    (one debouncer per camera), so an unidentified person produces at most one
    event per window per camera. In-memory only - restarting the process
    resets the windows.
    """

    def __init__(
        self,
        cooldown_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cooldown_seconds = float(cooldown_seconds)
        self._clock = clock
        self._last_logged: dict[str, float] = {}

    def now(self) -> float:
        """The debouncer's clock (shared with EventLogger's failure backoff)."""
        return self._clock()

    def should_log(self, key: str) -> bool:
        """True (and the window restarts) if ``key`` is outside its cooldown."""
        now = self._clock()
        last = self._last_logged.get(key)
        if last is not None and (now - last) < self.cooldown_seconds:
            return False
        self._last_logged[key] = now
        return True

    def peek(self, key: str) -> float | None:
        """Current stamp for ``key`` (None if never logged) - for restore()."""
        return self._last_logged.get(key)

    def restore(self, key: str, last: float | None) -> None:
        """Undo a should_log() stamp after a failed write so the next frame retries."""
        if last is None:
            self._last_logged.pop(key, None)
        else:
            self._last_logged[key] = last


class EventLogger:
    """Writes debounced recognition events for ONE camera.

    Each event is committed in its own short transaction (the cooldown keeps
    rates human-scale). A database hiccup logs a warning, restores the
    cooldown stamp (a write that never happened must not consume the window),
    and backs off briefly before retrying - so a transient outage delays an
    event instead of silently losing it, without hammering the DB every frame.
    """

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        camera_id: uuid.UUID,
        debouncer: EventDebouncer,
    ) -> None:
        self._session_factory = session_factory
        self._camera_id = camera_id
        self._debouncer = debouncer
        self._retry_after = 0.0  # clock deadline set after a failed write

    def log_results(self, results: list[RecognitionResult]) -> int:
        """Insert events for the recognitions that pass the cooldown; returns count."""
        written = 0
        for result in results:
            key = result.person_id if result.person_id is not None else UNKNOWN_KEY
            now = self._debouncer.now()
            if now < self._retry_after:
                continue  # recent write failure: don't retry every frame
            previous_stamp = self._debouncer.peek(key)
            if not self._debouncer.should_log(key):
                continue
            try:
                with self._session_factory() as session:
                    insert_event(
                        session,
                        camera_id=self._camera_id,
                        person_id=uuid.UUID(result.person_id)
                        if result.person_id
                        else None,
                        similarity=float(result.similarity),
                        captured_at=utcnow(),
                    )
                    session.commit()
                written += 1
                logger.info(
                    "Event logged: %s (similarity %.2f)", result.name, result.similarity
                )
            except Exception:
                # Don't charge the cooldown for a write that never happened.
                self._debouncer.restore(key, previous_stamp)
                self._retry_after = now + WRITE_FAILURE_BACKOFF_SECONDS
                logger.warning(
                    "Failed to write recognition event for %s - retrying after %.0fs",
                    result.name,
                    WRITE_FAILURE_BACKOFF_SECONDS,
                    exc_info=True,
                )
        return written
