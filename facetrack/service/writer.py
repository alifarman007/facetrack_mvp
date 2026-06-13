"""Single event-writer thread: the only thread that touches SQLAlchemy.

Camera workers enqueue EventJobs; this thread applies the SECONDARY
per-person+camera cooldown (tracker debouncing is the primary mechanism) and
commits each event in its own short transaction.

Phase 2 invariant preserved: a failed write never consumes a cooldown window -
the stamp is recorded only after a successful commit, and failed jobs are
retried with a short backoff (bounded attempts) instead of being dropped.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from sqlalchemy.orm import Session, sessionmaker

from facetrack.db.repo import insert_event

logger = logging.getLogger(__name__)

_SENTINEL = object()
RETRY_BACKOFF_SECONDS = 3.0
MAX_WRITE_ATTEMPTS = 5


@dataclass(frozen=True, slots=True)
class EventJob:
    """One recognition/presence event to persist."""

    camera_id: uuid.UUID
    person_id: str | None
    similarity: float
    captured_at: datetime
    is_spoof: bool | None
    track_id: int | None
    meta: dict[str, Any] = field(default_factory=dict)


class EventWriter(threading.Thread):
    """Queue-fed DB writer with secondary cooldown and shutdown flush."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        cooldown_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(name="event-writer", daemon=True)
        self._session_factory = session_factory
        self.cooldown_seconds = float(cooldown_seconds)
        self._clock = clock
        self._queue: queue.Queue[Any] = queue.Queue()
        # Guards the _closed flag vs queue.put TOCTOU (a job passing the guard
        # must be enqueued AHEAD of the shutdown sentinel) and makes dropped
        # increments atomic across worker threads + the writer thread.
        self._lock = threading.Lock()
        # Cooldown key includes is_spoof: a SPOOF alert must never suppress
        # (or be suppressed by) a genuine CONFIRMED event for the same person.
        self._last_written: dict[tuple[uuid.UUID, str, bool | None], float] = {}
        self._retries: list[tuple[float, int, EventJob]] = []  # (due_at, attempt, job)
        self._closed = False
        self.written = 0
        self.suppressed = 0
        self.dropped = 0

    # -------------------------------------------------------------- producers

    def submit(self, job: EventJob) -> None:
        with self._lock:
            if not self._closed:
                self._queue.put(job)
                return
            # A worker that outlived its join timeout is feeding a stopped
            # writer - count it as lost instead of growing a dead queue.
            self.dropped += 1
        logger.warning(
            "Event for track %s submitted after writer shutdown - dropped",
            job.track_id,
        )

    def shutdown(self, timeout: float = 10.0) -> None:
        """Flush the queue (and due retries) and stop the thread."""
        with self._lock:
            # Under the lock with submit(): any job that passed the guard is
            # already in the queue ahead of this sentinel (FIFO), so the
            # drain processes it - no event can strand uncounted.
            self._closed = True
            self._queue.put(_SENTINEL)
        if self.ident is not None:  # never-started writer: nothing to join
            self.join(timeout=timeout)
        if self.is_alive():
            logger.warning("Event writer did not flush within %.0fs", timeout)

    # ----------------------------------------------------------------- thread

    def run(self) -> None:
        draining = False
        while True:
            self._process_due_retries(final=False)
            try:
                item = self._queue.get(timeout=0.25)
            except queue.Empty:
                if draining and not self._retries:
                    break
                continue
            if item is _SENTINEL:
                draining = True
                # Flush: everything already enqueued, then one last retry pass.
                while True:
                    try:
                        job = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if job is not _SENTINEL:
                        self._handle(job, attempt=1)
                self._process_due_retries(final=True)
                # Anything re-queued by failures DURING the final pass is lost:
                # count it so the summary never claims zero loss falsely.
                if self._retries:
                    with self._lock:
                        self.dropped += len(self._retries)
                    logger.warning(
                        "%d event(s) still failing at shutdown - dropped",
                        len(self._retries),
                    )
                    self._retries.clear()
                break
            self._handle(item, attempt=1)
        logger.info(
            "Event writer stopped: %d written, %d suppressed (secondary cooldown), %d dropped",
            self.written,
            self.suppressed,
            self.dropped,
        )

    # --------------------------------------------------------------- internal

    def _handle(self, job: EventJob, attempt: int) -> None:
        if job.person_id:
            key = (job.camera_id, job.person_id, job.is_spoof)
        elif job.is_spoof:
            # Person-less spoof (face matched nobody): the worker throttles
            # only UNKNOWN/presence, so without this key fragmented spoof
            # tracks (photo waved in and out of frame) write unboundedly.
            # "__anonymous__" cannot collide with real person_ids (UUIDs).
            key = (job.camera_id, "__anonymous__", True)
        else:
            key = None  # UNKNOWN/presence: per-camera worker throttle applies
        now = self._clock()
        if key is not None:
            last = self._last_written.get(key)
            if last is not None and (now - last) < self.cooldown_seconds:
                self.suppressed += 1
                logger.debug(
                    "Secondary cooldown suppressed event for person %s (track %s)",
                    job.person_id,
                    job.track_id,
                )
                return
        try:
            with self._session_factory() as session:
                insert_event(
                    session,
                    camera_id=job.camera_id,
                    person_id=uuid.UUID(job.person_id) if job.person_id else None,
                    similarity=float(job.similarity),
                    captured_at=job.captured_at,
                    meta=job.meta or {},
                    is_spoof=job.is_spoof,
                    track_id=job.track_id,
                )
                session.commit()
        except Exception:
            if attempt >= MAX_WRITE_ATTEMPTS:
                with self._lock:
                    self.dropped += 1
                logger.warning(
                    "Dropping event for track %s after %d failed attempts",
                    job.track_id,
                    attempt,
                    exc_info=True,
                )
                return
            logger.warning(
                "Event write failed (attempt %d/%d) - retrying in %.0fs",
                attempt,
                MAX_WRITE_ATTEMPTS,
                RETRY_BACKOFF_SECONDS,
            )
            self._retries.append((now + RETRY_BACKOFF_SECONDS, attempt + 1, job))
            return
        # Stamp the cooldown only after the commit is durable.
        if key is not None:
            self._last_written[key] = now
        self.written += 1

    def _process_due_retries(self, final: bool) -> None:
        if not self._retries:
            return
        now = self._clock()
        due = [r for r in self._retries if final or r[0] <= now]
        self._retries = [r for r in self._retries if not (final or r[0] <= now)]
        for _, attempt, job in due:
            self._handle(job, attempt=attempt)
