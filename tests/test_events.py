"""Cooldown debouncing + event logging tests (in-memory SQLite, fake clock)."""

from __future__ import annotations

import uuid

import pytest
import sqlalchemy as sa

from facetrack.core.engine import RecognitionResult
from facetrack.db.models import Camera, Person, RecognitionEvent
from facetrack.events import UNKNOWN_KEY, EventDebouncer, EventLogger


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _result(name: str, person_id: str | None, similarity: float = 0.9) -> RecognitionResult:
    return RecognitionResult(
        bbox=(0, 0, 10, 10), name=name, similarity=similarity, person_id=person_id
    )


def test_debouncer_suppresses_within_cooldown() -> None:
    clock = FakeClock()
    debouncer = EventDebouncer(cooldown_seconds=30, clock=clock)

    assert debouncer.should_log("p1") is True
    clock.now += 10
    assert debouncer.should_log("p1") is False  # inside the window
    clock.now += 20  # 30s since the logged event
    assert debouncer.should_log("p1") is True
    clock.now += 29.9
    assert debouncer.should_log("p1") is False  # suppressed call must NOT restart it


def test_debouncer_keys_are_independent() -> None:
    clock = FakeClock()
    debouncer = EventDebouncer(cooldown_seconds=30, clock=clock)

    assert debouncer.should_log("p1") is True
    assert debouncer.should_log("p2") is True  # different person, own window
    assert debouncer.should_log(UNKNOWN_KEY) is True
    assert debouncer.should_log(UNKNOWN_KEY) is False


def test_failed_write_restores_cooldown_and_backs_off(db_session_factory) -> None:
    """A write that never happened must not consume the cooldown window."""
    from facetrack.events import WRITE_FAILURE_BACKOFF_SECONDS

    with db_session_factory() as session:
        camera = Camera(name="Cam", source="0", type="webcam", role="monitor")
        session.add(camera)
        session.commit()
        camera_id = camera.id

    clock = FakeClock()
    fail = {"on": True}

    def flaky_factory():
        if fail["on"]:
            raise RuntimeError("simulated DB outage")
        return db_session_factory()

    logger = EventLogger(
        flaky_factory, camera_id, EventDebouncer(cooldown_seconds=30, clock=clock)
    )
    unknown = _result("Unknown", None, similarity=0.3)

    # Outage: write fails, nothing logged, cooldown NOT consumed.
    assert logger.log_results([unknown]) == 0
    # Inside the failure backoff: no retry attempted even though DB recovered.
    fail["on"] = False
    clock.now += WRITE_FAILURE_BACKOFF_SECONDS / 2
    assert logger.log_results([unknown]) == 0
    # After the backoff (still inside what WOULD have been the 30s cooldown
    # had the failed write consumed it): the retry succeeds.
    clock.now += WRITE_FAILURE_BACKOFF_SECONDS
    assert logger.log_results([unknown]) == 1

    with db_session_factory() as session:
        assert session.scalar(
            sa.select(sa.func.count()).select_from(RecognitionEvent)
        ) == 1


def test_event_logger_writes_debounced_events(db_session_factory) -> None:
    with db_session_factory() as session:
        person = Person(name="Alif")
        camera = Camera(name="Cam", source="0", type="webcam", role="monitor")
        session.add_all([person, camera])
        session.commit()
        person_id, camera_id = person.id, camera.id

    clock = FakeClock()
    logger = EventLogger(
        db_session_factory, camera_id, EventDebouncer(cooldown_seconds=30, clock=clock)
    )

    known = _result("Alif", str(person_id))
    unknown = _result("Unknown", None, similarity=0.2)

    # Frame 1: both log. Frame 2 (instantly after): both suppressed.
    assert logger.log_results([known, unknown]) == 2
    assert logger.log_results([known, unknown]) == 0
    clock.now += 31
    assert logger.log_results([known]) == 1

    with db_session_factory() as session:
        events = session.scalars(
            sa.select(RecognitionEvent).order_by(RecognitionEvent.captured_at)
        ).all()
        assert len(events) == 3
        person_ids = {event.person_id for event in events}
        assert person_ids == {person_id, None}
        unknown_events = [e for e in events if e.person_id is None]
        assert len(unknown_events) == 1
        assert unknown_events[0].similarity == pytest.approx(0.2)
        assert all(e.camera_id == camera_id for e in events)
        assert all(e.captured_at is not None for e in events)
