"""EventWriter tests on SQLite: persistence, secondary cooldown, retry, flush."""

from __future__ import annotations

import uuid

import pytest
import sqlalchemy as sa

from facetrack.db.models import Camera, Person, RecognitionEvent, utcnow
from facetrack.service.writer import EventJob, EventWriter


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture()
def camera_and_person(db_session_factory):
    with db_session_factory() as session:
        person = Person(name="Alif")
        camera = Camera(name="Cam", source="0", type="webcam", role="monitor")
        session.add_all([person, camera])
        session.commit()
        return camera.id, str(person.id)


def job(camera_id, person_id, *, track_id=1, is_spoof=False, meta=None) -> EventJob:
    return EventJob(
        camera_id=camera_id,
        person_id=person_id,
        similarity=0.9,
        captured_at=utcnow(),
        is_spoof=is_spoof,
        track_id=track_id,
        meta=meta or {"direction": "in"},
    )


def events_in_db(db_session_factory) -> list[RecognitionEvent]:
    with db_session_factory() as session:
        return list(
            session.scalars(
                sa.select(RecognitionEvent).order_by(RecognitionEvent.captured_at)
            )
        )


def test_writes_full_event_row(db_session_factory, camera_and_person) -> None:
    camera_id, person_id = camera_and_person
    writer = EventWriter(db_session_factory, cooldown_seconds=30, clock=FakeClock())
    writer.start()
    writer.submit(job(camera_id, person_id, track_id=7, is_spoof=True))
    writer.shutdown()

    rows = events_in_db(db_session_factory)
    assert len(rows) == 1
    row = rows[0]
    assert str(row.person_id) == person_id
    assert row.track_id == 7
    assert row.is_spoof is True
    assert row.meta == {"direction": "in"}
    assert writer.written == 1


def test_secondary_cooldown_suppresses_fragmented_tracks(
    db_session_factory, camera_and_person
) -> None:
    camera_id, person_id = camera_and_person
    clock = FakeClock()
    writer = EventWriter(db_session_factory, cooldown_seconds=30, clock=clock)
    writer.start()
    writer.submit(job(camera_id, person_id, track_id=1))
    writer.submit(job(camera_id, person_id, track_id=2))  # fragment: same person
    writer.shutdown()

    assert writer.written == 1
    assert writer.suppressed == 1
    assert len(events_in_db(db_session_factory)) == 1


def test_unknown_events_bypass_secondary_cooldown(
    db_session_factory, camera_and_person
) -> None:
    camera_id, _ = camera_and_person
    writer = EventWriter(db_session_factory, cooldown_seconds=30, clock=FakeClock())
    writer.start()
    writer.submit(job(camera_id, None, track_id=1, is_spoof=None))
    writer.submit(job(camera_id, None, track_id=2, is_spoof=None))  # worker throttles these
    writer.shutdown()

    assert writer.written == 2


def test_failed_write_retries_and_does_not_stamp_cooldown(
    db_session_factory, camera_and_person
) -> None:
    camera_id, person_id = camera_and_person
    clock = FakeClock()
    fail = {"on": True}

    def flaky_factory():
        if fail["on"]:
            raise RuntimeError("simulated outage")
        return db_session_factory()

    writer = EventWriter(flaky_factory, cooldown_seconds=30, clock=clock)
    writer.start()
    writer.submit(job(camera_id, person_id))
    import time

    time.sleep(0.5)  # let the first attempt fail and queue a retry
    assert writer.written == 0
    fail["on"] = False
    clock.now += 5  # past the retry backoff
    writer.shutdown()  # final retry pass runs during flush

    assert writer.written == 1
    assert writer.dropped == 0
    assert len(events_in_db(db_session_factory)) == 1


def test_spoof_and_confirmed_do_not_cross_suppress(
    db_session_factory, camera_and_person
) -> None:
    """A SPOOF alert and a genuine CONFIRMED for the same person+camera within
    the cooldown window are DIFFERENT signals - neither may suppress the other."""
    camera_id, person_id = camera_and_person
    writer = EventWriter(db_session_factory, cooldown_seconds=30, clock=FakeClock())
    writer.start()
    writer.submit(job(camera_id, person_id, track_id=1, is_spoof=True))  # photo attack
    writer.submit(job(camera_id, person_id, track_id=2, is_spoof=False))  # real entry
    writer.submit(job(camera_id, person_id, track_id=3, is_spoof=False))  # fragment
    writer.shutdown()

    assert writer.written == 2  # spoof + first confirmed
    assert writer.suppressed == 1  # only the fragmented confirm
    rows = events_in_db(db_session_factory)
    assert sorted(r.is_spoof for r in rows) == [False, True]


def test_events_still_failing_at_shutdown_are_counted_dropped(
    db_session_factory, camera_and_person
) -> None:
    camera_id, person_id = camera_and_person

    def always_fails():
        raise RuntimeError("db gone")

    writer = EventWriter(always_fails, cooldown_seconds=30, clock=FakeClock())
    writer.start()
    writer.submit(job(camera_id, person_id))
    writer.shutdown()

    assert writer.written == 0
    assert writer.dropped == 1  # summary must never claim zero loss falsely


def test_submit_after_shutdown_is_counted_dropped(
    db_session_factory, camera_and_person
) -> None:
    camera_id, person_id = camera_and_person
    writer = EventWriter(db_session_factory, cooldown_seconds=30, clock=FakeClock())
    writer.start()
    writer.shutdown()

    writer.submit(job(camera_id, person_id))  # straggler worker past its join timeout
    assert writer.dropped == 1
    assert events_in_db(db_session_factory) == []


def test_anonymous_spoof_events_are_throttled(db_session_factory, camera_and_person) -> None:
    """Person-less SPOOF events (face matched nobody) must not flood the DB
    under track fragmentation - they get a fallback cooldown key, separate
    from unknown/presence and from identified-spoof keys."""
    camera_id, person_id = camera_and_person
    clock = FakeClock()
    writer = EventWriter(db_session_factory, cooldown_seconds=30, clock=clock)
    writer.start()
    for track_id in range(1, 11):  # photo waved in/out: 10 fragmented spoof tracks
        writer.submit(job(camera_id, None, track_id=track_id, is_spoof=True))
    # An identified spoof and an UNKNOWN in the same window: different keys.
    writer.submit(job(camera_id, person_id, track_id=11, is_spoof=True))
    writer.submit(job(camera_id, None, track_id=12, is_spoof=None))
    writer.shutdown()

    assert writer.written == 3  # one anonymous spoof + identified spoof + unknown
    assert writer.suppressed == 9
    rows = events_in_db(db_session_factory)
    anonymous_spoofs = [r for r in rows if r.person_id is None and r.is_spoof]
    assert len(anonymous_spoofs) == 1


def test_concurrent_submits_racing_shutdown_are_fully_accounted(
    db_session_factory, camera_and_person
) -> None:
    """Every submitted event must end up written, suppressed, or dropped -
    the summary may never claim zero loss falsely (submit/shutdown TOCTOU)."""
    import threading

    camera_id, _ = camera_and_person
    writer = EventWriter(db_session_factory, cooldown_seconds=30, clock=FakeClock())
    writer.start()

    total = 200
    barrier = threading.Barrier(9)

    def submitter(offset: int) -> None:
        barrier.wait()
        for i in range(25):
            writer.submit(job(camera_id, None, track_id=offset + i, is_spoof=None))

    threads = [threading.Thread(target=submitter, args=(n * 25,)) for n in range(8)]
    for thread in threads:
        thread.start()
    barrier.wait()  # release everyone, then race shutdown against the submits
    writer.shutdown()
    for thread in threads:
        thread.join()

    assert writer.written + writer.dropped == total
    assert writer._queue.qsize() == 0  # nothing stranded uncounted


def test_shutdown_flushes_queued_events(db_session_factory, camera_and_person) -> None:
    camera_id, _ = camera_and_person
    writer = EventWriter(db_session_factory, cooldown_seconds=30, clock=FakeClock())
    for i in range(20):
        writer.submit(job(camera_id, None, track_id=i, is_spoof=None))
    writer.start()  # start AFTER enqueueing: shutdown must still flush all
    writer.shutdown()

    assert writer.written == 20
    assert len(events_in_db(db_session_factory)) == 20
