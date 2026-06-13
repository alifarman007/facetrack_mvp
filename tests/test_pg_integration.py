"""Optional live-PostgreSQL checks.

Skipped unless FACETRACK_TEST_DATABASE_URL is set, e.g.:
    FACETRACK_TEST_DATABASE_URL=postgresql+psycopg://facetrack:...@localhost:5432/facetrack

Uses the real database the URL points at: applies migrations and round-trips
rows, cleaning up what it created.
"""

from __future__ import annotations

import os
import uuid

import pytest
import sqlalchemy as sa

DATABASE_URL = os.environ.get("FACETRACK_TEST_DATABASE_URL")

pytestmark = pytest.mark.skipif(
    not DATABASE_URL, reason="set FACETRACK_TEST_DATABASE_URL to run live-PG checks"
)


def test_migrations_apply_and_rows_roundtrip() -> None:
    from facetrack.db import alembic_runner
    from facetrack.db.models import Camera, Person, RecognitionEvent, utcnow
    from facetrack.db.repo import insert_event, query_events
    from facetrack.db.session import check_connection, make_engine, make_session_factory

    alembic_runner.upgrade_to_head(DATABASE_URL)
    assert alembic_runner.current_revision(DATABASE_URL) == alembic_runner.head_revision()

    engine = make_engine(DATABASE_URL)
    assert "PostgreSQL" in check_connection(engine)
    session_factory = make_session_factory(engine)

    marker = f"_pgtest_{uuid.uuid4().hex[:8]}"
    try:
        with session_factory() as session:
            person = Person(name=marker)
            camera = Camera(name=marker, source="0", type="webcam", role="monitor")
            session.add_all([person, camera])
            session.flush()
            insert_event(
                session,
                camera_id=camera.id,
                person_id=person.id,
                similarity=0.93,
                captured_at=utcnow(),
            )
            session.commit()

        with session_factory() as session:
            events = query_events(session, person_name=marker)
            assert len(events) == 1
            assert events[0].captured_at.tzinfo is not None  # TIMESTAMPTZ round-trip
            assert events[0].person.name == marker
    finally:
        with session_factory() as session:
            session.execute(
                sa.delete(RecognitionEvent).where(
                    RecognitionEvent.camera_id.in_(
                        sa.select(Camera.id).where(Camera.name == marker)
                    )
                )
            )
            session.execute(sa.delete(Camera).where(Camera.name == marker))
            session.execute(sa.delete(Person).where(Person.name == marker))
            session.commit()
        engine.dispose()
