"""Shared fixtures: in-memory SQLite database (no live PostgreSQL needed)."""

from __future__ import annotations

import pytest
from sqlalchemy.pool import StaticPool


@pytest.fixture()
def db_engine():
    from facetrack.db.models import Base
    from facetrack.db.session import make_engine

    # StaticPool: one shared connection, so the in-memory DB survives across
    # sessions within a test.
    engine = make_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture()
def db_session_factory(db_engine):
    from facetrack.db.session import make_session_factory

    return make_session_factory(db_engine)
