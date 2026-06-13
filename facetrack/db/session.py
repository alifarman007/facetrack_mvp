"""Engine and session factories for the FaceTrack database."""

from __future__ import annotations

import logging
from typing import Any

import sqlalchemy as sa
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

logger = logging.getLogger(__name__)


class DatabaseNotConfiguredError(RuntimeError):
    """Raised when a DB-backed command runs without a configured DATABASE_URL."""

    def __init__(self) -> None:
        super().__init__(
            "DATABASE_URL is not configured. Create a .env file (see .env.example), "
            "run scripts/init_db.sql as the postgres superuser if you haven't, "
            "then run: facetrack db init"
        )


def make_engine(database_url: str, **engine_kwargs: Any) -> Engine:
    """Create an engine. SQLite gets FK enforcement turned on (tests)."""
    engine = create_engine(database_url, pool_pre_ping=True, **engine_kwargs)
    if engine.dialect.name == "sqlite":

        @event.listens_for(engine, "connect")
        def _enable_sqlite_fks(dbapi_connection, _record) -> None:  # pragma: no cover
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def require_engine(database_url: str | None) -> Engine:
    """Engine from settings, or a clear error if the DB isn't configured."""
    if not database_url:
        raise DatabaseNotConfiguredError()
    return make_engine(database_url)


def check_connection(engine: Engine) -> str:
    """Round-trip the connection; returns the server version string."""
    with engine.connect() as connection:
        if engine.dialect.name == "postgresql":
            return str(connection.execute(sa.text("SELECT version()")).scalar())
        connection.execute(sa.text("SELECT 1"))
        return f"{engine.dialect.name} (non-PostgreSQL backend)"
