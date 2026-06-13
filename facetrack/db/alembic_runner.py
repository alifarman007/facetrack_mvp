"""Programmatic Alembic wrapper so `facetrack db ...` works without alembic.ini.

The migrations live inside the package (``facetrack/db/migrations``), so an
installed CLI can migrate any database the settings point at.
"""

from __future__ import annotations

import logging
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory

from facetrack.db.session import make_engine

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


def _alembic_config(database_url: str) -> Config:
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    # Alembic config interpolates %-signs (configparser); escape them.
    config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    return config


def upgrade_to_head(database_url: str) -> None:
    """Apply all pending migrations."""
    command.upgrade(_alembic_config(database_url), "head")


def head_revision() -> str | None:
    """The newest revision shipped with this version of facetrack."""
    script = ScriptDirectory(str(MIGRATIONS_DIR))
    return script.get_current_head()


def current_revision(database_url: str) -> str | None:
    """The revision the database is at (None = no migrations applied yet)."""
    engine = make_engine(database_url)
    try:
        with engine.connect() as connection:
            return MigrationContext.configure(connection).get_current_revision()
    finally:
        engine.dispose()
