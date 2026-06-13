"""SQLAlchemy models (typed DeclarativeBase, SQLAlchemy 2.0 style).

Portability rules: only ``sa.Uuid``, ``sa.JSON``, ``sa.DateTime(timezone=True)``
and plain strings with CHECK constraints — the same models run on SQLite
in-memory for unit tests and on PostgreSQL in production. All primary keys are
UUIDv4 (the future SaaS sync needs globally-unique IDs). All timestamps are
stored UTC; the CLI converts to local time for display.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import sqlalchemy as sa
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

CAMERA_TYPES = ("webcam", "rtsp", "http", "file")
CAMERA_ROLES = ("entry", "exit", "monitor")

# Stable constraint names so Alembic migrations can reference them later.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


def utcnow() -> datetime:
    """Timezone-aware UTC now (models never store naive datetimes)."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    metadata = sa.MetaData(naming_convention=NAMING_CONVENTION)


class User(Base):
    """Dashboard/API login (single-admin model for now)."""

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, default=uuid.uuid4)
    username: Mapped[str] = mapped_column(sa.String(100), unique=True)
    password_hash: Mapped[str] = mapped_column(sa.String(255))
    created_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True), default=utcnow)

    def __repr__(self) -> str:
        return f"User(id={self.id}, username={self.username!r})"


class Person(Base):
    """An enrollable identity. ``name`` is NOT unique by design (real orgs
    have duplicate names); ``employee_code`` is the unique business key."""

    __tablename__ = "persons"

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(sa.String(200))
    employee_code: Mapped[str | None] = mapped_column(sa.String(100), unique=True)
    department: Mapped[str | None] = mapped_column(sa.String(200))
    is_active: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    events: Mapped[list[RecognitionEvent]] = relationship(back_populates="person")

    def __repr__(self) -> str:
        return f"Person(id={self.id}, name={self.name!r}, active={self.is_active})"


class Gate(Base):
    """A physical entry/exit point monitored by one or more cameras."""

    __tablename__ = "gates"

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(sa.String(200), unique=True)
    description: Mapped[str | None] = mapped_column(sa.String(500))
    created_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True), default=utcnow)

    cameras: Mapped[list[Camera]] = relationship(back_populates="gate")

    def __repr__(self) -> str:
        return f"Gate(id={self.id}, name={self.name!r})"


class Camera(Base):
    """A video source. ``source`` is a webcam index ("0") or an RTSP URL.

    Rule (enforced by CHECK + CLI validation): entry/exit cameras MUST belong
    to a gate; monitor cameras MUST NOT.
    """

    __tablename__ = "cameras"
    __table_args__ = (
        sa.CheckConstraint("type IN ('webcam', 'rtsp', 'http', 'file')", name="type"),
        sa.CheckConstraint("role IN ('entry', 'exit', 'monitor')", name="role"),
        sa.CheckConstraint(
            "(role = 'monitor' AND gate_id IS NULL) "
            "OR (role IN ('entry', 'exit') AND gate_id IS NOT NULL)",
            name="role_gate",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(sa.String(200), unique=True)
    source: Mapped[str] = mapped_column(sa.String(500))
    type: Mapped[str] = mapped_column(sa.String(10))
    role: Mapped[str] = mapped_column(sa.String(10))
    gate_id: Mapped[uuid.UUID | None] = mapped_column(sa.ForeignKey("gates.id"))
    enabled: Mapped[bool] = mapped_column(default=True)
    # detect_only: presence detection without recognition/anti-spoof (open areas)
    detect_only: Mapped[bool] = mapped_column(default=False, server_default=sa.false())
    created_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True), default=utcnow)

    gate: Mapped[Gate | None] = relationship(back_populates="cameras")
    events: Mapped[list[RecognitionEvent]] = relationship(back_populates="camera")

    def __repr__(self) -> str:
        return f"Camera(id={self.id}, name={self.name!r}, role={self.role})"


class RecognitionEvent(Base):
    """One debounced sighting. ``person_id`` NULL means an Unknown face.

    ``is_spoof`` and ``track_id`` stay NULL until Phase 3 fills them.
    """

    __tablename__ = "recognition_events"

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, default=uuid.uuid4)
    person_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.ForeignKey("persons.id"), index=True
    )
    camera_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("cameras.id"), index=True)
    similarity: Mapped[float] = mapped_column(sa.Float)
    captured_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True), index=True)
    is_spoof: Mapped[bool | None] = mapped_column()
    track_id: Mapped[int | None] = mapped_column()
    meta: Mapped[dict[str, Any]] = mapped_column(sa.JSON, default=dict)

    person: Mapped[Person | None] = relationship(back_populates="events")
    camera: Mapped[Camera] = relationship(back_populates="events")

    def __repr__(self) -> str:
        return (
            f"RecognitionEvent(person_id={self.person_id}, camera_id={self.camera_id}, "
            f"similarity={self.similarity:.2f}, captured_at={self.captured_at})"
        )
