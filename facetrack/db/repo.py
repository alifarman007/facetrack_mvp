"""Repository functions: all DB reads/writes behind one seam.

Every function takes an open ``Session`` and does NOT commit unless noted —
callers own the transaction boundary.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Any, Literal

import sqlalchemy as sa
from sqlalchemy.orm import Session

from facetrack.db.models import CAMERA_ROLES, CAMERA_TYPES, Camera, Gate, Person, RecognitionEvent

logger = logging.getLogger(__name__)


class RepoError(RuntimeError):
    """A business-rule violation with a user-presentable message."""


class AmbiguousPersonError(RepoError):
    """More than one active person matches a bare name."""


# ------------------------------------------------------------------- persons


def upsert_person(
    session: Session,
    name: str,
    employee_code: str | None = None,
    department: str | None = None,
) -> tuple[Person, bool]:
    """Find-or-create the person to enroll. Returns ``(person, created)``.

    Matching: ``employee_code`` first (the unique business key) — an existing
    match is updated (name/department refreshed, reactivated if inactive).
    Otherwise by name among ACTIVE persons; two or more matches raise
    :class:`AmbiguousPersonError` (disambiguate with ``--employee-code``).
    """
    person: Person | None = None
    if employee_code:
        person = session.scalar(
            sa.select(Person).where(Person.employee_code == employee_code)
        )
        if person is not None:
            if person.name != name:
                logger.info(
                    "employee_code %s: updating name %r -> %r",
                    employee_code,
                    person.name,
                    name,
                )
            person.name = name
            if department is not None:
                person.department = department
            if not person.is_active:
                logger.info("Reactivating person %s (%s)", person.name, person.id)
                person.is_active = True
            return person, False

    if person is None:
        matches = session.scalars(
            sa.select(Person).where(Person.name == name, Person.is_active.is_(True))
        ).all()
        if len(matches) > 1:
            raise AmbiguousPersonError(
                f"{len(matches)} active persons are named '{name}' - "
                "use --employee-code to pick one"
            )
        if matches:
            person = matches[0]
            if employee_code:
                person.employee_code = employee_code
            if department is not None:
                person.department = department
            return person, False

    person = Person(name=name, employee_code=employee_code, department=department)
    session.add(person)
    session.flush()  # assign the UUID now; callers tag FAISS records with it
    return person, True


def resolve_person(
    session: Session, name: str, employee_code: str | None = None
) -> Person | None:
    """Find an existing person by employee_code (preferred) or active name.

    Raises :class:`AmbiguousPersonError` when a bare name matches several
    active persons. Returns ``None`` when nothing matches.
    """
    if employee_code:
        return session.scalar(
            sa.select(Person).where(Person.employee_code == employee_code)
        )
    matches = session.scalars(
        sa.select(Person).where(Person.name == name, Person.is_active.is_(True))
    ).all()
    if len(matches) > 1:
        raise AmbiguousPersonError(
            f"{len(matches)} active persons are named '{name}' - "
            "use --employee-code to pick one"
        )
    return matches[0] if matches else None


def count_person_events(session: Session, person_id: uuid.UUID) -> int:
    return int(
        session.scalar(
            sa.select(sa.func.count())
            .select_from(RecognitionEvent)
            .where(RecognitionEvent.person_id == person_id)
        )
        or 0
    )


def delete_or_deactivate_person(
    session: Session, person: Person
) -> Literal["deleted", "deactivated"]:
    """Hard-delete only when no events reference the person; else deactivate.

    Embedding/crop removal is the caller's job (FAISS owns embeddings).
    """
    if count_person_events(session, person.id) == 0:
        session.delete(person)
        return "deleted"
    person.is_active = False
    return "deactivated"


def display_name_map(session: Session) -> dict[str, str]:
    """str(person UUID) -> display name, for the engine's name resolver.

    Includes inactive persons: their embeddings are gone so they can't match,
    but a stale in-process cache must still render a sensible name.
    """
    rows = session.execute(sa.select(Person.id, Person.name)).all()
    return {str(pid): name for pid, name in rows}


# --------------------------------------------------------------------- gates


def create_gate(session: Session, name: str, description: str | None = None) -> Gate:
    if session.scalar(sa.select(Gate).where(Gate.name == name)) is not None:
        raise RepoError(f"gate '{name}' already exists")
    gate = Gate(name=name, description=description)
    session.add(gate)
    session.flush()
    return gate


def get_gate(session: Session, name: str) -> Gate | None:
    return session.scalar(sa.select(Gate).where(Gate.name == name))


def list_gates(session: Session) -> list[Gate]:
    return list(session.scalars(sa.select(Gate).order_by(Gate.name)))


def remove_gate(session: Session, name: str) -> None:
    """Delete a gate; refuses while cameras still reference it."""
    gate = get_gate(session, name)
    if gate is None:
        raise RepoError(f"no gate named '{name}'")
    camera_names = [c.name for c in gate.cameras]
    if camera_names:
        raise RepoError(
            f"gate '{name}' still has camera(s): {', '.join(sorted(camera_names))} - "
            "remove or reassign them first"
        )
    session.delete(gate)


# ------------------------------------------------------------------- cameras


def infer_camera_type(source: str) -> str:
    """Webcam index, rtsp:// / http(s):// URL, or an existing file path."""
    if source.strip().isdigit():
        return "webcam"
    lowered = source.lower()
    if lowered.startswith(("rtsp://", "rtsps://")):
        return "rtsp"
    if lowered.startswith(("http://", "https://")):
        return "http"
    from pathlib import Path

    if Path(source).is_file():
        return "file"
    raise RepoError(
        f"cannot infer camera type from source '{source}' - use a webcam index "
        "(e.g. 0), an rtsp:// or http(s):// URL, or an existing video file path "
        "(or pass --type)"
    )


def create_camera(
    session: Session,
    name: str,
    source: str,
    role: str,
    gate_name: str | None = None,
    type_: str | None = None,
    detect_only: bool = False,
) -> Camera:
    """Create a camera, enforcing the role/gate rule with a friendly message
    (the DB CHECK constraint is the backstop)."""
    if role not in CAMERA_ROLES:
        raise RepoError(f"role must be one of {', '.join(CAMERA_ROLES)}")
    camera_type = type_ or infer_camera_type(source)
    if camera_type not in CAMERA_TYPES:
        raise RepoError(f"type must be one of {', '.join(CAMERA_TYPES)}")
    if session.scalar(sa.select(Camera).where(Camera.name == name)) is not None:
        raise RepoError(f"camera '{name}' already exists")

    gate: Gate | None = None
    if role in ("entry", "exit"):
        if not gate_name:
            raise RepoError(f"role '{role}' requires --gate (entry/exit belong to a gate)")
        gate = get_gate(session, gate_name)
        if gate is None:
            raise RepoError(f"no gate named '{gate_name}' - create it with: facetrack gate add")
    elif gate_name:
        raise RepoError("role 'monitor' must not have a gate (open-area camera)")

    camera = Camera(
        name=name,
        source=source,
        type=camera_type,
        role=role,
        gate=gate,
        detect_only=detect_only,
    )
    session.add(camera)
    session.flush()
    return camera


def get_camera(session: Session, name: str) -> Camera | None:
    return session.scalar(sa.select(Camera).where(Camera.name == name))


def list_cameras(session: Session) -> list[Camera]:
    return list(session.scalars(sa.select(Camera).order_by(Camera.name)))


def update_camera(
    session: Session,
    camera: Camera,
    *,
    source: str | None = None,
    role: str | None = None,
    gate_name: str | None = None,
    type_: str | None = None,
    detect_only: bool | None = None,
    enabled: bool | None = None,
) -> Camera:
    """Apply partial updates, enforcing the role/gate rule on the RESULT."""
    new_source = source if source is not None else camera.source
    new_role = role if role is not None else camera.role
    if new_role not in CAMERA_ROLES:
        raise RepoError(f"role must be one of {', '.join(CAMERA_ROLES)}")

    new_type = type_ if type_ is not None else (
        infer_camera_type(new_source) if source is not None else camera.type
    )
    if new_type not in CAMERA_TYPES:
        raise RepoError(f"type must be one of {', '.join(CAMERA_TYPES)}")

    if new_role in ("entry", "exit"):
        if gate_name is not None:
            gate = get_gate(session, gate_name)
            if gate is None:
                raise RepoError(f"no gate named '{gate_name}'")
            camera.gate_id = gate.id
        elif camera.gate_id is None:
            raise RepoError(f"role '{new_role}' requires a gate")
    else:  # monitor
        camera.gate_id = None

    camera.source = new_source
    camera.role = new_role
    camera.type = new_type
    if detect_only is not None:
        camera.detect_only = detect_only
    if enabled is not None:
        camera.enabled = enabled
    session.flush()
    return camera


def remove_or_disable_camera(
    session: Session, name: str
) -> Literal["deleted", "disabled"]:
    """Hard-delete only when no events reference the camera; else disable."""
    camera = get_camera(session, name)
    if camera is None:
        raise RepoError(f"no camera named '{name}'")
    has_events = session.scalar(
        sa.select(sa.func.count())
        .select_from(RecognitionEvent)
        .where(RecognitionEvent.camera_id == camera.id)
        .limit(1)
    )
    if not has_events:
        session.delete(camera)
        return "deleted"
    camera.enabled = False
    return "disabled"


# -------------------------------------------------------------------- events


def insert_event(
    session: Session,
    camera_id: uuid.UUID,
    person_id: uuid.UUID | None,
    similarity: float,
    captured_at: datetime,
    meta: dict[str, Any] | None = None,
    is_spoof: bool | None = None,
    track_id: int | None = None,
) -> RecognitionEvent:
    event = RecognitionEvent(
        camera_id=camera_id,
        person_id=person_id,
        similarity=similarity,
        captured_at=captured_at,
        meta=meta or {},
        is_spoof=is_spoof,
        track_id=track_id,
    )
    session.add(event)
    return event


def query_events_page(
    session: Session,
    *,
    since: datetime | None = None,
    until: datetime | None = None,
    person_name: str | None = None,
    camera_name: str | None = None,
    direction: str | None = None,
    is_spoof: bool | None = None,
    unknown_only: bool = False,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[RecognitionEvent], int]:
    """Filtered, paginated events (newest first) + total matching count.

    ``direction`` filters the JSON meta path - portable across PG and SQLite
    via SQLAlchemy's JSON comparators.
    """
    conditions = []
    if since is not None:
        conditions.append(RecognitionEvent.captured_at >= since)
    if until is not None:
        conditions.append(RecognitionEvent.captured_at <= until)
    if person_name:
        conditions.append(
            RecognitionEvent.person_id.in_(
                sa.select(Person.id).where(sa.func.lower(Person.name) == person_name.lower())
            )
        )
    if camera_name:
        conditions.append(
            RecognitionEvent.camera_id.in_(
                sa.select(Camera.id).where(sa.func.lower(Camera.name) == camera_name.lower())
            )
        )
    if direction:
        conditions.append(RecognitionEvent.meta["direction"].as_string() == direction)
    if is_spoof is not None:
        if is_spoof:
            conditions.append(RecognitionEvent.is_spoof.is_(True))
        else:
            conditions.append(
                sa.or_(
                    RecognitionEvent.is_spoof.is_(False),
                    RecognitionEvent.is_spoof.is_(None),
                )
            )
    if unknown_only:
        conditions.append(RecognitionEvent.person_id.is_(None))

    total = int(
        session.scalar(
            sa.select(sa.func.count()).select_from(RecognitionEvent).where(*conditions)
        )
        or 0
    )
    rows = list(
        session.scalars(
            sa.select(RecognitionEvent)
            .options(
                sa.orm.joinedload(RecognitionEvent.person),
                sa.orm.joinedload(RecognitionEvent.camera),
            )
            .where(*conditions)
            .order_by(RecognitionEvent.captured_at.desc())
            .limit(limit)
            .offset(offset)
        )
    )
    return rows, total


def today_event_stats(session: Session, since: datetime) -> dict[str, int]:
    """Dashboard counters for events captured at/after ``since``."""
    base = sa.select(sa.func.count()).select_from(RecognitionEvent).where(
        RecognitionEvent.captured_at >= since
    )
    events = int(session.scalar(base) or 0)
    unique_persons = int(
        session.scalar(
            sa.select(sa.func.count(sa.distinct(RecognitionEvent.person_id))).where(
                RecognitionEvent.captured_at >= since,
                RecognitionEvent.person_id.is_not(None),
            )
        )
        or 0
    )
    unknowns = int(
        session.scalar(
            base.where(RecognitionEvent.person_id.is_(None))
        )
        or 0
    )
    spoofs = int(session.scalar(base.where(RecognitionEvent.is_spoof.is_(True))) or 0)
    return {
        "events": events,
        "unique_persons": unique_persons,
        "unknowns": unknowns,
        "spoofs": spoofs,
    }


def query_events(
    session: Session,
    since: datetime | None = None,
    person_name: str | None = None,
    camera_name: str | None = None,
    limit: int = 50,
) -> list[RecognitionEvent]:
    """Most recent events first, with optional filters.

    ``person_name`` matches the persons table (case-insensitive); pass
    ``"unknown"`` handling at the CLI layer if ever needed.
    """
    query = (
        sa.select(RecognitionEvent)
        .options(
            sa.orm.joinedload(RecognitionEvent.person),
            sa.orm.joinedload(RecognitionEvent.camera),
        )
        .order_by(RecognitionEvent.captured_at.desc())
        .limit(limit)
    )
    if since is not None:
        query = query.where(RecognitionEvent.captured_at >= since)
    if person_name:
        query = query.join(Person, RecognitionEvent.person_id == Person.id).where(
            sa.func.lower(Person.name) == person_name.lower()
        )
    if camera_name:
        query = query.join(Camera, RecognitionEvent.camera_id == Camera.id).where(
            sa.func.lower(Camera.name) == camera_name.lower()
        )
    return list(session.scalars(query))
