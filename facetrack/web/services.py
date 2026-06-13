"""THE ONE KITCHEN: every operation reachable from pages or /api/v1.

Routes (JSON and HTML alike) are thin wrappers over these functions - zero
business logic lives in route handlers. See CLAUDE.md Phase 4 invariants.
"""

from __future__ import annotations

import csv
import io
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterator

import sqlalchemy as sa
from sqlalchemy.orm import Session

from facetrack.db import repo
from facetrack.db.models import Camera, Gate, Person, RecognitionEvent
from facetrack.service.manager import ServiceManager, ServiceStatus
from facetrack.service.probe import ProbeResult, probe_source
from facetrack.web.enrollment import EnrollmentManager
from facetrack.web.errors import ApiError

logger = logging.getLogger(__name__)


def _utc(moment: datetime) -> datetime:
    """SQLite returns naive datetimes (stored UTC); PG returns aware."""
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment


def local_midnight_utc() -> datetime:
    naive_midnight = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    return naive_midnight.astimezone(timezone.utc)


# ---------------------------------------------------------------------- people


@dataclass(frozen=True, slots=True)
class PersonRow:
    person: Person
    embeddings: int
    has_thumbnail: bool


def list_people(session: Session, manager: ServiceManager) -> list[PersonRow]:
    with manager.registry.maintenance_store() as store:
        counts = store.count_by_person_id()
        rows = []
        for person in session.scalars(sa.select(Person).order_by(Person.name)):
            pid = str(person.id)
            rows.append(
                PersonRow(
                    person=person,
                    embeddings=counts.get(pid, 0),
                    has_thumbnail=store.newest_crop_path(pid) is not None,
                )
            )
    return rows


def get_person(session: Session, person_id: uuid.UUID) -> Person:
    person = session.get(Person, person_id)
    if person is None:
        raise ApiError("not_found", "no such person", 404)
    return person


def get_person_row(
    session: Session, person_id: uuid.UUID, manager: ServiceManager
) -> PersonRow:
    """Person + embedding count + thumbnail flag, store access via the service
    layer (routes must not touch the store directly - one-kitchen rule)."""
    person = get_person(session, person_id)
    with manager.registry.maintenance_store() as store:
        return PersonRow(
            person=person,
            embeddings=store.count_by_person_id().get(str(person_id), 0),
            has_thumbnail=store.newest_crop_path(str(person_id)) is not None,
        )


def create_person(
    session: Session, name: str, employee_code: str | None, department: str | None
) -> tuple[Person, bool]:
    person, created = repo.upsert_person(session, name, employee_code, department)
    session.commit()
    return person, created


def update_person(
    session: Session,
    person_id: uuid.UUID,
    *,
    name: str | None = None,
    employee_code: str | None = None,
    department: str | None = None,
    is_active: bool | None = None,
) -> Person:
    person = get_person(session, person_id)
    if name is not None:
        person.name = name
    if employee_code is not None:
        person.employee_code = employee_code or None
    if department is not None:
        person.department = department or None
    if is_active is not None:
        person.is_active = is_active
    session.commit()
    return person


def delete_person(
    session: Session, person_id: uuid.UUID, manager: ServiceManager
) -> tuple[str, int]:
    """CLI-identical rule: hard-delete with zero events, else deactivate.
    Embeddings + crops are deleted either way. Returns (action, removed)."""
    person = get_person(session, person_id)
    pid = str(person.id)
    with manager.registry.maintenance_store() as store:
        crop_paths = store.crop_paths_for(pid)
        removed = store.remove_person_embeddings(pid, delete_crops=False)
        action = repo.delete_or_deactivate_person(session, person)
        session.commit()
        store.save()
        store.delete_crop_files(crop_paths)
    return action, removed


def enroll_photos(
    session: Session,
    person_id: uuid.UUID | None,
    enrollment: EnrollmentManager,
    *,
    name: str | None = None,
    employee_code: str | None = None,
    department: str | None = None,
    photos: list[tuple[str, bytes]],
):
    """Enroll photos for an existing person (person_id) or upsert a new one.

    Mirrors the CLI: person row first; if nothing was accepted and the person
    was newly created with no other embeddings, the row is removed again.
    Returns (person, created, summary).
    """
    if not photos:
        raise ApiError("validation_error", "at least one photo is required", 422)
    if person_id is not None:
        person, created = get_person(session, person_id), False
    else:
        if not name:
            raise ApiError("validation_error", "name is required", 422)
        person, created = repo.upsert_person(session, name, employee_code, department)
        session.commit()

    summary = enrollment.enroll_photos(str(person.id), person.name, photos)

    if summary.accepted_count == 0 and created:
        with enrollment.registry.maintenance_store() as store:
            if store.count_by_person_id().get(str(person.id), 0) == 0:
                row = session.get(Person, person.id)
                if row is not None:
                    session.delete(row)
                    session.commit()
                person = None  # signals "not created" to callers
    return person, created, summary


def thumbnail_file(person_id: uuid.UUID, manager: ServiceManager):
    """Absolute path to the newest crop, containment-checked under data_dir."""
    with manager.registry.maintenance_store() as store:
        relative = store.newest_crop_path(str(person_id))
        data_dir = store.data_dir
    if relative is None:
        return None
    absolute = (data_dir / relative).resolve()
    if not absolute.is_relative_to(data_dir.resolve()):
        logger.warning("Thumbnail path escapes data_dir: %s", relative)
        return None
    return absolute if absolute.is_file() else None


# --------------------------------------------------------------------- cameras


def list_cameras(session: Session) -> list[Camera]:
    return repo.list_cameras(session)


def get_camera_by_id(session: Session, camera_id: uuid.UUID) -> Camera:
    camera = session.get(Camera, camera_id)
    if camera is None:
        raise ApiError("not_found", "no such camera", 404)
    return camera


def create_camera(
    session: Session,
    *,
    name: str,
    source: str,
    role: str,
    gate_name: str | None,
    type_: str | None,
    detect_only: bool,
) -> Camera:
    camera = repo.create_camera(session, name, source, role, gate_name, type_, detect_only)
    session.commit()
    return camera


def update_camera(session: Session, camera_id: uuid.UUID, **fields) -> Camera:
    camera = get_camera_by_id(session, camera_id)
    repo.update_camera(session, camera, **fields)
    session.commit()
    return camera


def remove_camera(session: Session, camera_id: uuid.UUID) -> str:
    camera = get_camera_by_id(session, camera_id)
    action = repo.remove_or_disable_camera(session, camera.name)
    session.commit()
    return action


def probe_camera(session: Session, camera_id: uuid.UUID, duration: float = 5.0) -> ProbeResult:
    camera = get_camera_by_id(session, camera_id)
    return probe_source(camera.source, duration)


# ----------------------------------------------------------------------- gates


def list_gates(session: Session) -> list[Gate]:
    return repo.list_gates(session)


def create_gate(session: Session, name: str, description: str | None) -> Gate:
    gate = repo.create_gate(session, name, description)
    session.commit()
    return gate


def remove_gate(session: Session, name: str) -> None:
    repo.remove_gate(session, name)
    session.commit()


# ---------------------------------------------------------------------- events


def list_events(session: Session, **filters) -> tuple[list[RecognitionEvent], int]:
    return repo.query_events_page(session, **filters)


def events_csv(session: Session, **filters) -> Iterator[str]:
    """Stream the CURRENT filter as CSV (the full match set).

    OFFSET pagination over a captured_at-DESC set is unstable if rows arrive at
    the top mid-export (duplicates/skips). Pin an upper bound at export start so
    the result set is frozen: events written during the download are excluded.
    """
    filters.pop("limit", None)
    filters.pop("offset", None)
    ceiling = datetime.now(timezone.utc)
    existing_until = filters.get("until")
    filters["until"] = min(existing_until, ceiling) if existing_until else ceiling
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        ["captured_at_utc", "person", "camera", "direction", "similarity",
         "is_spoof", "track_id", "detect_only"]
    )
    yield buffer.getvalue()
    page_size, offset = 500, 0
    while True:
        rows, total = repo.query_events_page(
            session, **filters, limit=page_size, offset=offset
        )
        if not rows:
            break
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        for event in rows:
            meta = event.meta or {}
            writer.writerow(
                [
                    _utc(event.captured_at).isoformat(),
                    event.person.name if event.person else "Unknown",
                    event.camera.name,
                    meta.get("direction", ""),
                    f"{event.similarity:.4f}",
                    "" if event.is_spoof is None else str(bool(event.is_spoof)).lower(),
                    "" if event.track_id is None else event.track_id,
                    "true" if meta.get("detect_only") else "",
                ]
            )
        yield buffer.getvalue()
        offset += page_size
        if offset >= total:
            break


def today_stats(session: Session) -> dict[str, int]:
    return repo.today_event_stats(session, local_midnight_utc())


def recent_events(session: Session, limit: int = 15) -> list[RecognitionEvent]:
    rows, _total = repo.query_events_page(session, limit=limit, offset=0)
    return rows


# --------------------------------------------------------------------- service


def service_status(manager: ServiceManager) -> ServiceStatus:
    return manager.status()


def service_start(manager: ServiceManager) -> ServiceStatus:
    manager.start()
    return manager.status()


def service_stop(manager: ServiceManager) -> ServiceStatus:
    manager.stop()
    return manager.status()


def service_restart(manager: ServiceManager) -> ServiceStatus:
    manager.restart()
    return manager.status()
