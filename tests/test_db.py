"""Models + repository tests on in-memory SQLite (no live PostgreSQL)."""

from __future__ import annotations

import uuid
from datetime import timedelta

import pytest
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError

from facetrack.db.models import Camera, Gate, Person, RecognitionEvent, utcnow
from facetrack.db.repo import (
    AmbiguousPersonError,
    RepoError,
    create_camera,
    create_gate,
    delete_or_deactivate_person,
    display_name_map,
    infer_camera_type,
    insert_event,
    query_events,
    remove_gate,
    remove_or_disable_camera,
    resolve_person,
    upsert_person,
)


@pytest.fixture()
def session(db_session_factory):
    with db_session_factory() as session:
        yield session


def _camera(session, name="Cam", role="monitor", gate=None) -> Camera:
    camera = Camera(name=name, source="0", type="webcam", role=role, gate=gate)
    session.add(camera)
    session.flush()
    return camera


# -------------------------------------------------------------------- models


def test_person_defaults_and_uuid_pk(session) -> None:
    person = Person(name="Alif")
    session.add(person)
    session.commit()

    assert isinstance(person.id, uuid.UUID)
    assert person.is_active is True
    assert person.created_at is not None
    assert person.employee_code is None


def test_employee_code_unique_allows_multiple_nulls(session) -> None:
    session.add_all([Person(name="A"), Person(name="B")])  # both NULL codes
    session.commit()

    session.add_all(
        [Person(name="C", employee_code="E1"), Person(name="D", employee_code="E1")]
    )
    with pytest.raises(IntegrityError):
        session.commit()


def test_camera_entry_without_gate_violates_check(session) -> None:
    session.add(Camera(name="bad", source="0", type="webcam", role="entry", gate_id=None))
    with pytest.raises(IntegrityError):
        session.commit()


def test_camera_monitor_with_gate_violates_check(session) -> None:
    gate = create_gate(session, "G")
    session.add(
        Camera(name="bad", source="0", type="webcam", role="monitor", gate_id=gate.id)
    )
    with pytest.raises(IntegrityError):
        session.commit()


def test_event_allows_null_person(session) -> None:
    camera = _camera(session)
    insert_event(session, camera_id=camera.id, person_id=None, similarity=0.2,
                 captured_at=utcnow())
    session.commit()
    event = session.scalars(sa.select(RecognitionEvent)).one()
    assert event.person_id is None
    assert event.meta == {}


# ---------------------------------------------------------------------- repo


def test_upsert_person_creates_then_matches_by_name(session) -> None:
    person, created = upsert_person(session, "Alif")
    assert created is True

    again, created2 = upsert_person(session, "Alif")
    assert created2 is False
    assert again.id == person.id


def test_upsert_person_ambiguous_name_requires_code(session) -> None:
    session.add_all([Person(name="Alif"), Person(name="Alif")])
    session.commit()

    with pytest.raises(AmbiguousPersonError, match="employee-code"):
        upsert_person(session, "Alif")


def test_upsert_person_by_employee_code_updates_and_reactivates(session) -> None:
    person = Person(name="Old Name", employee_code="E7", is_active=False)
    session.add(person)
    session.commit()

    found, created = upsert_person(session, "New Name", employee_code="E7",
                                   department="Ops")
    assert created is False
    assert found.id == person.id
    assert found.name == "New Name"
    assert found.department == "Ops"
    assert found.is_active is True


def test_upsert_person_attaches_code_to_name_match(session) -> None:
    person, _ = upsert_person(session, "Alif")
    found, created = upsert_person(session, "Alif", employee_code="E9")
    assert created is False
    assert found.id == person.id
    assert found.employee_code == "E9"


def test_resolve_person_prefers_employee_code(session) -> None:
    a, _ = upsert_person(session, "Alif", employee_code="E1")
    upsert_person(session, "Bea", employee_code="E2")

    assert resolve_person(session, "whatever", employee_code="E1").id == a.id
    assert resolve_person(session, "Alif").id == a.id
    assert resolve_person(session, "Nobody") is None


def test_delete_person_without_events(session) -> None:
    person, _ = upsert_person(session, "Alif")
    assert delete_or_deactivate_person(session, person) == "deleted"
    session.commit()
    assert session.scalar(sa.select(sa.func.count()).select_from(Person)) == 0


def test_deactivate_person_with_events(session) -> None:
    person, _ = upsert_person(session, "Alif")
    camera = _camera(session)
    insert_event(session, camera_id=camera.id, person_id=person.id, similarity=0.9,
                 captured_at=utcnow())
    session.commit()

    assert delete_or_deactivate_person(session, person) == "deactivated"
    session.commit()
    row = session.get(Person, person.id)
    assert row is not None
    assert row.is_active is False
    assert session.scalar(sa.select(sa.func.count()).select_from(RecognitionEvent)) == 1


def test_display_name_map_includes_inactive(session) -> None:
    active, _ = upsert_person(session, "Active")
    inactive = Person(name="Gone", is_active=False)
    session.add(inactive)
    session.commit()

    mapping = display_name_map(session)
    assert mapping[str(active.id)] == "Active"
    assert mapping[str(inactive.id)] == "Gone"


def test_gate_remove_refuses_with_cameras(session) -> None:
    gate = create_gate(session, "Main Gate")
    create_camera(session, "Cam1", "0", "entry", gate_name="Main Gate")

    with pytest.raises(RepoError, match="Cam1"):
        remove_gate(session, "Main Gate")

    with pytest.raises(RepoError, match="no gate"):
        remove_gate(session, "Missing")


def test_create_gate_duplicate_rejected(session) -> None:
    create_gate(session, "G")
    with pytest.raises(RepoError, match="already exists"):
        create_gate(session, "G")


def test_infer_camera_type(tmp_path) -> None:
    assert infer_camera_type("0") == "webcam"
    assert infer_camera_type("rtsp://cam.local/stream") == "rtsp"
    assert infer_camera_type("http://192.168.1.50:8080/video") == "http"
    assert infer_camera_type("https://cam.example/stream") == "http"
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake")
    assert infer_camera_type(str(clip)) == "file"
    with pytest.raises(RepoError, match="cannot infer"):
        infer_camera_type("c:/does/not/exist.mp4")


def test_create_camera_detect_only(session) -> None:
    camera = create_camera(session, "Lobby", "0", "monitor", detect_only=True)
    assert camera.detect_only is True
    default_camera = create_camera(session, "Other", "1", "monitor")
    assert default_camera.detect_only is False


def test_create_camera_validations(session) -> None:
    create_gate(session, "G")

    with pytest.raises(RepoError, match="requires --gate"):
        create_camera(session, "C1", "0", "entry")
    with pytest.raises(RepoError, match="must not have a gate"):
        create_camera(session, "C2", "0", "monitor", gate_name="G")
    with pytest.raises(RepoError, match="no gate named"):
        create_camera(session, "C3", "0", "exit", gate_name="Missing")
    with pytest.raises(RepoError, match="role must be"):
        create_camera(session, "C4", "0", "guard")

    camera = create_camera(session, "C5", "0", "entry", gate_name="G")
    assert camera.type == "webcam"
    with pytest.raises(RepoError, match="already exists"):
        create_camera(session, "C5", "1", "monitor")


def test_remove_or_disable_camera(session) -> None:
    create_camera(session, "NoEvents", "0", "monitor")
    assert remove_or_disable_camera(session, "NoEvents") == "deleted"

    camera = create_camera(session, "HasEvents", "0", "monitor")
    insert_event(session, camera_id=camera.id, person_id=None, similarity=0.1,
                 captured_at=utcnow())
    session.flush()
    assert remove_or_disable_camera(session, "HasEvents") == "disabled"
    assert session.get(Camera, camera.id).enabled is False

    with pytest.raises(RepoError, match="no camera"):
        remove_or_disable_camera(session, "Missing")


def test_query_events_filters_and_order(session) -> None:
    alif, _ = upsert_person(session, "Alif")
    cam_a = _camera(session, name="CamA")
    cam_b = _camera(session, name="CamB")
    now = utcnow()

    insert_event(session, camera_id=cam_a.id, person_id=alif.id, similarity=0.9,
                 captured_at=now - timedelta(hours=2))
    insert_event(session, camera_id=cam_a.id, person_id=None, similarity=0.2,
                 captured_at=now - timedelta(hours=1))
    insert_event(session, camera_id=cam_b.id, person_id=alif.id, similarity=0.8,
                 captured_at=now)
    session.commit()

    all_events = query_events(session)
    assert len(all_events) == 3
    assert all_events[0].captured_at >= all_events[-1].captured_at  # newest first

    assert len(query_events(session, since=now - timedelta(minutes=90))) == 2
    assert len(query_events(session, person_name="alif")) == 2  # case-insensitive
    assert len(query_events(session, camera_name="CamB")) == 1
    assert len(query_events(session, limit=1)) == 1
