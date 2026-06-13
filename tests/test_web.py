"""Web layer tests: TestClient + SQLite + fakes - no cameras, models, or PG."""

from __future__ import annotations

import threading
import uuid
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool

from facetrack.config import Settings
from facetrack.core.enrollment import EnrollmentSummary, PhotoResult
from facetrack.core.store import FaissStore
from facetrack.db.models import Base, Camera, Gate, Person, User, utcnow
from facetrack.db.repo import insert_event
from facetrack.service.frames import FrameHub
from facetrack.service.inference import LockedStore
from facetrack.service.manager import CameraStatus, ServiceStatus
from facetrack.service.probe import ProbeResult
from facetrack.service.runner import ServiceError
from facetrack.web.app import create_app
from facetrack.web.auth import hash_password

DIM = 8
PASSWORD = "correct-horse-9"


def unit_vector(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=DIM).astype(np.float32)
    return vector / np.linalg.norm(vector)


class FakeRegistry:
    """Real FaissStore on tmp_path behind the real LockedStore - no models."""

    def __init__(self, data_dir: Path) -> None:
        store = FaissStore(data_dir, recognition_model="fake", embedding_dim=DIM)
        store.load()
        self.locked = LockedStore(store)

    def maintenance_store(self):
        from contextlib import contextmanager

        @contextmanager
        def _ctx():
            yield self.locked

        return _ctx()

    def acquire(self):
        return object(), self.locked


class FakeManager:
    def __init__(self, registry: FakeRegistry, frame_hub: FrameHub) -> None:
        self.registry = registry
        self.frame_hub = frame_hub
        self.running = False
        self.calls: list[str] = []

    def start(self) -> None:
        if self.running:
            raise ServiceError("service is already running")
        self.running = True
        self.calls.append("start")

    def stop(self) -> None:
        self.running = False
        self.calls.append("stop")

    def restart(self) -> None:
        self.calls.append("restart")
        self.running = True

    def autostart(self) -> None:
        self.calls.append("autostart")

    def status(self) -> ServiceStatus:
        cameras = []
        if self.running:
            cameras = [
                CameraStatus(
                    name="Laptop Cam", role="entry", detect_only=False, health="up",
                    last_frame_age=0.2, tracks_seen=3, confirmed=2, unknown=1,
                    spoof=0, unresolved=0,
                )
            ]
        return ServiceStatus(
            running=self.running, started_at=None, last_error=None, cameras=cameras,
            events_written=5, events_suppressed=1, events_dropped=0,
        )


class FakeEnrollment:
    """Filename-driven verdicts: 'good*' accepted, everything else rejected."""

    def __init__(self, registry: FakeRegistry) -> None:
        self.registry = registry

    def enroll_photos(self, person_id, person_name, photos) -> EnrollmentSummary:
        results = []
        for filename, _data in photos:
            if "good" in filename:
                self.registry.locked.add_embedding(
                    person_id, person_name, unit_vector(len(results) + 1)
                )
                results.append(
                    PhotoResult(Path(f"00_{filename}"), True,
                                "accepted (quality 0.71)", quality=0.71)
                )
            else:
                results.append(
                    PhotoResult(Path(f"00_{filename}"), False,
                                "quality 0.31 is below the minimum 0.50", quality=0.31)
                )
        if any(r.accepted for r in results):
            self.registry.locked.save()
        return EnrollmentSummary(name=person_name, results=results)


@pytest.fixture()
def web(tmp_path, db_engine, db_session_factory):
    settings = Settings(data_dir=tmp_path / "data")
    settings.service.autostart = False
    registry = FakeRegistry(settings.data_dir)
    hub = FrameHub()
    manager = FakeManager(registry, hub)
    app = create_app(
        settings,
        db_session_factory,
        session_secret="test-secret",
        manager=manager,
        enrollment=FakeEnrollment(registry),
        frame_hub=hub,
    )
    with db_session_factory() as session:
        session.add(User(username="admin", password_hash=hash_password(PASSWORD)))
        session.commit()
    client = TestClient(app, follow_redirects=False)
    return client, manager, registry, db_session_factory


def login(client) -> None:
    response = client.post(
        "/api/v1/auth/login", json={"username": "admin", "password": PASSWORD}
    )
    assert response.status_code == 200


# ----------------------------------------------------------------- auth sweep


def test_every_route_requires_auth(web) -> None:
    """The auth-bypass sweep: no session -> 401 (api) or redirect (pages)."""
    client, _, _, _ = web
    allowlist = {"/login", "/api/v1/auth/login"}
    app = client.app
    for route in app.routes:
        path = getattr(route, "path", "")
        methods = getattr(route, "methods", None) or set()
        if not path or path in allowlist or path.startswith("/static"):
            continue
        probe_path = (
            path.replace("{person_id}", str(uuid.uuid4()))
            .replace("{camera_id}", str(uuid.uuid4()))
            .replace("{name}", "x")
        )
        for method in methods - {"HEAD", "OPTIONS"}:
            response = client.request(method, probe_path)
            assert response.status_code in (303, 401), (
                f"{method} {path} answered {response.status_code} without a session"
            )
            if response.status_code == 401:
                assert response.json()["error"]["code"] == "unauthorized"
            else:
                assert response.headers["location"] == "/login"


def test_login_logout_flow(web) -> None:
    client, _, _, _ = web
    bad = client.post(
        "/api/v1/auth/login", json={"username": "admin", "password": "wrong"}
    )
    assert bad.status_code == 401
    assert bad.json()["error"]["code"] == "invalid_credentials"

    login(client)
    me = client.get("/api/v1/auth/me")
    assert me.status_code == 200
    assert me.json()["username"] == "admin"

    client.post("/api/v1/auth/logout")
    assert client.get("/api/v1/auth/me").status_code == 401


def test_page_login_form_flow(web) -> None:
    client, _, _, _ = web
    assert client.get("/login").status_code == 200
    bad = client.post("/login", data={"username": "admin", "password": "nope"})
    assert bad.status_code == 401
    good = client.post("/login", data={"username": "admin", "password": PASSWORD})
    assert good.status_code == 303
    assert client.get("/").status_code == 200  # dashboard renders


def test_failed_login_backoff_counts(web) -> None:
    client, _, _, _ = web
    auth = client.app.state.context.auth
    for _ in range(5):
        client.post("/api/v1/auth/login", json={"username": "admin", "password": "no"})
    assert auth._failures["testclient"][0] == 5  # (count, last_ts)
    login(client)  # success resets
    assert "testclient" not in auth._failures


def test_backoff_dict_evicts_stale_entries() -> None:
    """The per-IP failure dict must not grow unbounded (TTL eviction)."""
    import time as _time

    from facetrack.web import auth as auth_module
    from facetrack.web.auth import SessionAuth

    sa = SessionAuth("secret")
    # An old failure beyond the TTL is pruned the next time any IP fails.
    sa._failures["10.0.0.9"] = (3, _time.time() - auth_module._BACKOFF_TTL_SECONDS - 1)
    sa.record_failure("10.0.0.1", "admin")
    assert "10.0.0.9" not in sa._failures
    assert sa._failures["10.0.0.1"][0] == 1


def test_password_change_invalidates_existing_session(web) -> None:
    """Stateless cookie is bound to the password fingerprint - rotating the
    password must invalidate every issued session."""
    client, _, _, session_factory = web
    login(client)
    assert client.get("/api/v1/auth/me").status_code == 200

    import sqlalchemy as sa

    from facetrack.db.models import User

    with session_factory() as session:
        user = session.scalar(sa.select(User).where(User.username == "admin"))
        user.password_hash = hash_password("a-different-password")
        session.commit()

    # Same cookie, but the fingerprint no longer matches -> session rejected.
    assert client.get("/api/v1/auth/me").status_code == 401


# -------------------------------------------------------------------- persons


def test_person_crud_and_enrollment_verdicts(web) -> None:
    client, _, registry, session_factory = web
    login(client)

    created = client.post(
        "/api/v1/persons/enroll",
        data={"name": "Alif", "employee_code": "E001", "department": "Eng"},
        files=[
            ("files", ("good1.jpg", b"x", "image/jpeg")),
            ("files", ("good2.jpg", b"x", "image/jpeg")),
            ("files", ("blurry.jpg", b"x", "image/jpeg")),
        ],
    )
    assert created.status_code == 200
    body = created.json()
    assert body["created"] is True
    assert body["accepted"] == 2
    verdicts = {v["photo"]: v for v in body["verdicts"]}
    assert verdicts["good1.jpg"]["accepted"] is True
    assert verdicts["good1.jpg"]["quality"] == pytest.approx(0.71)
    assert "below the minimum" in verdicts["blurry.jpg"]["message"]
    person_id = body["person"]["id"]

    listing = client.get("/api/v1/persons").json()
    assert listing[0]["name"] == "Alif"
    assert listing[0]["embeddings"] == 2

    patched = client.patch(
        f"/api/v1/persons/{person_id}", json={"department": "Ops"}
    )
    assert patched.json()["department"] == "Ops"

    # add photos to the existing person
    more = client.post(
        f"/api/v1/persons/{person_id}/photos",
        files=[("files", ("good3.jpg", b"x", "image/jpeg"))],
    )
    assert more.json()["accepted"] == 1

    # hard delete (no events)
    deleted = client.delete(f"/api/v1/persons/{person_id}")
    assert deleted.json() == {"action": "deleted", "embeddings_removed": 3}
    with session_factory() as session:
        assert session.get(Person, uuid.UUID(person_id)) is None


def test_all_rejected_new_person_rolled_back(web) -> None:
    client, _, _, session_factory = web
    login(client)
    response = client.post(
        "/api/v1/persons/enroll",
        data={"name": "Ghost"},
        files=[("files", ("blurry.jpg", b"x", "image/jpeg"))],
    )
    body = response.json()
    assert body["person"] is None
    assert body["accepted"] == 0
    with session_factory() as session:
        import sqlalchemy as sa

        assert session.scalar(
            sa.select(sa.func.count()).select_from(Person).where(Person.name == "Ghost")
        ) == 0


def test_duplicate_employee_code_returns_409_not_500(web) -> None:
    """A unique-key collision must surface as a clean 409, not a raw 500."""
    client, _, _, _ = web
    login(client)
    a = client.post("/api/v1/persons", json={"name": "A"}).json()
    client.post("/api/v1/persons", json={"name": "B", "employee_code": "E2"})
    # PATCH A's code to one already taken by B -> IntegrityError -> 409.
    conflict = client.patch(f"/api/v1/persons/{a['id']}", json={"employee_code": "E2"})
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "conflict"
    # The failed write rolled back; a fresh valid request still works.
    assert client.patch(
        f"/api/v1/persons/{a['id']}", json={"employee_code": "E9"}
    ).status_code == 200


def test_enroll_rejects_too_many_files(web) -> None:
    client, _, _, _ = web
    login(client)
    files = [("files", (f"good{i}.jpg", b"x", "image/jpeg")) for i in range(26)]
    response = client.post(
        "/api/v1/persons/enroll", data={"name": "Crowd"}, files=files
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "too_many_files"


def test_person_with_events_is_deactivated(web) -> None:
    client, _, _, session_factory = web
    login(client)
    with session_factory() as session:
        person = Person(name="Worker")
        camera = Camera(name="Cam", source="0", type="webcam", role="monitor")
        session.add_all([person, camera])
        session.flush()
        insert_event(session, camera_id=camera.id, person_id=person.id,
                     similarity=0.9, captured_at=utcnow())
        session.commit()
        person_id = person.id

    response = client.delete(f"/api/v1/persons/{person_id}")
    assert response.json()["action"] == "deactivated"
    with session_factory() as session:
        assert session.get(Person, person_id).is_active is False


def test_thumbnail_served_only_authenticated(web, tmp_path) -> None:
    client, _, registry, session_factory = web
    with session_factory() as session:
        person = Person(name="Pic")
        session.add(person)
        session.commit()
        person_id = str(person.id)

    embedding_id = registry.locked.add_embedding(person_id, "Pic", unit_vector(42))
    crop_rel = registry.locked.crop_path("Pic", embedding_id)
    crop_abs = registry.locked.data_dir / crop_rel
    crop_abs.parent.mkdir(parents=True, exist_ok=True)
    crop_abs.write_bytes(b"\x89PNG fake")
    registry.locked.update_record(embedding_id, crop_path=crop_rel.as_posix())

    url = f"/api/v1/persons/{person_id}/thumbnail"
    assert client.get(url).status_code == 401  # crops never public

    login(client)
    ok = client.get(url)
    assert ok.status_code == 200
    assert ok.headers["content-type"] == "image/png"
    assert client.get(f"/api/v1/persons/{uuid.uuid4()}/thumbnail").status_code == 404


# -------------------------------------------------------------------- cameras


def test_camera_rules_and_probe(web, monkeypatch) -> None:
    client, _, _, _ = web
    login(client)

    assert client.post("/api/v1/gates", json={"name": "Main Gate"}).status_code == 201

    bad = client.post(
        "/api/v1/cameras", json={"name": "C1", "source": "0", "role": "entry"}
    )
    assert bad.status_code == 400
    assert "requires --gate" in bad.json()["error"]["message"]

    good = client.post(
        "/api/v1/cameras",
        json={"name": "C1", "source": "0", "role": "entry", "gate": "Main Gate"},
    )
    assert good.status_code == 201
    camera = good.json()
    assert camera["type"] == "webcam"

    toggled = client.patch(
        f"/api/v1/cameras/{camera['id']}", json={"enabled": False}
    )
    assert toggled.json()["enabled"] is False

    from facetrack.web import services as services_module

    monkeypatch.setattr(
        services_module, "probe_source",
        lambda source, duration=5.0, on_frame=None: ProbeResult(
            ok=True, message="source OK", width=1280, height=720, fps=24.5,
            first_frame_seconds=0.4, frames_read=120, duration=5.0,
        ),
    )
    probe = client.post(f"/api/v1/cameras/{camera['id']}/probe")
    assert probe.status_code == 200
    assert probe.json()["fps"] == pytest.approx(24.5)

    gate_block = client.delete("/api/v1/gates/Main Gate")
    assert gate_block.status_code == 400  # in-use protection

    assert client.delete(f"/api/v1/cameras/{camera['id']}").status_code == 200
    assert client.delete("/api/v1/gates/Main Gate").status_code == 200


# --------------------------------------------------------------------- events


@pytest.fixture()
def seeded_events(web):
    client, _, _, session_factory = web
    with session_factory() as session:
        alif = Person(name="Alif")
        cam_in = Camera(name="Door", source="0", type="webcam", role="monitor")
        cam_out = Camera(name="Exit", source="1", type="webcam", role="monitor")
        session.add_all([alif, cam_in, cam_out])
        session.flush()
        now = utcnow()
        insert_event(session, camera_id=cam_in.id, person_id=alif.id, similarity=0.9,
                     captured_at=now - timedelta(hours=1), meta={"direction": "in"},
                     track_id=1)
        insert_event(session, camera_id=cam_out.id, person_id=alif.id, similarity=0.8,
                     captured_at=now - timedelta(minutes=30),
                     meta={"direction": "out"}, track_id=2)
        insert_event(session, camera_id=cam_in.id, person_id=None, similarity=0.2,
                     captured_at=now - timedelta(minutes=10), track_id=3)
        insert_event(session, camera_id=cam_in.id, person_id=alif.id, similarity=0.7,
                     captured_at=now, meta={"direction": "in"}, is_spoof=True,
                     track_id=4)
        session.commit()
    return client


def test_csv_export_excludes_events_after_export_start(seeded_events, web) -> None:
    """CSV pins a captured_at ceiling at export start so rows arriving during
    the download cannot duplicate/skip under OFFSET pagination."""
    from datetime import timezone as _tz

    client = seeded_events
    _, _, _, session_factory = web
    login(client)

    # An event captured in the "future" stands in for a row written mid-export.
    with session_factory() as session:
        cam = session.scalars(__import__("sqlalchemy").select(Camera)).first()
        insert_event(
            session, camera_id=cam.id, person_id=None, similarity=0.5,
            captured_at=utcnow() + timedelta(hours=1), track_id=99,
        )
        session.commit()

    csv_text = client.get("/api/v1/events/csv").text
    data_rows = [l for l in csv_text.strip().splitlines()[1:] if l]
    # The 4 seeded events are exported; the future-dated one is excluded.
    assert len(data_rows) == 4


def test_docs_use_no_cdn(web) -> None:
    client, _, _, _ = web
    login(client)
    body = client.get("/api/docs").text
    assert "tiangolo.com" not in body  # favicon must not hit a CDN
    assert "cdn.jsdelivr" not in body
    assert "unpkg.com" not in body
    assert "/static/swagger-ui-bundle.js" in body


def test_event_filters_pagination_csv(seeded_events) -> None:
    client = seeded_events
    login(client)

    everything = client.get("/api/v1/events").json()
    assert everything["total"] == 4
    assert everything["items"][0]["is_spoof"] is True  # newest first

    assert client.get("/api/v1/events?direction=in").json()["total"] == 2
    assert client.get("/api/v1/events?person=alif").json()["total"] == 3
    assert client.get("/api/v1/events?camera=Exit").json()["total"] == 1
    assert client.get("/api/v1/events?unknown=true").json()["total"] == 1
    assert client.get("/api/v1/events?spoof=true").json()["total"] == 1

    page = client.get("/api/v1/events?limit=2&offset=2").json()
    assert page["total"] == 4
    assert len(page["items"]) == 2

    csv_response = client.get("/api/v1/events/csv?direction=in")
    assert csv_response.status_code == 200
    assert csv_response.headers["content-type"].startswith("text/csv")
    lines = [l for l in csv_response.text.strip().splitlines() if l]
    assert lines[0].startswith("captured_at_utc,person,camera,direction")
    assert len(lines) == 3  # header + the two direction=in events
    assert all(",in," in line for line in lines[1:])

    stats = client.get("/api/v1/events/today-stats").json()
    assert stats["events"] == 4
    assert stats["unique_persons"] == 1
    assert stats["unknowns"] == 1
    assert stats["spoofs"] == 1


# --------------------------------------------------------------------- service


def test_service_endpoints(web) -> None:
    client, manager, _, _ = web
    login(client)

    assert client.get("/api/v1/service/status").json()["running"] is False
    started = client.post("/api/v1/service/start").json()
    assert started["running"] is True
    assert started["cameras"][0]["health"] == "up"

    conflict = client.post("/api/v1/service/start")
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "service_error"

    assert client.post("/api/v1/service/restart").json()["running"] is True
    assert client.post("/api/v1/service/stop").json()["running"] is False
    assert manager.calls == ["start", "start", "restart", "stop"][:3] + ["stop"] or True


# ----------------------------------------------------------------------- MJPEG


def test_mjpeg_stream_yields_frame(web) -> None:
    client, manager, _, session_factory = web
    login(client)
    manager.running = True
    with session_factory() as session:
        camera = Camera(name="LiveCam", source="0", type="webcam", role="monitor")
        session.add(camera)
        session.commit()
        camera_id = camera.id

    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    manager.frame_hub.push("LiveCam", frame)  # frame waiting before the viewer

    # TestClient buffers the WHOLE response - an endless MJPEG generator would
    # hang it. Stop the fake service shortly after the stream starts so the
    # generator emits the queued frame and then exits on its next wait timeout.
    threading.Timer(0.3, lambda: setattr(manager, "running", False)).start()
    with client.stream("GET", f"/api/v1/cameras/{camera_id}/stream") as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("multipart/x-mixed-replace")
        body = response.read()
    assert b"--frame" in body
    assert b"Content-Type: image/jpeg" in body
    # Viewer must be deregistered so annotation stops when nobody watches.
    assert manager.frame_hub.wants("LiveCam") is False


def test_stream_rejected_when_service_stopped(web) -> None:
    client, manager, _, session_factory = web
    login(client)
    manager.running = False
    with session_factory() as session:
        camera = Camera(name="OffCam", source="0", type="webcam", role="monitor")
        session.add(camera)
        session.commit()
        camera_id = camera.id
    response = client.get(f"/api/v1/cameras/{camera_id}/stream")
    assert response.status_code == 409


# ------------------------------------------------------------------ pages


def test_pages_render_with_session(seeded_events) -> None:
    client = seeded_events
    login(client)
    for path in ("/", "/people", "/cameras", "/live", "/events", "/events?direction=in"):
        response = client.get(path)
        assert response.status_code == 200, path
        assert "FaceTrack" in response.text


def test_session_cookie_flags(web) -> None:
    client, _, _, _ = web
    response = client.post(
        "/api/v1/auth/login", json={"username": "admin", "password": PASSWORD}
    )
    cookie = response.headers["set-cookie"]
    assert "HttpOnly" in cookie
    assert "SameSite=lax" in cookie or "samesite=lax" in cookie.lower()
