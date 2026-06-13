"""/api/v1 - the complete JSON surface (the dashboard is just one client).

Every handler is a thin wrapper over ``web.services`` (the one kitchen);
anything a page can do exists here first.
"""

from __future__ import annotations

import dataclasses
import logging
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from sqlalchemy.orm import Session

from facetrack.web import services
from facetrack.web.deps import AppContext, current_user, get_context, get_db
from facetrack.web.errors import ApiError
from facetrack.web.schemas import (
    CameraCreate,
    CameraOut,
    CameraStatusOut,
    CameraUpdate,
    DeletePersonResponse,
    EnrollResponse,
    EventOut,
    EventsPage,
    GateCreate,
    GateOut,
    LoginRequest,
    MessageResponse,
    PersonCreate,
    PersonOut,
    PersonUpdate,
    PhotoVerdict,
    ProbeOut,
    ServiceStatusOut,
    TodayStats,
    UserOut,
)

logger = logging.getLogger(__name__)

MAX_PHOTO_BYTES = 15 * 1024 * 1024
MAX_PHOTOS_PER_REQUEST = 25  # generous for enrollment; far below Starlette's 1000
MAX_UPLOAD_TOTAL_BYTES = 60 * 1024 * 1024  # aggregate ceiling for one request
STREAM_MAX_FPS = 8.0
STREAM_JPEG_QUALITY = 70
STREAM_POLL_INTERVAL = 0.05

# Public: only login lives outside the auth wall.
auth_router = APIRouter(prefix="/api/v1/auth", tags=["auth"])
# Everything else requires a session.
api = APIRouter(prefix="/api/v1", dependencies=[Depends(current_user)])


# ---------------------------------------------------------------- serializers


def _person_out(person, embeddings: int = 0, has_thumbnail: bool = False) -> PersonOut:
    return PersonOut(
        id=person.id,
        name=person.name,
        employee_code=person.employee_code,
        department=person.department,
        is_active=person.is_active,
        embeddings=embeddings,
        has_thumbnail=has_thumbnail,
    )


def _camera_out(camera) -> CameraOut:
    return CameraOut(
        id=camera.id,
        name=camera.name,
        source=camera.source,
        type=camera.type,
        role=camera.role,
        gate=camera.gate.name if camera.gate else None,
        enabled=camera.enabled,
        detect_only=camera.detect_only,
    )


def _event_out(event) -> EventOut:
    meta = event.meta or {}
    captured = event.captured_at
    if captured.tzinfo is None:  # SQLite: naive but stored UTC
        captured = captured.replace(tzinfo=timezone.utc)
    return EventOut(
        id=event.id,
        captured_at=captured,
        person=event.person.name if event.person else None,
        person_id=event.person_id,
        camera=event.camera.name,
        direction=meta.get("direction"),
        similarity=event.similarity,
        is_spoof=event.is_spoof,
        track_id=event.track_id,
        detect_only=bool(meta.get("detect_only")),
    )


def _status_out(status) -> ServiceStatusOut:
    return ServiceStatusOut(
        running=status.running,
        started_at=status.started_at,
        last_error=status.last_error,
        cameras=[CameraStatusOut(**dataclasses.asdict(c)) for c in status.cameras],
        events_written=status.events_written,
        events_suppressed=status.events_suppressed,
        events_dropped=status.events_dropped,
    )


def _verdicts(summary) -> list[PhotoVerdict]:
    return [
        PhotoVerdict(
            photo=result.photo.name.split("_", 1)[-1],  # strip upload index prefix
            accepted=result.accepted,
            message=result.message,
            quality=result.quality,
        )
        for result in summary.results
    ]


# ----------------------------------------------------------------------- auth


@auth_router.post("/login", response_model=UserOut)
async def login(
    request: Request,
    payload: LoginRequest,
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    from starlette.concurrency import run_in_threadpool

    from facetrack.web.auth import client_ip

    ip = client_ip(request)
    await context.auth.throttle(ip)
    # argon2 verify is ~60ms of CPU - run it off the event loop so one login
    # cannot stall every other async request.
    user = await run_in_threadpool(
        context.auth.authenticate, session, payload.username, payload.password
    )
    if user is None:
        context.auth.record_failure(ip, payload.username)
        raise ApiError("invalid_credentials", "invalid username or password", 401)
    context.auth.record_success(ip)
    response = JSONResponse(content={"id": str(user.id), "username": user.username})
    context.auth.set_cookie(response, context.auth.create_token(user))
    return response


@auth_router.post("/logout", dependencies=[Depends(current_user)])
def logout(context: AppContext = Depends(get_context)):
    response = JSONResponse(content={"message": "logged out"})
    context.auth.clear_cookie(response)
    return response


@auth_router.get("/me", response_model=UserOut)
def me(user=Depends(current_user)):
    return UserOut(id=user.id, username=user.username)


# --------------------------------------------------------------------- persons


@api.get("/persons", response_model=list[PersonOut])
def persons_list(
    session: Session = Depends(get_db), context: AppContext = Depends(get_context)
):
    rows = services.list_people(session, context.manager)
    return [_person_out(r.person, r.embeddings, r.has_thumbnail) for r in rows]


@api.post("/persons", response_model=PersonOut, status_code=201)
def persons_create(payload: PersonCreate, session: Session = Depends(get_db)):
    person, _created = services.create_person(
        session, payload.name, payload.employee_code, payload.department
    )
    return _person_out(person)


@api.get("/persons/{person_id}", response_model=PersonOut)
def persons_get(
    person_id: uuid.UUID,
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    row = services.get_person_row(session, person_id, context.manager)
    return _person_out(row.person, row.embeddings, row.has_thumbnail)


@api.patch("/persons/{person_id}", response_model=PersonOut)
def persons_update(
    person_id: uuid.UUID, payload: PersonUpdate, session: Session = Depends(get_db)
):
    person = services.update_person(
        session,
        person_id,
        name=payload.name,
        employee_code=payload.employee_code,
        department=payload.department,
        is_active=payload.is_active,
    )
    return _person_out(person)


@api.delete("/persons/{person_id}", response_model=DeletePersonResponse)
def persons_delete(
    person_id: uuid.UUID,
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    action, removed = services.delete_person(session, person_id, context.manager)
    return DeletePersonResponse(action=action, embeddings_removed=removed)


async def _read_uploads(files: list[UploadFile]) -> list[tuple[str, bytes]]:
    if len(files) > MAX_PHOTOS_PER_REQUEST:
        raise ApiError(
            "too_many_files",
            f"at most {MAX_PHOTOS_PER_REQUEST} photos per request (got {len(files)})",
            413,
        )
    photos: list[tuple[str, bytes]] = []
    total = 0
    for upload in files:
        # Read in chunks with a running counter so an oversized part (or the
        # aggregate) is rejected before it is fully resident in memory.
        buffer = bytearray()
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            buffer.extend(chunk)
            total += len(chunk)
            if len(buffer) > MAX_PHOTO_BYTES:
                raise ApiError(
                    "payload_too_large",
                    f"photo '{upload.filename}' exceeds {MAX_PHOTO_BYTES // (1024 * 1024)} MB",
                    413,
                )
            if total > MAX_UPLOAD_TOTAL_BYTES:
                raise ApiError(
                    "payload_too_large",
                    f"total upload exceeds {MAX_UPLOAD_TOTAL_BYTES // (1024 * 1024)} MB",
                    413,
                )
        photos.append((upload.filename or "photo.jpg", bytes(buffer)))
    return photos


@api.post("/persons/{person_id}/photos", response_model=EnrollResponse)
async def persons_add_photos(
    person_id: uuid.UUID,
    files: list[UploadFile],
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    photos = await _read_uploads(files)
    person, created, summary = services.enroll_photos(
        session, person_id, context.enrollment, photos=photos
    )
    return EnrollResponse(
        person=_person_out(person) if person else None,
        created=created,
        accepted=summary.accepted_count,
        verdicts=_verdicts(summary),
    )


@api.post("/persons/enroll", response_model=EnrollResponse)
async def persons_enroll_new(
    files: list[UploadFile],
    name: str = Form(...),
    employee_code: str | None = Form(None),
    department: str | None = Form(None),
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    """Upsert person + photos in one multipart request (the page enroll flow)."""
    photos = await _read_uploads(files)
    person, created, summary = services.enroll_photos(
        session,
        None,
        context.enrollment,
        name=name,
        employee_code=employee_code or None,
        department=department or None,
        photos=photos,
    )
    return EnrollResponse(
        person=_person_out(person) if person else None,
        created=created,
        accepted=summary.accepted_count,
        verdicts=_verdicts(summary),
    )


@api.get("/persons/{person_id}/thumbnail")
def persons_thumbnail(
    person_id: uuid.UUID, context: AppContext = Depends(get_context)
):
    """Crops live under data/ - served ONLY through this authenticated route."""
    path = services.thumbnail_file(person_id, context.manager)
    if path is None:
        raise ApiError("not_found", "no thumbnail for this person", 404)
    return FileResponse(path, media_type="image/png")


# --------------------------------------------------------------------- cameras


@api.get("/cameras", response_model=list[CameraOut])
def cameras_list(session: Session = Depends(get_db)):
    return [_camera_out(c) for c in services.list_cameras(session)]


@api.post("/cameras", response_model=CameraOut, status_code=201)
def cameras_create(payload: CameraCreate, session: Session = Depends(get_db)):
    camera = services.create_camera(
        session,
        name=payload.name,
        source=payload.source,
        role=payload.role,
        gate_name=payload.gate,
        type_=payload.type,
        detect_only=payload.detect_only,
    )
    return _camera_out(camera)


@api.patch("/cameras/{camera_id}", response_model=CameraOut)
def cameras_update(
    camera_id: uuid.UUID, payload: CameraUpdate, session: Session = Depends(get_db)
):
    camera = services.update_camera(
        session,
        camera_id,
        source=payload.source,
        role=payload.role,
        gate_name=payload.gate,
        type_=payload.type,
        detect_only=payload.detect_only,
        enabled=payload.enabled,
    )
    return _camera_out(camera)


@api.delete("/cameras/{camera_id}", response_model=MessageResponse)
def cameras_delete(camera_id: uuid.UUID, session: Session = Depends(get_db)):
    action = services.remove_camera(session, camera_id)
    return MessageResponse(message=f"camera {action}")


@api.post("/cameras/{camera_id}/probe", response_model=ProbeOut)
def cameras_probe(
    camera_id: uuid.UUID,
    duration: float = Query(5.0, ge=1.0, le=30.0),
    session: Session = Depends(get_db),
):
    result = services.probe_camera(session, camera_id, duration)
    return ProbeOut(**dataclasses.asdict(result))


@api.get("/cameras/{camera_id}/stream")
def cameras_stream(
    camera_id: uuid.UUID,
    context: AppContext = Depends(get_context),
):
    """MJPEG live view. Encodes JPEG only while this client is connected.

    The camera is resolved in a SHORT-LIVED session that closes before the
    StreamingResponse is returned. A long-lived <img> tile must never pin a
    pooled DB connection for the lifetime of the stream (pool exhaustion).
    """
    import anyio
    import cv2

    with context.session_factory() as session:
        camera = services.get_camera_by_id(session, camera_id)
        name = camera.name
    if not context.manager.running:
        raise ApiError("service_stopped", "camera service is not running", 409)
    hub = context.frame_hub

    def _encode(frame):
        ok, encoded = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, STREAM_JPEG_QUALITY]
        )
        return encoded.tobytes() if ok else None

    async def generate():
        # ASYNC generator: a sync StreamingResponse generator pins one
        # threadpool worker for the whole (possibly hours-long) stream, so a
        # handful of live tiles would starve every other sync endpoint. Here
        # the event loop polls the hub and offloads only the per-frame JPEG
        # encode, holding a worker thread for milliseconds at a time.
        hub.register_viewer(name)
        try:
            last_sequence = 0
            min_interval = 1.0 / STREAM_MAX_FPS
            while context.manager.running:
                item = hub.latest(name, last_sequence)
                if item is None:
                    await anyio.sleep(STREAM_POLL_INTERVAL)
                    continue
                last_sequence, frame = item
                payload = await anyio.to_thread.run_sync(_encode, frame)
                if payload is None:
                    continue
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(payload)).encode()
                    + b"\r\n\r\n"
                    + payload
                    + b"\r\n"
                )
                await anyio.sleep(min_interval)
        finally:
            hub.unregister_viewer(name)

    return StreamingResponse(
        generate(), media_type="multipart/x-mixed-replace; boundary=frame"
    )


# ----------------------------------------------------------------------- gates


@api.get("/gates", response_model=list[GateOut])
def gates_list(session: Session = Depends(get_db)):
    return [
        GateOut(
            id=g.id,
            name=g.name,
            description=g.description,
            cameras=sorted(c.name for c in g.cameras),
        )
        for g in services.list_gates(session)
    ]


@api.post("/gates", response_model=GateOut, status_code=201)
def gates_create(payload: GateCreate, session: Session = Depends(get_db)):
    gate = services.create_gate(session, payload.name, payload.description)
    return GateOut(id=gate.id, name=gate.name, description=gate.description, cameras=[])


@api.delete("/gates/{name}", response_model=MessageResponse)
def gates_delete(name: str, session: Session = Depends(get_db)):
    services.remove_gate(session, name)
    return MessageResponse(message=f"gate '{name}' removed")


# ---------------------------------------------------------------------- events


def event_filters(
    date_from: str | None = Query(None, description="YYYY-MM-DD (local)"),
    date_to: str | None = Query(None, description="YYYY-MM-DD (local)"),
    person: str | None = None,
    camera: str | None = None,
    direction: str | None = None,
    spoof: bool | None = None,
    unknown: bool = False,
) -> dict:
    direction = direction or None
    if direction is not None and direction not in ("in", "out"):
        raise ApiError(
            "validation_error", f"invalid direction '{direction}'", 422
        )

    def parse_day(value: str | None, end: bool) -> datetime | None:
        if not value:
            return None
        try:
            day = datetime.strptime(value, "%Y-%m-%d")
        except ValueError as exc:
            raise ApiError("validation_error", f"invalid date '{value}'", 422) from exc
        if end:
            day = day.replace(hour=23, minute=59, second=59, microsecond=999999)
        return day.astimezone(timezone.utc)

    return {
        "since": parse_day(date_from, end=False),
        "until": parse_day(date_to, end=True),
        "person_name": person,
        "camera_name": camera,
        "direction": direction,
        "is_spoof": spoof,
        "unknown_only": unknown,
    }


@api.get("/events", response_model=EventsPage)
def events_list(
    filters: dict = Depends(event_filters),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    session: Session = Depends(get_db),
):
    rows, total = services.list_events(session, **filters, limit=limit, offset=offset)
    return EventsPage(
        items=[_event_out(e) for e in rows], total=total, limit=limit, offset=offset
    )


@api.get("/events/csv")
def events_csv(
    filters: dict = Depends(event_filters), session: Session = Depends(get_db)
):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return StreamingResponse(
        services.events_csv(session, **filters),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="events_{stamp}.csv"'},
    )


@api.get("/events/today-stats", response_model=TodayStats)
def events_today_stats(session: Session = Depends(get_db)):
    return TodayStats(**services.today_stats(session))


# --------------------------------------------------------------------- service


@api.get("/service/status", response_model=ServiceStatusOut)
def service_status(context: AppContext = Depends(get_context)):
    return _status_out(services.service_status(context.manager))


@api.post("/service/start", response_model=ServiceStatusOut)
def service_start(context: AppContext = Depends(get_context)):
    return _status_out(services.service_start(context.manager))


@api.post("/service/stop", response_model=ServiceStatusOut)
def service_stop(context: AppContext = Depends(get_context)):
    return _status_out(services.service_stop(context.manager))


@api.post("/service/restart", response_model=ServiceStatusOut)
def service_restart(context: AppContext = Depends(get_context)):
    return _status_out(services.service_restart(context.manager))
