"""Server-rendered pages + htmx fragments.

ONE-KITCHEN RULE: every handler below delegates to the SAME ``web.services``
function its /api/v1 twin uses - these routes only translate to/from HTML.
"""

from __future__ import annotations

import logging
import urllib.parse
import uuid
from datetime import timezone

from fastapi import APIRouter, Depends, Form, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy.orm import Session

from facetrack.web import services
from facetrack.web.api import _read_uploads, event_filters
from facetrack.web.deps import AppContext, current_user, get_context, get_db
from facetrack.web.errors import ApiError

logger = logging.getLogger(__name__)

# Login is the only public page; everything else requires a session.
login_router = APIRouter()
pages = APIRouter(dependencies=[Depends(current_user)])


def _render(context: AppContext, request: Request, template: str, **extra):
    user = None
    try:
        with context.session_factory() as session:
            user = context.auth.user_from_request(request, session)
    except Exception:  # rendering must not die on a session hiccup
        logger.exception("user lookup failed during render")
    return context.templates.TemplateResponse(
        request, template, {"user": user, **extra}
    )


def _event_view(event):
    """Template-friendly event dict (local time string, meta flattened)."""
    captured = event.captured_at
    if captured.tzinfo is None:
        captured = captured.replace(tzinfo=timezone.utc)
    meta = event.meta or {}
    return {
        "local_time": captured.astimezone().strftime("%Y-%m-%d %H:%M:%S"),
        "person": event.person.name if event.person else None,
        "camera": event.camera.name,
        "direction": meta.get("direction"),
        "similarity": event.similarity,
        "is_spoof": event.is_spoof,
        "track_id": event.track_id,
        "detect_only": bool(meta.get("detect_only")),
    }


# ----------------------------------------------------------------------- login


@login_router.get("/login", response_class=HTMLResponse)
def login_page(request: Request, context: AppContext = Depends(get_context)):
    return context.templates.TemplateResponse(request, "login.html", {"user": None})


@login_router.post("/login")
async def login_submit(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    from starlette.concurrency import run_in_threadpool

    from facetrack.web.auth import client_ip

    ip = client_ip(request)
    await context.auth.throttle(ip)
    user = await run_in_threadpool(
        context.auth.authenticate, session, username, password
    )
    if user is None:
        context.auth.record_failure(ip, username)
        return context.templates.TemplateResponse(
            request,
            "login.html",
            {"user": None, "error": "Invalid username or password."},
            status_code=401,
        )
    context.auth.record_success(ip)
    response = RedirectResponse(url="/", status_code=303)
    context.auth.set_cookie(response, context.auth.create_token(user))
    return response


@pages.get("/logout")
def logout(context: AppContext = Depends(get_context)):
    response = RedirectResponse(url="/login", status_code=303)
    context.auth.clear_cookie(response)
    return response


# ------------------------------------------------------------------- dashboard


@pages.get("/", response_class=HTMLResponse)
def dashboard(
    request: Request,
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    return _render(
        context,
        request,
        "dashboard.html",
        status=services.service_status(context.manager),
        stats=services.today_stats(session),
        events=[_event_view(e) for e in services.recent_events(session)],
    )


@pages.get("/partials/service", response_class=HTMLResponse)
def partial_service(request: Request, context: AppContext = Depends(get_context)):
    return _render(
        context, request, "partials/service.html",
        status=services.service_status(context.manager),
    )


@pages.get("/partials/today", response_class=HTMLResponse)
def partial_today(
    request: Request,
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    return _render(
        context, request, "partials/today.html", stats=services.today_stats(session)
    )


@pages.get("/partials/recent", response_class=HTMLResponse)
def partial_recent(
    request: Request,
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    return _render(
        context, request, "partials/recent.html",
        events=[_event_view(e) for e in services.recent_events(session)],
    )


def _service_action(context: AppContext, request: Request, action) -> HTMLResponse:
    try:
        action(context.manager)
    except Exception as exc:  # surfaced in the panel, not as a broken fragment
        logger.warning("service action failed: %s", exc)
    return _render(
        context, request, "partials/service.html",
        status=services.service_status(context.manager),
    )


@pages.post("/dashboard/service/start", response_class=HTMLResponse)
def page_service_start(request: Request, context: AppContext = Depends(get_context)):
    return _service_action(context, request, services.service_start)


@pages.post("/dashboard/service/stop", response_class=HTMLResponse)
def page_service_stop(request: Request, context: AppContext = Depends(get_context)):
    return _service_action(context, request, services.service_stop)


@pages.post("/dashboard/service/restart", response_class=HTMLResponse)
def page_service_restart(request: Request, context: AppContext = Depends(get_context)):
    return _service_action(context, request, services.service_restart)


# ---------------------------------------------------------------------- people


@pages.get("/people", response_class=HTMLResponse)
def people_page(
    request: Request,
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    return _render(
        context, request, "people.html",
        people=services.list_people(session, context.manager),
    )


@pages.post("/people/enroll", response_class=HTMLResponse)
async def people_enroll(
    request: Request,
    files: list[UploadFile],
    name: str = Form(...),
    employee_code: str = Form(""),
    department: str = Form(""),
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    try:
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
    except Exception as exc:
        return _render(
            context, request, "partials/message.html",
            message=f"Enrollment failed: {exc}", error=True,
        )
    return _render(
        context, request, "partials/enroll_result.html",
        person=person, created=created, accepted=summary.accepted_count,
        verdicts=[
            {
                "photo": result.photo.name.split("_", 1)[-1],
                "accepted": result.accepted,
                "message": result.message,
                "quality": result.quality,
            }
            for result in summary.results
        ],
    )


@pages.delete("/people/{person_id}", response_class=HTMLResponse)
def people_delete(
    person_id: uuid.UUID,
    request: Request,
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    try:
        action, removed = services.delete_person(session, person_id, context.manager)
    except ApiError as exc:
        return _render(
            context, request, "partials/message.html", message=exc.message, error=True
        )
    return _render(
        context, request, "partials/message.html",
        message=f"Person {action} ({removed} embedding(s) and crops removed).",
        reload_hint="/people",
    )


# --------------------------------------------------------------------- cameras


@pages.get("/cameras", response_class=HTMLResponse)
def cameras_page(
    request: Request,
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    return _render(
        context, request, "cameras.html",
        cameras=services.list_cameras(session), gates=services.list_gates(session),
    )


@pages.post("/cameras/add", response_class=HTMLResponse)
def cameras_add(
    request: Request,
    name: str = Form(...),
    source: str = Form(...),
    role: str = Form(...),
    gate: str = Form(""),
    detect_only: bool = Form(False),
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    try:
        camera = services.create_camera(
            session, name=name, source=source, role=role,
            gate_name=gate or None, type_=None, detect_only=detect_only,
        )
    except Exception as exc:
        return _render(
            context, request, "partials/message.html",
            message=f"Could not add camera: {exc}", error=True,
        )
    return _render(
        context, request, "partials/message.html",
        message=f"Camera '{camera.name}' created.", reload_hint="/cameras",
    )


@pages.post("/cameras/{camera_id}/toggle", response_class=HTMLResponse)
def cameras_toggle(
    camera_id: uuid.UUID,
    request: Request,
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    camera = services.get_camera_by_id(session, camera_id)
    camera = services.update_camera(session, camera_id, enabled=not camera.enabled)
    return _render(
        context, request, "partials/message.html",
        message=f"Camera '{camera.name}' {'enabled' if camera.enabled else 'disabled'} "
        "(restart the service to apply).",
        reload_hint="/cameras",
    )


@pages.post("/cameras/{camera_id}/probe", response_class=HTMLResponse)
def cameras_probe_page(
    camera_id: uuid.UUID,
    request: Request,
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    camera = services.get_camera_by_id(session, camera_id)
    result = services.probe_camera(session, camera_id)
    return _render(
        context, request, "partials/probe_result.html", name=camera.name, result=result
    )


@pages.delete("/cameras/{camera_id}", response_class=HTMLResponse)
def cameras_delete_page(
    camera_id: uuid.UUID,
    request: Request,
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    try:
        action = services.remove_camera(session, camera_id)
    except Exception as exc:
        return _render(
            context, request, "partials/message.html", message=str(exc), error=True
        )
    return _render(
        context, request, "partials/message.html",
        message=f"Camera {action}.", reload_hint="/cameras",
    )


@pages.post("/gates/add", response_class=HTMLResponse)
def gates_add(
    request: Request,
    name: str = Form(...),
    description: str = Form(""),
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    try:
        gate = services.create_gate(session, name, description or None)
    except Exception as exc:
        return _render(
            context, request, "partials/message.html", message=str(exc), error=True
        )
    return _render(
        context, request, "partials/message.html",
        message=f"Gate '{gate.name}' created.", reload_hint="/cameras",
    )


@pages.delete("/gates/{name}", response_class=HTMLResponse)
def gates_delete_page(
    name: str,
    request: Request,
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    try:
        services.remove_gate(session, name)
    except Exception as exc:
        return _render(
            context, request, "partials/message.html", message=str(exc), error=True
        )
    return _render(
        context, request, "partials/message.html",
        message=f"Gate '{name}' removed.", reload_hint="/cameras",
    )


# ------------------------------------------------------------------------ live


@pages.get("/live", response_class=HTMLResponse)
def live_page(
    request: Request,
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    cameras = [c for c in services.list_cameras(session) if c.enabled]
    return _render(
        context, request, "live.html",
        cameras=cameras, running=context.manager.running,
    )


# ---------------------------------------------------------------------- events


@pages.get("/events", response_class=HTMLResponse)
def events_page(
    request: Request,
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    person: str | None = Query(None),
    camera: str | None = Query(None),
    direction: str | None = Query(None),
    spoof: bool | None = Query(None),
    unknown: bool = Query(False),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    session: Session = Depends(get_db),
    context: AppContext = Depends(get_context),
):
    # Parse filters in the body (not as a dependency) so an invalid filter
    # renders an HTML fragment instead of the API's JSON error envelope.
    try:
        filters = event_filters(
            date_from=date_from, date_to=date_to, person=person, camera=camera,
            direction=direction, spoof=spoof, unknown=unknown,
        )
        rows, total = services.list_events(
            session, **filters, limit=limit, offset=offset
        )
    except ApiError as exc:
        return _render(
            context, request, "partials/message.html", message=exc.message, error=True
        )
    raw = {
        key: value
        for key, value in request.query_params.items()
        if key not in ("limit", "offset") and value
    }
    query_string = urllib.parse.urlencode(raw)
    prev_query = urllib.parse.urlencode(
        {**raw, "limit": limit, "offset": max(0, offset - limit)}
    )
    next_query = urllib.parse.urlencode(
        {**raw, "limit": limit, "offset": offset + limit}
    )
    return _render(
        context, request, "events.html",
        events=[_event_view(e) for e in rows],
        total=total, limit=limit, offset=offset,
        filters=raw, query_string=query_string,
        prev_query=prev_query, next_query=next_query,
    )
