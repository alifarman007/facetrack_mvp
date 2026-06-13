"""FastAPI dependencies: app context, DB session, current user."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from fastapi import Depends, Request
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session, sessionmaker

from facetrack.config import Settings
from facetrack.db.models import User
from facetrack.service.frames import FrameHub
from facetrack.service.manager import ServiceManager
from facetrack.web.auth import SessionAuth, require_user
from facetrack.web.enrollment import EnrollmentManager


@dataclass
class AppContext:
    """Everything routes need, assembled once in create_app (fakeable in tests)."""

    settings: Settings
    session_factory: sessionmaker[Session]
    manager: ServiceManager
    enrollment: EnrollmentManager
    auth: SessionAuth
    frame_hub: FrameHub
    templates: Jinja2Templates


def get_context(request: Request) -> AppContext:
    return request.app.state.context


def get_db(context: AppContext = Depends(get_context)) -> Iterator[Session]:
    with context.session_factory() as session:
        yield session


def current_user(
    request: Request,
    context: AppContext = Depends(get_context),
) -> User:
    """Raises AuthRequired -> 401 JSON for /api, redirect for pages.

    Uses a SHORT-LIVED session (opened and closed here) rather than the
    ``get_db`` generator: a generator dependency's session stays bound to the
    response until the body finishes, so on a long-lived StreamingResponse
    (MJPEG live view) the auth session would pin a pooled DB connection for the
    entire stream and exhaust the pool. ``User`` has no lazy relationships and
    ``expire_on_commit=False``, so its attributes remain readable after close.
    """
    with context.session_factory() as session:
        return require_user(request, session, context.auth)
