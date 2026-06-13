"""FastAPI application factory: one process = dashboard + API + camera service."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session, sessionmaker

from facetrack.config import Settings
from facetrack.service.frames import FrameHub
from facetrack.service.manager import InferenceRegistry, ServiceManager
from facetrack.web.auth import SessionAuth
from facetrack.web.deps import AppContext
from facetrack.web.enrollment import EnrollmentManager
from facetrack.web.errors import install_error_handlers

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent


def create_app(
    settings: Settings,
    session_factory: sessionmaker[Session],
    *,
    session_secret: str,
    manager: ServiceManager | None = None,
    enrollment: EnrollmentManager | None = None,
    frame_hub: FrameHub | None = None,
) -> FastAPI:
    """Build the app. Tests inject fake manager/enrollment/frame_hub."""
    frame_hub = frame_hub or FrameHub()
    if manager is None:
        registry = InferenceRegistry(settings, session_factory)
        manager = ServiceManager(settings, session_factory, registry, frame_hub)
    if enrollment is None:
        enrollment = EnrollmentManager(settings, manager.registry)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.service.autostart:
            manager.autostart()
        yield
        # Phase 3 shutdown path: joins workers, flushes the writer, summary.
        manager.stop()

    # Docs are served by protected routes below (vendored swagger-ui, no CDN);
    # the built-ins would be public.
    app = FastAPI(
        title="FaceTrack",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.context = AppContext(
        settings=settings,
        session_factory=session_factory,
        manager=manager,
        enrollment=enrollment,
        auth=SessionAuth(session_secret),
        frame_hub=frame_hub,
        templates=Jinja2Templates(directory=WEB_DIR / "templates"),
    )

    install_error_handlers(app)
    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")

    from fastapi import Depends
    from fastapi.openapi.docs import get_swagger_ui_html

    from facetrack.web.api import api, auth_router
    from facetrack.web.deps import current_user
    from facetrack.web.pages import login_router, pages

    app.include_router(auth_router)
    app.include_router(api)
    app.include_router(login_router)
    app.include_router(pages)

    @app.get(
        "/api/openapi.json", include_in_schema=False,
        dependencies=[Depends(current_user)],
    )
    def openapi_schema():
        return app.openapi()

    # 1x1 transparent PNG: get_swagger_ui_html otherwise defaults the favicon
    # to a fastapi.tiangolo.com CDN URL, which violates the no-CDN rule for
    # offline/LAN deployments.
    _BLANK_FAVICON = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    )

    @app.get(
        "/api/docs", include_in_schema=False, dependencies=[Depends(current_user)]
    )
    def swagger_docs():
        return get_swagger_ui_html(
            openapi_url="/api/openapi.json",
            title="FaceTrack API",
            swagger_js_url="/static/swagger-ui-bundle.js",
            swagger_css_url="/static/swagger-ui.css",
            swagger_favicon_url=_BLANK_FAVICON,
        )

    return app
