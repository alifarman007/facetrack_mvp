"""Consistent API error shape: {"error": {"code", "message"}}."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse

logger = logging.getLogger(__name__)


class ApiError(Exception):
    """Raise anywhere below a route to produce the standard error envelope."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class AuthRequired(Exception):
    """Unauthenticated access: JSON 401 for /api, redirect for pages."""


def error_response(code: str, message: str, status_code: int) -> JSONResponse:
    return JSONResponse(
        status_code=status_code, content={"error": {"code": code, "message": message}}
    )


def install_error_handlers(app: FastAPI) -> None:
    from sqlalchemy.exc import IntegrityError

    from facetrack.db.repo import AmbiguousPersonError, RepoError
    from facetrack.service.runner import ServiceError

    @app.exception_handler(IntegrityError)
    async def _integrity(request: Request, exc: IntegrityError):
        # A unique business key collided (employee_code / camera name / gate
        # name / username). The failed write is rolled back when get_db's
        # context manager closes the request session.
        return error_response(
            "conflict", "that value is already in use (duplicate unique key)", 409
        )

    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError):
        return error_response(exc.code, exc.message, exc.status_code)

    @app.exception_handler(AuthRequired)
    async def _auth_required(request: Request, exc: AuthRequired):
        if request.url.path.startswith("/api/"):
            return error_response("unauthorized", "login required", 401)
        return RedirectResponse(url="/login", status_code=303)

    @app.exception_handler(AmbiguousPersonError)
    async def _ambiguous(request: Request, exc: AmbiguousPersonError):
        return error_response("ambiguous_person", str(exc), 409)

    @app.exception_handler(RepoError)
    async def _repo_error(request: Request, exc: RepoError):
        return error_response("invalid_request", str(exc), 400)

    @app.exception_handler(ServiceError)
    async def _service_error(request: Request, exc: ServiceError):
        return error_response("service_error", str(exc), 409)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        location = ".".join(str(part) for part in first.get("loc", []))
        message = f"{location}: {first.get('msg', 'invalid request')}"
        return error_response("validation_error", message, 422)
