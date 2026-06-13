"""Session auth: argon2 password hashing, signed HttpOnly cookie, login backoff."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import secrets
import threading
import time
import uuid
from pathlib import Path

from fastapi import Request
from itsdangerous import BadSignature, URLSafeTimedSerializer
from passlib.context import CryptContext
from sqlalchemy.orm import Session

from facetrack.db.models import User
from facetrack.web.errors import AuthRequired

logger = logging.getLogger(__name__)

SESSION_COOKIE = "facetrack_session"
SESSION_MAX_AGE = 7 * 24 * 3600  # seconds
_BACKOFF_THRESHOLD = 5
_BACKOFF_MAX_SECONDS = 10.0
_BACKOFF_TTL_SECONDS = 900  # forget an IP after 15 min with no new failures
_BACKOFF_MAX_ENTRIES = 4096  # hard cap so many distinct IPs can't grow the dict

_pwd_context = CryptContext(schemes=["argon2"])


def _password_fingerprint(password_hash: str) -> str:
    """Short stable tag of the stored hash; changes when the password changes."""
    return hashlib.sha256(password_hash.encode("utf-8")).hexdigest()[:16]


def hash_password(password: str) -> str:
    return _pwd_context.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return _pwd_context.verify(password, password_hash)
    except ValueError:  # malformed hash
        return False


def ensure_session_secret(settings, env_path: Path = Path(".env")) -> str:
    """Return the session secret, generating + appending to .env on first serve."""
    if settings.session_secret:
        return settings.session_secret
    secret = secrets.token_urlsafe(32)
    line = f"SESSION_SECRET={secret}\n"
    if env_path.exists():
        content = env_path.read_text(encoding="utf-8")
        if not content.endswith("\n"):
            content += "\n"
        env_path.write_text(content + line, encoding="utf-8")
    else:
        env_path.write_text(f"# FaceTrack secrets - gitignored.\n{line}", encoding="utf-8")
    logger.info("Generated SESSION_SECRET into %s", env_path)
    settings.session_secret = secret
    return secret


class SessionAuth:
    """Signs/verifies the session cookie and tracks failed-login backoff."""

    def __init__(self, secret: str) -> None:
        self._serializer = URLSafeTimedSerializer(secret, salt="facetrack-session")
        self._backoff_lock = threading.Lock()
        # source IP -> (consecutive failures, last-failure epoch seconds)
        self._failures: dict[str, tuple[int, float]] = {}

    # ----------------------------------------------------------- cookie

    def create_token(self, user: User) -> str:
        # Bind the cookie to the password fingerprint so changing the password
        # invalidates every existing session (stateless rotation).
        return self._serializer.dumps(
            {"uid": str(user.id), "pv": _password_fingerprint(user.password_hash)}
        )

    def read_token(self, token: str) -> dict | None:
        try:
            return self._serializer.loads(token, max_age=SESSION_MAX_AGE)
        except (BadSignature, ValueError):
            return None

    def set_cookie(self, response, token: str) -> None:
        response.set_cookie(
            SESSION_COOKIE,
            token,
            max_age=SESSION_MAX_AGE,
            httponly=True,  # JS must never read the session
            samesite="lax",  # blocks cross-site POSTs riding the cookie
        )

    def clear_cookie(self, response) -> None:
        response.delete_cookie(SESSION_COOKIE)

    # ---------------------------------------------------------- backoff

    def _prune_locked(self, now: float) -> None:
        """Drop stale/excess entries. Caller holds _backoff_lock."""
        stale = [ip for ip, (_, ts) in self._failures.items() if now - ts > _BACKOFF_TTL_SECONDS]
        for ip in stale:
            del self._failures[ip]
        if len(self._failures) > _BACKOFF_MAX_ENTRIES:
            oldest = sorted(self._failures, key=lambda ip: self._failures[ip][1])
            for ip in oldest[: len(self._failures) - _BACKOFF_MAX_ENTRIES]:
                del self._failures[ip]

    async def throttle(self, client_ip: str) -> None:
        """Delay the response after repeated failures from one source IP."""
        with self._backoff_lock:
            failures = self._failures.get(client_ip, (0, 0.0))[0]
        if failures >= _BACKOFF_THRESHOLD:
            delay = min(2.0 * (failures - _BACKOFF_THRESHOLD + 1), _BACKOFF_MAX_SECONDS)
            await asyncio.sleep(delay)

    def record_failure(self, client_ip: str, username: str) -> None:
        now = time.time()
        with self._backoff_lock:
            count = self._failures.get(client_ip, (0, 0.0))[0] + 1
            self._failures[client_ip] = (count, now)
            self._prune_locked(now)
        logger.warning(
            "Failed login for username %r from %s (%d consecutive failures)",
            username,
            client_ip,
            count,
        )

    def record_success(self, client_ip: str) -> None:
        with self._backoff_lock:
            self._failures.pop(client_ip, None)

    # ------------------------------------------------------- user lookup

    def authenticate(self, session: Session, username: str, password: str) -> User | None:
        import sqlalchemy as sa

        user = session.scalar(sa.select(User).where(User.username == username))
        if user is None:
            # Hash anyway: keep timing comparable for unknown usernames.
            _pwd_context.hash(password[:64])
            return None
        return user if verify_password(password, user.password_hash) else None

    def user_from_request(self, request: Request, session: Session) -> User | None:
        token = request.cookies.get(SESSION_COOKIE)
        if not token:
            return None
        data = self.read_token(token)
        if not data:
            return None
        try:
            user_id = uuid.UUID(data["uid"])
        except (KeyError, ValueError):
            return None
        user = session.get(User, user_id)
        if user is None:
            return None
        # Stale session: the password changed since this cookie was issued.
        if data.get("pv") != _password_fingerprint(user.password_hash):
            return None
        return user


def require_user(request: Request, session: Session, auth: SessionAuth) -> User:
    """Dependency body: the logged-in user or AuthRequired (401/redirect)."""
    user = auth.user_from_request(request, session)
    if user is None:
        raise AuthRequired()
    return user


def client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"
