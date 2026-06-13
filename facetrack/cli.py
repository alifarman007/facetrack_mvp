"""FaceTrack command-line interface (Typer)."""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Optional

import typer

from facetrack import __version__
from facetrack.config import Settings

app = typer.Typer(
    help=f"FaceTrack v{__version__} - facial-recognition attendance CLI.",
    no_args_is_help=True,
)
db_app = typer.Typer(help="Database management (Alembic wrappers).", no_args_is_help=True)
gate_app = typer.Typer(help="Manage gates (entry/exit points).", no_args_is_help=True)
camera_app = typer.Typer(help="Manage cameras.", no_args_is_help=True)
user_app = typer.Typer(help="Manage dashboard/API users.", no_args_is_help=True)
app.add_typer(db_app, name="db")
app.add_typer(gate_app, name="gate")
app.add_typer(camera_app, name="camera")
app.add_typer(user_app, name="user")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
GREEN = (0, 255, 0)  # BGR
RED = (0, 0, 255)
YELLOW = (0, 255, 255)


@app.callback()
def main(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    # Windows pipes/files default to the ANSI code page (e.g. cp1252), where
    # echoing non-ASCII names/paths raises UnicodeEncodeError. No-op on Linux
    # and on the interactive Windows console (already UTF-8).
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    if not verbose:
        logging.getLogger("faiss.loader").setLevel(logging.WARNING)
        logging.getLogger("alembic.runtime.plugins").setLevel(logging.WARNING)


# --------------------------------------------------------------------- helpers


def _fail(message: str) -> typer.Exit:
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    return typer.Exit(code=1)


def _build_engine(settings: Settings, name_resolver=None):
    """Construct the engine, translating store/model errors into clean CLI failures."""
    from facetrack.core.engine import RecognitionEngine
    from facetrack.core.store import StoreError

    typer.echo("Loading models (first run downloads weights - this can take a while)...")
    try:
        return RecognitionEngine(settings, name_resolver=name_resolver)
    except (StoreError, ValueError) as exc:
        raise _fail(str(exc)) from exc


def _open_store(settings: Settings):
    """Open the persisted store, translating corruption errors into clean CLI failures."""
    from facetrack.core.store import FaissStore, StoreError

    try:
        return FaissStore.open(settings.data_dir)
    except (StoreError, ValueError) as exc:  # JSONDecodeError is a ValueError
        raise _fail(str(exc)) from exc


def _require_db(settings: Settings):
    """(engine, session_factory) for DB-backed commands, or a clean failure."""
    from sqlalchemy.exc import ArgumentError, OperationalError

    from facetrack.db.session import (
        DatabaseNotConfiguredError,
        make_session_factory,
        require_engine,
    )

    try:
        engine = require_engine(settings.database_url)
        engine.connect().close()  # fail fast with a clear message
    except DatabaseNotConfiguredError as exc:
        raise _fail(str(exc)) from exc
    except (ArgumentError, ModuleNotFoundError) as exc:
        # ArgumentError text can echo the URL (and so the password) - never
        # include it in output.
        raise _fail(
            "invalid DATABASE_URL (value not shown - it may contain the "
            "password). Expected form: postgresql+psycopg://user:pass@host:5432/dbname"
        ) from exc
    except OperationalError as exc:
        raise _fail(
            f"cannot connect to the database: {exc.orig}. "
            "Is PostgreSQL running? (net start postgresql-x64-16)"
        ) from exc
    return engine, make_session_factory(engine)


def _ensure_store_identity(store, session_factory) -> None:
    """One-time v1 -> v2 store migration (shared logic in facetrack.db.identity)."""
    from facetrack.db.identity import ensure_store_identity
    from facetrack.db.repo import AmbiguousPersonError, RepoError

    try:
        migrated = ensure_store_identity(store, session_factory)
    except AmbiguousPersonError as exc:
        raise _fail(
            f"store migration failed: {exc}. The database already has duplicate "
            "active persons with this name - give one of them an employee code "
            "or deactivate one, then re-run this command (the migration resumes "
            "automatically)."
        ) from exc
    except RepoError as exc:
        raise _fail(f"store migration failed: {exc}") from exc
    if migrated:
        typer.secho(
            f"Migrated {migrated} embedding(s) to UUID identities (store schema v2).",
            fg=typer.colors.GREEN,
        )


def _db_name_resolver(session_factory):
    """Name resolver backed by a snapshot of the persons table."""
    from facetrack.db.repo import display_name_map

    with session_factory() as session:
        mapping = display_name_map(session)
    return mapping.get


def _optional_db_resolver(settings: Settings):
    """Best-effort DB resolver for read-only commands; None if DB unavailable."""
    if not settings.database_url:
        return None
    from sqlalchemy.exc import ArgumentError, OperationalError

    from facetrack.db.session import make_engine, make_session_factory

    try:
        engine = make_engine(settings.database_url)
        engine.connect().close()
        return _db_name_resolver(make_session_factory(engine))
    except (OperationalError, ArgumentError, ModuleNotFoundError):
        typer.secho(
            "Warning: database unreachable or DATABASE_URL invalid - "
            "using local name snapshots.",
            fg=typer.colors.YELLOW,
            err=True,
        )
        return None


@lru_cache(maxsize=1)
def _unicode_font():
    """A Pillow font for names OpenCV's ASCII-only Hershey fonts can't render."""
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    candidates = (
        "C:/Windows/Fonts/Nirmala.ttc",  # Bengali, Devanagari, ... on Windows
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, 18)
        except OSError:
            continue
    return None


def _draw_label(frame, label: str, origin: tuple[int, int], color) -> None:
    """Draw a label; non-ASCII text goes through Pillow (Hershey is ASCII-only)."""
    import cv2

    font = None if label.isascii() else _unicode_font()
    if font is None:
        cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return

    import numpy as np
    from PIL import Image, ImageDraw

    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    # putText's origin is the text baseline; PIL draws from the top-left.
    ImageDraw.Draw(pil).text(
        (origin[0], origin[1] - 17), label, font=font, fill=(color[2], color[1], color[0])
    )
    frame[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- db commands


@db_app.command("status")
def db_status() -> None:
    """Verify connectivity and report the schema revision."""
    from facetrack.db import alembic_runner

    settings = Settings()
    engine, _ = _require_db(settings)
    from facetrack.db.session import check_connection

    version = check_connection(engine)
    typer.secho(f"Connected: {version}", fg=typer.colors.GREEN)

    current = alembic_runner.current_revision(settings.database_url)
    head = alembic_runner.head_revision()
    if current is None:
        typer.echo("Schema: no migrations applied yet - run: facetrack db init")
    elif current == head:
        typer.echo(f"Schema: up to date (revision {current})")
    else:
        typer.echo(f"Schema: at {current}, behind head {head} - run: facetrack db upgrade")


def _apply_migrations(verb: str) -> None:
    from facetrack.db import alembic_runner

    settings = Settings()
    _require_db(settings)
    typer.echo(f"{verb} database schema...")
    alembic_runner.upgrade_to_head(settings.database_url)
    typer.secho(
        f"Schema is at revision {alembic_runner.head_revision()}.", fg=typer.colors.GREEN
    )


@db_app.command("init")
def db_init() -> None:
    """Create/upgrade all tables (alembic upgrade head)."""
    _apply_migrations("Initializing")


@db_app.command("upgrade")
def db_upgrade() -> None:
    """Apply pending migrations (alembic upgrade head)."""
    _apply_migrations("Upgrading")


# -------------------------------------------------------------- gate commands


@gate_app.command("add")
def gate_add(
    name: str = typer.Argument(..., help="Gate name (unique)."),
    description: Optional[str] = typer.Option(None, "--description"),
) -> None:
    """Create a gate."""
    from facetrack.db.repo import RepoError, create_gate

    _, session_factory = _require_db(Settings())
    try:
        with session_factory() as session:
            create_gate(session, name, description)
            session.commit()
    except RepoError as exc:
        raise _fail(str(exc)) from exc
    typer.secho(f"Gate '{name}' created.", fg=typer.colors.GREEN)


@gate_app.command("list")
def gate_list() -> None:
    """List gates and their cameras."""
    from facetrack.db.repo import list_gates

    _, session_factory = _require_db(Settings())
    with session_factory() as session:
        gates = list_gates(session)
        if not gates:
            typer.echo("No gates defined.")
            return
        for gate in gates:
            cameras = ", ".join(sorted(c.name for c in gate.cameras)) or "-"
            desc = f"  ({gate.description})" if gate.description else ""
            typer.echo(f"  {gate.name}{desc}  cameras: {cameras}")
    typer.echo(f"{len(gates)} gate(s).")


@gate_app.command("remove")
def gate_remove(name: str = typer.Argument(..., help="Gate name.")) -> None:
    """Delete a gate (refused while cameras reference it)."""
    from facetrack.db.repo import RepoError, remove_gate

    _, session_factory = _require_db(Settings())
    try:
        with session_factory() as session:
            remove_gate(session, name)
            session.commit()
    except RepoError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"Gate '{name}' removed.")


# ------------------------------------------------------------ camera commands


@camera_app.command("add")
def camera_add(
    name: str = typer.Option(..., "--name", help="Camera name (unique)."),
    source: str = typer.Option(..., "--source", help='Webcam index ("0") or rtsp:// URL.'),
    role: str = typer.Option(..., "--role", help="entry | exit | monitor."),
    gate: Optional[str] = typer.Option(
        None, "--gate", help="Gate name (required for entry/exit, forbidden for monitor)."
    ),
    type_: Optional[str] = typer.Option(
        None, "--type", help="webcam | rtsp | http | file (inferred from --source when omitted)."
    ),
    detect_only: bool = typer.Option(
        False,
        "--detect-only",
        help="Presence detection only - skip recognition and anti-spoofing (open areas).",
    ),
) -> None:
    """Register a camera."""
    from facetrack.db.repo import RepoError, create_camera

    _, session_factory = _require_db(Settings())
    try:
        with session_factory() as session:
            camera = create_camera(session, name, source, role, gate, type_, detect_only)
            session.commit()
            summary = f"role={camera.role}" + (f", gate={gate}" if gate else "")
            if detect_only:
                summary += ", detect-only"
    except RepoError as exc:
        raise _fail(str(exc)) from exc
    typer.secho(f"Camera '{name}' created ({summary}).", fg=typer.colors.GREEN)


@camera_app.command("list")
def camera_list() -> None:
    """List cameras."""
    from facetrack.db.repo import list_cameras

    _, session_factory = _require_db(Settings())
    with session_factory() as session:
        cameras = list_cameras(session)
        if not cameras:
            typer.echo("No cameras registered.")
            return
        for camera in cameras:
            gate_name = camera.gate.name if camera.gate else "-"
            state = "" if camera.enabled else "  [disabled]"
            typer.echo(
                f"  {camera.name}: source={camera.source} type={camera.type} "
                f"role={camera.role} gate={gate_name}{state}"
            )
    typer.echo(f"{len(cameras)} camera(s).")


@camera_app.command("test")
def camera_test(
    name: str = typer.Option(..., "--name", help="Registered camera name."),
    show: bool = typer.Option(False, "--show", help="Display frames during the probe."),
    duration: float = typer.Option(
        5.0, "--duration", help="Probe length in seconds (window closes automatically)."
    ),
) -> None:
    """Timed source probe: open, first-frame latency, resolution, measured FPS."""
    import cv2

    from facetrack.db.repo import get_camera

    settings = Settings()
    _, session_factory = _require_db(settings)
    with session_factory() as session:
        cam = get_camera(session, name)
        if cam is None:
            raise _fail(f"no camera named '{name}' - register it with: facetrack camera add")
        source, source_type = cam.source, cam.type

    typer.echo(f"Probing '{name}' (type={source_type}, source={source}) for {duration:.0f}s...")

    from facetrack.service.probe import probe_source

    def display(frame) -> bool:
        cv2.imshow(f"FaceTrack probe - {name}", frame)
        return (cv2.waitKey(1) & 0xFF) != 27

    try:
        result = probe_source(source, duration, on_frame=display if show else None)
    finally:
        if show:
            cv2.destroyAllWindows()
    if not result.ok:
        typer.secho(f"Probe FAILED: {result.message}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    typer.secho(
        f"Probe complete: {result.width}x{result.height}, ~{result.fps:.1f} FPS over "
        f"{result.duration:.1f}s, first frame in {result.first_frame_seconds:.2f}s - "
        "source OK.",
        fg=typer.colors.GREEN,
    )


@camera_app.command("remove")
def camera_remove(
    name: str = typer.Option(..., "--name", help="Camera name."),
) -> None:
    """Delete a camera, or disable it if events reference it."""
    from facetrack.db.repo import RepoError, remove_or_disable_camera

    _, session_factory = _require_db(Settings())
    try:
        with session_factory() as session:
            action = remove_or_disable_camera(session, name)
            session.commit()
    except RepoError as exc:
        raise _fail(str(exc)) from exc
    if action == "deleted":
        typer.echo(f"Camera '{name}' deleted (no events referenced it).")
    else:
        typer.echo(f"Camera '{name}' disabled (recognition events reference it).")


# ------------------------------------------------------------ person commands


@app.command()
def enroll(
    name: str = typer.Option(..., "--name", help="Person name to enroll."),
    photo: list[Path] = typer.Option(
        [], "--photo", help="Photo file with exactly one face; repeatable."
    ),
    folder: Optional[Path] = typer.Option(
        None, "--folder", help="Folder whose images are all enrolled."
    ),
    employee_code: Optional[str] = typer.Option(
        None, "--employee-code", help="Unique business key (recommended)."
    ),
    department: Optional[str] = typer.Option(None, "--department"),
    yes: bool = typer.Option(
        False, "--yes", help="Skip interactive confirmations (for scripts)."
    ),
) -> None:
    """Enroll a person from one or more photos (quality-gated, identity in PostgreSQL)."""
    photos = list(photo)
    if folder is not None:
        if not folder.is_dir():
            raise _fail(f"--folder '{folder}' is not a directory")
        photos.extend(
            sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        )
    if not photos:
        raise _fail("provide at least one --photo or a non-empty --folder")

    settings = Settings()
    _, session_factory = _require_db(settings)

    from facetrack.db.repo import RepoError, resolve_person, upsert_person

    # Identity first (fast failure) - PostgreSQL owns who people are.
    try:
        with session_factory() as session:
            if employee_code:
                # An employee_code match wins and RENAMES the existing person
                # (intended for fixing name typos). A typo in the CODE would
                # silently merge two people - so require explicit confirmation.
                existing = resolve_person(session, name, employee_code)
                if existing is not None and existing.name != name:
                    typer.secho(
                        f"Employee code {employee_code} currently belongs to "
                        f"'{existing.name}'. Continuing will RENAME them to '{name}' "
                        "and attach these photos to that identity.",
                        fg=typer.colors.YELLOW,
                    )
                    if not yes and not typer.confirm("Proceed with the rename?"):
                        raise _fail("aborted - employee code belongs to a different name")
            person, created = upsert_person(session, name, employee_code, department)
            person_id, person_name = str(person.id), person.name
            session.commit()
    except RepoError as exc:
        raise _fail(str(exc)) from exc

    engine = _build_engine(settings)
    _ensure_store_identity(engine.store, session_factory)

    from facetrack.core.enrollment import Enroller
    from facetrack.core.quality import QualityAssessor

    quality = QualityAssessor(settings.min_quality, providers=engine.providers)
    enroller = Enroller(engine.detector, engine.recognizer, quality, engine.store)
    summary = enroller.enroll(person_name, photos, person_id=person_id)

    for result in summary.results:
        if result.accepted:
            typer.secho(f"  [OK]       {result.photo}: {result.message}", fg=typer.colors.GREEN)
        else:
            typer.secho(f"  [REJECTED] {result.photo}: {result.message}", fg=typer.colors.RED)

    if summary.accepted_count == 0 and created:
        # Don't leave an embedding-less person row behind from a failed run -
        # but NEVER delete a person the v1->v2 migration just bound legacy
        # embeddings to (that would orphan the store's person_ids and every
        # future event for them would FK-fail).
        if engine.store.count_by_person_id().get(person_id, 0) == 0:
            with session_factory() as session:
                from facetrack.db.models import Person

                row = session.get(Person, person.id)
                if row is not None:
                    session.delete(row)
                    session.commit()
            typer.echo(f"No photos accepted - person '{person_name}' was not created.")
        else:
            typer.echo(
                f"No photos accepted - '{person_name}' kept (existing embeddings "
                "were migrated onto this identity)."
            )
        raise typer.Exit(code=1)

    status = "new person" if created else "existing person"
    code_note = f", employee code {employee_code}" if employee_code else ""
    typer.echo(
        f"Enrolled '{person_name}' ({status}{code_note}) with "
        f"{summary.accepted_count} of {len(summary.results)} photo(s)."
    )
    if summary.accepted_count == 0:
        raise typer.Exit(code=1)


@app.command("list")
def list_persons() -> None:
    """List persons (database-backed; falls back to local snapshots without a DB)."""
    settings = Settings()
    store = _open_store(settings)

    if not settings.database_url:
        persons = store.list_persons()
        if not persons:
            typer.echo(f"No persons enrolled in {settings.data_dir.resolve()}.")
            return
        typer.secho(
            "(no database configured - showing local name snapshots)",
            fg=typer.colors.YELLOW,
        )
        for person_name, records in sorted(persons.items()):
            typer.echo(f"  {person_name}: {len(records)} embedding(s)")
        return

    _, session_factory = _require_db(settings)
    _ensure_store_identity(store, session_factory)
    counts = store.count_by_person_id()

    import sqlalchemy as sa

    from facetrack.db.models import Person

    with session_factory() as session:
        persons_rows = session.scalars(sa.select(Person).order_by(Person.name)).all()
    if not persons_rows:
        typer.echo("No persons enrolled.")
        return
    for row in persons_rows:
        code = row.employee_code or "-"
        dept = row.department or "-"
        n = counts.get(str(row.id), 0)
        state = "" if row.is_active else "  [inactive]"
        typer.echo(
            f"  {row.name}  code={code}  dept={dept}  embeddings={n}{state}"
        )
    typer.echo(f"{len(persons_rows)} person(s), {store.num_embeddings} embedding(s) total.")


@app.command()
def remove(
    name: str = typer.Option(..., "--name", help="Person name to remove."),
    employee_code: Optional[str] = typer.Option(
        None, "--employee-code", help="Disambiguate duplicate names."
    ),
) -> None:
    """Remove a person: hard-delete if they have no events, else deactivate.

    Embeddings and crops are deleted either way (the person stops matching).
    """
    settings = Settings()
    _, session_factory = _require_db(settings)
    store = _open_store(settings)
    _ensure_store_identity(store, session_factory)

    from facetrack.db.repo import (
        AmbiguousPersonError,
        delete_or_deactivate_person,
        resolve_person,
    )

    try:
        with session_factory() as session:
            person = resolve_person(session, name, employee_code)
            if person is None:
                raise _fail(f"no person named '{name}' found")
            person_id, person_name = str(person.id), person.name
            # Defer crop-FILE deletion until the DB commit and store save are
            # durable - a failed commit must not leave crops half-deleted.
            crop_paths = store.crop_paths_for(person_id)
            removed = store.remove_person_embeddings(person_id, delete_crops=False)
            action = delete_or_deactivate_person(session, person)
            session.commit()
    except AmbiguousPersonError as exc:
        raise _fail(str(exc)) from exc
    store.save()
    store.delete_crop_files(crop_paths)

    if action == "deleted":
        typer.echo(
            f"Removed '{person_name}' entirely (no recorded events); "
            f"deleted {removed} embedding(s) and their crops."
        )
    else:
        typer.echo(
            f"Deactivated '{person_name}' (recognition events kept for history); "
            f"deleted {removed} embedding(s) and their crops."
        )


@app.command()
def run(
    show: bool = typer.Option(False, "--show", help="Open per-camera debug windows (ESC stops)."),
    camera: list[str] = typer.Option(
        [], "--camera", help="Run only these cameras; repeatable (default: all enabled)."
    ),
) -> None:
    """Run the camera service: detect -> track -> recognize -> anti-spoof -> events."""
    settings = Settings()
    _, session_factory = _require_db(settings)

    from facetrack.core.store import StoreError
    from facetrack.service.runner import ServiceError, ServiceRunner, load_camera_infos

    typer.echo("Loading models (first run downloads weights - this can take a while)...")
    try:
        cameras = load_camera_infos(session_factory, list(camera) or None)
        runner = ServiceRunner(settings, session_factory, cameras, show=show)
    except (ServiceError, StoreError, ValueError) as exc:
        raise _fail(str(exc)) from exc

    if runner.store is not None:
        _ensure_store_identity(runner.store, session_factory)

    names = ", ".join(info.name for info, _, _ in cameras)
    typer.secho(f"Starting service with camera(s): {names}", fg=typer.colors.GREEN)
    typer.echo("Ctrl+C stops the service and flushes pending events.")
    runner.run_forever()


@user_app.command("create")
def user_create(username: str = typer.Argument(..., help="Login username.")) -> None:
    """Create a dashboard/API user (prompts for the password, hidden)."""
    import sqlalchemy as sa

    from facetrack.db.models import User
    from facetrack.web.auth import hash_password

    _, session_factory = _require_db(Settings())
    password = typer.prompt("Password", hide_input=True, confirmation_prompt=True)
    if len(password) < 8:
        raise _fail("password must be at least 8 characters")
    with session_factory() as session:
        if session.scalar(sa.select(User).where(User.username == username)) is not None:
            raise _fail(f"user '{username}' already exists (use: facetrack user passwd)")
        session.add(User(username=username, password_hash=hash_password(password)))
        session.commit()
    typer.secho(f"User '{username}' created.", fg=typer.colors.GREEN)


@user_app.command("passwd")
def user_passwd(username: str = typer.Argument(..., help="Login username.")) -> None:
    """Change a user's password (prompts, hidden)."""
    import sqlalchemy as sa

    from facetrack.db.models import User
    from facetrack.web.auth import hash_password

    _, session_factory = _require_db(Settings())
    password = typer.prompt("New password", hide_input=True, confirmation_prompt=True)
    if len(password) < 8:
        raise _fail("password must be at least 8 characters")
    with session_factory() as session:
        user = session.scalar(sa.select(User).where(User.username == username))
        if user is None:
            raise _fail(f"no user named '{username}'")
        user.password_hash = hash_password(password)
        session.commit()
    typer.secho(f"Password updated for '{username}'.", fg=typer.colors.GREEN)


@app.command()
def serve(
    host: str = typer.Option(
        "127.0.0.1",
        "--host",
        help="Bind address. Use 0.0.0.0 for LAN access - the dashboard is then "
        "reachable by every device on the network (login required, but traffic "
        "is plain HTTP; only use on trusted office LANs).",
    ),
    port: int = typer.Option(8000, "--port", help="HTTP port."),
) -> None:
    """Web dashboard + REST API + the camera service, in one process."""
    import sqlalchemy as sa
    import uvicorn

    from facetrack.db.models import User
    from facetrack.web.app import create_app
    from facetrack.web.auth import ensure_session_secret

    settings = Settings()
    _, session_factory = _require_db(settings)
    with session_factory() as session:
        if session.scalar(sa.select(sa.func.count()).select_from(User)) == 0:
            raise _fail(
                "no users exist - create one first: facetrack user create admin"
            )
    secret = ensure_session_secret(settings)

    app_instance = create_app(settings, session_factory, session_secret=secret)
    typer.secho(f"FaceTrack serving on http://{host}:{port}", fg=typer.colors.GREEN)
    typer.echo("Ctrl+C stops the server AND the camera service (events are flushed).")
    uvicorn.run(app_instance, host=host, port=port, log_level="info")


# -------------------------------------------------------- recognition commands


@app.command()
def recognize(
    image: Path = typer.Option(..., "--image", help="Image to recognize faces in."),
) -> None:
    """Recognize all faces in a single image."""
    from facetrack.core.imgio import read_image

    frame = read_image(image)
    if frame is None:
        raise _fail(f"could not read image '{image}'")

    settings = Settings()
    engine = _build_engine(settings, name_resolver=_optional_db_resolver(settings))
    results = engine.recognize(frame)
    if not results:
        typer.echo("No faces detected.")
        return

    for result in results:
        color = typer.colors.GREEN if result.name != "Unknown" else typer.colors.RED
        typer.secho(
            f"  {result.name}  similarity={result.similarity:.2f}  bbox={result.bbox}",
            fg=color,
        )


@app.command()
def events(
    today: bool = typer.Option(False, "--today", help="Only events since local midnight."),
    person: Optional[str] = typer.Option(None, "--person", help="Filter by person name."),
    camera: Optional[str] = typer.Option(None, "--camera", help="Filter by camera name."),
    limit: int = typer.Option(50, "--limit", help="Max rows (newest first)."),
) -> None:
    """Show recognition events (stored UTC, displayed in local time)."""
    settings = Settings()
    _, session_factory = _require_db(settings)

    from facetrack.db.repo import query_events

    since = None
    if today:
        # Naive local midnight -> astimezone resolves the UTC offset for THAT
        # wall-clock time (DST-correct), unlike pinning now's offset.
        local_midnight = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        since = local_midnight.astimezone(timezone.utc)

    with session_factory() as session:
        rows = query_events(
            session, since=since, person_name=person, camera_name=camera, limit=limit
        )
        if not rows:
            typer.echo("No events match.")
            return
        typer.secho(
            f"  {'TIME':<19}  {'PERSON':<24} {'CAMERA':<18} {'DIR':<4} {'SIM':<5} FLAGS",
            bold=True,
        )
        for event in rows:
            captured = event.captured_at
            if captured.tzinfo is None:
                # SQLite hands back naive datetimes; they were stored as UTC.
                captured = captured.replace(tzinfo=timezone.utc)
            local = captured.astimezone()
            person_name = event.person.name if event.person is not None else "Unknown"
            meta = event.meta or {}
            direction = meta.get("direction", "")  # blank for monitor/detect-only
            flags = []
            if event.is_spoof:
                flags.append("SPOOF")
            if meta.get("detect_only"):
                flags.append("presence")
            line = (
                f"  {local:%Y-%m-%d %H:%M:%S}  {person_name:<24} "
                f"{event.camera.name:<18} {direction:<4} "
                f"{event.similarity:.2f}  {' '.join(flags)}"
            )
            if event.is_spoof:
                typer.secho(line, fg=typer.colors.RED, bold=True)
            else:
                typer.echo(line)
    typer.echo(f"{len(rows)} event(s).")


@app.command()
def webcam(
    camera: str = typer.Option(
        "0",
        "--camera",
        help="Webcam index (e.g. 0), or a registered camera NAME with --log-events.",
    ),
    log_events: bool = typer.Option(
        False,
        "--log-events",
        help="Write debounced recognition events to the database (--camera must be a registered camera name).",
    ),
) -> None:
    """Live recognition window - LEGACY quick demo (prefer 'facetrack run' for the service)."""
    import cv2

    settings = Settings()

    event_logger = None
    resolver = None
    source = camera
    if log_events:
        _, session_factory = _require_db(settings)
        from facetrack.db.repo import get_camera
        from facetrack.events import EventDebouncer, EventLogger

        with session_factory() as session:
            cam = get_camera(session, camera)
            if cam is None:
                raise _fail(
                    f"no camera named '{camera}' - register it with: facetrack camera add"
                )
            if not cam.enabled:
                raise _fail(f"camera '{camera}' is disabled")
            camera_id, source = cam.id, cam.source
        resolver = _db_name_resolver(session_factory)
        event_logger = EventLogger(
            session_factory,
            camera_id,
            EventDebouncer(settings.event_cooldown_seconds),
        )
        typer.echo(
            f"Logging events for camera '{camera}' "
            f"(cooldown {settings.event_cooldown_seconds:.0f}s)."
        )
    else:
        resolver = _optional_db_resolver(settings)

    engine = _build_engine(settings, name_resolver=resolver)
    if log_events:
        # Legacy v1 records carry no person_id; without this, every known
        # face would be logged as an Unknown event (NULL person_id) and all
        # known people would share the single Unknown debounce key.
        _ensure_store_identity(engine.store, session_factory)
        engine.set_name_resolver(_db_name_resolver(session_factory))

    capture_source: int | str = int(source) if str(source).strip().isdigit() else source
    capture = cv2.VideoCapture(capture_source)
    if not capture.isOpened():
        raise _fail(f"could not open camera source '{source}'")

    window = "FaceTrack"
    typer.echo("Webcam running - press ESC to quit.")
    fps = 0.0
    try:
        while True:
            started = time.perf_counter()
            grabbed, frame = capture.read()
            if not grabbed:
                typer.secho("Camera frame grab failed - stopping.", fg=typer.colors.RED, err=True)
                break

            results = engine.recognize(frame)
            if event_logger is not None:
                event_logger.log_results(results)

            for result in results:
                known = result.name != "Unknown"
                color = GREEN if known else RED
                x1, y1, x2, y2 = result.bbox
                label = f"{result.name} {result.similarity:.2f}" if known else "Unknown"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                text_y = y1 - 8 if y1 - 8 > 16 else y1 + 20  # keep label on-screen
                _draw_label(frame, label, (x1, text_y), color)

            elapsed = time.perf_counter() - started
            instant = 1.0 / elapsed if elapsed > 0 else 0.0
            fps = instant if fps == 0.0 else 0.9 * fps + 0.1 * instant
            cv2.putText(
                frame, f"FPS: {fps:.1f}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 2
            )

            cv2.imshow(window, frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break
            try:
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break  # window closed via the title-bar X
            except cv2.error:
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app()
