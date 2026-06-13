"""In-process lifecycle for the camera service under `facetrack serve`.

InferenceRegistry: lazily builds the ONE SharedModels + LockedStore pair the
whole process uses - camera workers and web enrollment share the same
instances and locks, so a person enrolled in the browser is recognizable by
the running service immediately, with no second store fighting over files.

ServiceManager: thread-safe start/stop/restart/status around ServiceRunner.
Each start builds a FRESH runner (trackers and threads are not reusable);
stop runs the Phase 3 shutdown path (worker joins + writer flush + summary).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

from sqlalchemy.orm import Session, sessionmaker

from facetrack.config import Settings, resolve_providers
from facetrack.core.engine import embedding_dim
from facetrack.core.store import FaissStore
from facetrack.db.identity import ensure_store_identity
from facetrack.service.frames import FrameHub
from facetrack.service.inference import LockedStore, SharedModels
from facetrack.service.runner import ServiceError, ServiceRunner, load_camera_infos

logger = logging.getLogger(__name__)


class InferenceRegistry:
    """Process-wide lazy singleton for models + store (thread-safe)."""

    def __init__(self, settings: Settings, session_factory: sessionmaker[Session]) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._lock = threading.Lock()
        self._shared: SharedModels | None = None
        self._store: LockedStore | None = None

    def acquire(self) -> tuple[SharedModels, LockedStore]:
        """Build (once) and return the shared models + locked store.

        Loads the store (model-mismatch guarded) and runs the v1->v2 identity
        migration - every person_id-producing path goes through here.
        """
        with self._lock:
            if self._shared is None:
                logger.info("Loading shared models (first call may download weights)")
                providers = resolve_providers(self._settings.device)
                shared = SharedModels(self._settings, providers)
                store = FaissStore(
                    self._settings.data_dir,
                    recognition_model=self._settings.recognition_model,
                    embedding_dim=embedding_dim(shared.recognizer),
                )
                store.load()  # raises ModelMismatchError on a cross-model index
                locked = LockedStore(store)
                ensure_store_identity(locked, self._session_factory)
                self._shared, self._store = shared, locked
            return self._shared, self._store

    @property
    def store_if_loaded(self) -> LockedStore | None:
        with self._lock:
            return self._store

    def maintenance_store(self):
        """Context manager: a store for delete/list operations WITHOUT loading
        models. Uses the live instance when loaded; otherwise opens the
        persisted store model-agnostically (held under the registry lock so a
        concurrent acquire() cannot race the mutation)."""
        from contextlib import contextmanager

        @contextmanager
        def _ctx():
            with self._lock:
                if self._store is not None:
                    yield self._store
                else:
                    yield LockedStore(FaissStore.open(self._settings.data_dir))

        return _ctx()


@dataclass(frozen=True, slots=True)
class CameraStatus:
    name: str
    role: str
    detect_only: bool
    health: str
    last_frame_age: float | None
    tracks_seen: int
    confirmed: int
    unknown: int
    spoof: int
    unresolved: int


@dataclass(frozen=True, slots=True)
class ServiceStatus:
    running: bool
    started_at: float | None  # epoch seconds, None when stopped
    last_error: str | None
    cameras: list[CameraStatus] = field(default_factory=list)
    events_written: int = 0
    events_suppressed: int = 0
    events_dropped: int = 0


class ServiceManager:
    """Thread-safe start/stop/restart/status for the in-process service."""

    def __init__(
        self,
        settings: Settings,
        session_factory: sessionmaker[Session],
        registry: InferenceRegistry,
        frame_hub: FrameHub,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self.registry = registry
        self.frame_hub = frame_hub
        self._lock = threading.RLock()
        self._runner: ServiceRunner | None = None
        self._started_at: float | None = None
        self._last_error: str | None = None

    # ------------------------------------------------------------- lifecycle

    @property
    def running(self) -> bool:
        with self._lock:
            return self._runner is not None and self._runner.any_worker_alive

    def start(self) -> None:
        """Raises ServiceError if already running or no cameras are enabled."""
        # Resolve cameras + load models WITHOUT the manager lock: the first-run
        # model load can take minutes, and holding the lock would block
        # status/stop/restart the whole time. registry.acquire and
        # load_camera_infos are each independently thread-safe.
        cameras = load_camera_infos(self._session_factory, None)
        needs_recognition = any(not info.detect_only for info, _, _ in cameras)
        shared = locked = None
        if needs_recognition:
            shared, locked = self.registry.acquire()

        with self._lock:
            if self._runner is not None:
                if self._runner.any_worker_alive:
                    raise ServiceError("service is already running")
                # Workers finished naturally (e.g. all file sources ended);
                # flush the stale runner before replacing it, or its EventWriter
                # thread leaks and its shutdown summary is never printed.
                self._runner.shutdown()
                self._runner = None
            try:
                self._runner = ServiceRunner(
                    self._settings,
                    self._session_factory,
                    cameras,
                    frame_sink=self.frame_hub,
                    shared=shared,
                    locked_store=locked,
                )
                self._runner.start_threads()
            except Exception as exc:
                self._last_error = str(exc)
                self._runner = None
                raise
            self._started_at = time.time()
            self._last_error = None
            logger.info("Camera service started (%d camera(s))", len(cameras))

    def stop(self) -> None:
        """Idempotent: joins workers, flushes the writer, prints the summary."""
        with self._lock:
            runner = self._runner
            self._runner = None
            self._started_at = None
        if runner is not None:
            runner.shutdown()
            logger.info("Camera service stopped")

    def restart(self) -> None:
        self.stop()
        self.start()

    def autostart(self) -> None:
        """Best-effort start at serve boot - failure must not kill the server."""
        try:
            self.start()
        except Exception as exc:
            self._last_error = str(exc)
            logger.warning("Service autostart failed: %s", exc)

    # ---------------------------------------------------------------- status

    def status(self) -> ServiceStatus:
        with self._lock:
            runner = self._runner
            started_at = self._started_at
            last_error = self._last_error
        if runner is None:
            return ServiceStatus(running=False, started_at=None, last_error=last_error)
        cameras = []
        for worker, capture in zip(runner.workers, runner.captures):
            stats = worker.stats
            cameras.append(
                CameraStatus(
                    name=worker.camera.name,
                    role=worker.camera.role,
                    detect_only=worker.camera.detect_only,
                    health=capture.health.value,
                    last_frame_age=capture.last_frame_age,
                    tracks_seen=stats.tracks_seen,
                    confirmed=stats.confirmed,
                    unknown=stats.unknown,
                    spoof=stats.spoof,
                    unresolved=stats.unresolved,
                )
            )
        return ServiceStatus(
            running=runner.any_worker_alive,
            started_at=started_at,
            last_error=last_error,
            cameras=cameras,
            events_written=runner.writer.written,
            events_suppressed=runner.writer.suppressed,
            events_dropped=runner.writer.dropped,
        )
