"""Service orchestration for `facetrack run`.

Spawns one CaptureThread + CameraWorker per enabled camera, a single
EventWriter, and (with --show) renders annotated frames on the MAIN thread -
multi-threaded cv2.imshow is unreliable on Windows.

Shutdown (Ctrl+C / ESC / all file sources ended): stop captures, join
workers, flush the event queue, then print a per-camera summary including
unresolved-track counts (the tuning signal for confirm_matches and camera
placement).
"""

from __future__ import annotations

import logging
import threading
import time

import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker

from facetrack.config import Settings, resolve_providers
from facetrack.core.engine import build_detector, embedding_dim
from facetrack.core.store import FaissStore
from facetrack.service.capture import CaptureThread, resolve_capture_source
from facetrack.service.inference import LockedStore, SharedModels
from facetrack.service.state import TrackStateMachine
from facetrack.service.worker import CameraInfo, CameraWorker
from facetrack.service.writer import EventWriter

logger = logging.getLogger(__name__)


class ServiceError(RuntimeError):
    """Configuration problems surfaced before any thread starts."""


class _AlwaysSink:
    """--show sink: always wants frames, stores them for the cv2 window loop."""

    def __init__(self, push_fn) -> None:
        self._push_fn = push_fn

    def wants(self, camera_name: str) -> bool:
        return True

    def push(self, camera_name: str, frame) -> None:
        self._push_fn(camera_name, frame)


def load_camera_infos(
    session_factory: sessionmaker[Session], camera_names: list[str] | None
) -> list[tuple[CameraInfo, str, str]]:
    """[(info, source, type)] for enabled cameras, optionally filtered by name."""
    from facetrack.db.models import Camera

    with session_factory() as session:
        rows = list(session.scalars(sa.select(Camera).order_by(Camera.name)))
    if camera_names:
        # Repeated --camera values would build TWO capture threads + workers
        # for one camera (double events, second webcam open fails); collapse.
        camera_names = list(dict.fromkeys(camera_names))
        by_name = {row.name: row for row in rows}
        missing = [name for name in camera_names if name not in by_name]
        if missing:
            raise ServiceError(f"unknown camera(s): {', '.join(missing)}")
        disabled = [name for name in camera_names if not by_name[name].enabled]
        if disabled:
            raise ServiceError(f"camera(s) disabled: {', '.join(disabled)}")
        rows = [by_name[name] for name in camera_names]
    else:
        rows = [row for row in rows if row.enabled]
    if not rows:
        raise ServiceError("no enabled cameras - add one with: facetrack camera add")
    return [
        (
            CameraInfo(id=row.id, name=row.name, role=row.role, detect_only=row.detect_only),
            row.source,
            row.type,
        )
        for row in rows
    ]


class ServiceRunner:
    """Builds and supervises all service threads."""

    def __init__(
        self,
        settings: Settings,
        session_factory: sessionmaker[Session],
        cameras: list[tuple[CameraInfo, str, str]],
        *,
        show: bool = False,
        frame_sink=None,
        shared: SharedModels | None = None,
        locked_store: LockedStore | None = None,
    ) -> None:
        self.settings = settings
        self.show = show
        self._cameras = cameras
        self._frames_lock = threading.Lock()
        self._latest_frames: dict[str, object] = {}
        self._shutdown_done = False

        providers = resolve_providers(settings.device)
        needs_recognition = any(not info.detect_only for info, _, _ in cameras)
        self.store: FaissStore | None = None
        self.shared: SharedModels | None = None
        self.locked_store: LockedStore | None = None
        if needs_recognition:
            # Reuse caller-provided instances (serve mode: ONE store + model
            # set process-wide, shared with web enrollment) or build our own
            # (CLI `facetrack run`).
            self.shared = shared or SharedModels(settings, providers)
            if locked_store is not None:
                self.locked_store = locked_store
                self.store = locked_store.store
            else:
                self.store = FaissStore(
                    settings.data_dir,
                    recognition_model=settings.recognition_model,
                    embedding_dim=embedding_dim(self.shared.recognizer),
                )
                self.store.load()  # raises ModelMismatchError on a cross-model index
                self.locked_store = LockedStore(self.store)

        if frame_sink is not None:
            sink = frame_sink
        elif show:
            sink = _AlwaysSink(self._store_frame)
        else:
            sink = None

        self.writer = EventWriter(
            session_factory, cooldown_seconds=settings.event_cooldown_seconds
        )
        self.captures: list[CaptureThread] = []
        self.workers: list[CameraWorker] = []
        for info, source, camera_type in cameras:
            capture = CaptureThread(
                info.name,
                resolve_capture_source(source),
                settings.capture,
                is_file=(camera_type == "file"),
            )
            from uniface import BYTETracker

            worker = CameraWorker(
                info,
                capture,
                detector=build_detector(settings, providers),  # one SCRFD per camera
                tracker=BYTETracker(
                    track_thresh=settings.tracking.track_thresh,
                    track_buffer=settings.tracking.track_buffer,
                    match_thresh=settings.tracking.match_thresh,
                ),
                state_machine=TrackStateMachine(
                    confirm_matches=settings.recognition.confirm_matches,
                    max_embed_attempts=settings.recognition.max_embed_attempts,
                    votes_required=settings.antispoof.votes_required,
                    min_fake_confidence=settings.antispoof.min_fake_confidence,
                    max_checks=settings.antispoof.max_checks,
                    antispoof_enabled=settings.antispoof.enabled
                    and not info.detect_only,
                    similarity_threshold=settings.similarity_threshold,
                ),
                writer=self.writer,
                settings=settings,
                shared=None if info.detect_only else self.shared,
                store=None if info.detect_only else self.locked_store,
                frame_sink=sink,
            )
            self.captures.append(capture)
            self.workers.append(worker)

    # ------------------------------------------------------------------ run

    def start_threads(self) -> None:
        """Start writer, captures, workers - non-blocking (serve mode)."""
        self.writer.start()
        for capture in self.captures:
            capture.start()
        for worker in self.workers:
            worker.start()
        logger.info("Service running with %d camera(s)", len(self.workers))

    @property
    def any_worker_alive(self) -> bool:
        return any(worker.is_alive() for worker in self.workers)

    def run_forever(self) -> None:
        """Blocks until Ctrl+C, ESC (with --show), or every source has ended."""
        try:
            # Thread starts INSIDE try/finally: a KeyboardInterrupt or start
            # failure mid-startup must still run shutdown() and flush events.
            self.start_threads()
            if self.show:
                self._show_loop()
            else:
                while self.any_worker_alive:
                    time.sleep(0.5)
                logger.info("All camera workers finished")
        except KeyboardInterrupt:
            logger.info("Ctrl+C - shutting down")
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        if self._shutdown_done:  # idempotent: manager.stop + lifespan both call
            return
        self._shutdown_done = True
        for capture in self.captures:
            capture.stop()
        for worker in self.workers:
            worker.stop()
        for worker in self.workers:
            if worker.ident is not None:  # join() on a never-started thread raises
                worker.join(timeout=10.0)
        for capture in self.captures:
            if capture.ident is not None:
                capture.join(timeout=5.0)
        stuck = [w.camera.name for w in self.workers if w.is_alive()]
        if stuck:
            logger.warning(
                "Worker(s) still alive after join timeout: %s - their late "
                "events will be counted as dropped",
                ", ".join(stuck),
            )
        self.writer.shutdown()
        self._print_summary()

    # ------------------------------------------------------------------ show

    def _store_frame(self, camera_name: str, frame) -> None:
        with self._frames_lock:
            self._latest_frames[camera_name] = frame

    def _show_loop(self) -> None:
        import cv2

        logger.info("Debug windows open - press ESC in any window to stop")
        while any(worker.is_alive() for worker in self.workers):
            with self._frames_lock:
                frames = dict(self._latest_frames)
            for name, frame in frames.items():
                cv2.imshow(f"FaceTrack - {name}", frame)
            if cv2.waitKey(30) & 0xFF == 27:  # ESC
                break
        cv2.destroyAllWindows()

    # --------------------------------------------------------------- summary

    def _print_summary(self) -> None:
        lines = ["Service summary:"]
        for worker in self.workers:
            stats = worker.stats
            lines.append(
                f"  {worker.camera.name}: {stats.frames_processed} frames, "
                f"{stats.tracks_seen} tracks -> {stats.confirmed} confirmed, "
                f"{stats.unknown} unknown, {stats.spoof} spoof, "
                f"{stats.spoof_inconclusive} spoof-inconclusive, "
                f"{stats.presence} presence, {stats.unresolved} unresolved"
            )
        lines.append(
            f"  events: {self.writer.written} written, "
            f"{self.writer.suppressed} suppressed (secondary cooldown), "
            f"{self.writer.dropped} dropped"
        )
        for line in lines:
            logger.info("%s", line)
