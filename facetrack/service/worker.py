"""Per-camera processing worker: detect -> track -> recognize -> anti-spoof.

Owns its SCRFD detector and BYTETracker (both per-camera by design: SCRFD
mutates an anchor cache during detect; the tracker is stateful per stream).
Heavy inference (ArcFace/MiniFASNet) goes through SharedModels' single lock;
FAISS lookups through LockedStore. Events are enqueued to the EventWriter -
this thread never touches SQLAlchemy.

CPU shape: detection runs every processed frame; embedding runs only on
selected frames per track (face tall enough, near the largest seen so far)
and stops once the identity side is decided.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

from facetrack.config import Settings
from facetrack.db.models import utcnow
from facetrack.service.capture import CaptureThread
from facetrack.service.inference import LockedStore, SharedModels
from facetrack.service.state import TrackRecord, TrackResolution, TrackStateMachine, TrackStatus
from facetrack.service.writer import EventJob, EventWriter

logger = logging.getLogger(__name__)

IOU_MATCH_THRESHOLD = 0.3
# Re-embed only when the face is at least this fraction of the track's
# largest seen face ("prefer the largest crop" without starving on jitter).
EMBED_HEIGHT_RATIO = 0.9
FRAME_WAIT_TIMEOUT = 1.0


class FrameSink(Protocol):
    """Receives annotated frames; ``wants`` lets workers skip the annotation
    copy entirely when nobody is watching (zero idle cost)."""

    def wants(self, camera_name: str) -> bool: ...
    def push(self, camera_name: str, frame: np.ndarray) -> None: ...


@dataclass(frozen=True, slots=True)
class CameraInfo:
    """The slice of the cameras row the worker needs (detached from the ORM)."""

    id: uuid.UUID
    name: str
    role: str  # entry | exit | monitor
    detect_only: bool


@dataclass(frozen=True, slots=True)
class WorkerStats:
    frames_processed: int
    tracks_seen: int
    confirmed: int
    unknown: int
    spoof: int
    spoof_inconclusive: int
    unresolved: int
    presence: int


def iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Intersection-over-union of two xyxy boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0 else 0.0


def associate_track_to_face(track_box: np.ndarray, faces: list) -> object | None:
    """Best-IoU face for a tracker box (uniface returns no index mapping)."""
    best, best_iou = None, IOU_MATCH_THRESHOLD
    for face in faces:
        score = iou(track_box, face.bbox[:4])
        if score > best_iou:
            best, best_iou = face, score
    return best


def direction_meta(role: str) -> dict:
    """camera.role -> event meta; monitor cameras carry no direction."""
    if role == "entry":
        return {"direction": "in"}
    if role == "exit":
        return {"direction": "out"}
    return {}


class CameraWorker(threading.Thread):
    """Processing loop for one camera."""

    def __init__(
        self,
        camera: CameraInfo,
        capture: CaptureThread,
        detector,  # per-camera SCRFD (or fake in tests)
        tracker,  # per-camera BYTETracker (or fake in tests)
        state_machine: TrackStateMachine,
        writer: EventWriter,
        settings: Settings,
        shared: SharedModels | None = None,  # None for detect_only cameras
        store: LockedStore | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        frame_sink: FrameSink | None = None,
    ) -> None:
        super().__init__(name=f"worker-{camera.name}", daemon=True)
        if not camera.detect_only and (shared is None or store is None):
            raise ValueError("recognition cameras need shared models and a store")
        self.camera = camera
        self.capture = capture
        self.detector = detector
        self.tracker = tracker
        self.state_machine = state_machine
        self.writer = writer
        self.settings = settings
        self.shared = shared
        self.store = store
        self._clock = clock
        self._frame_sink = frame_sink
        self._stop_event = threading.Event()

        self._tracks: dict[int, TrackRecord] = {}
        self._last_seen: dict[int, int] = {}  # track_id -> processed-frame index
        self._presence_logged: set[int] = set()  # detect_only: one per track
        self._inconclusive_logged: set[int] = set()
        self._throttle_stamp = float("-inf")  # unknown/presence per-camera throttle
        self._frame_index = 0
        self._stats = {
            "frames": 0,
            "tracks": 0,
            "confirmed": 0,
            "unknown": 0,
            "spoof": 0,
            "spoof_inconclusive": 0,
            "unresolved": 0,
            "presence": 0,
        }

    # ------------------------------------------------------------------ api

    def stop(self) -> None:
        self._stop_event.set()

    @property
    def stats(self) -> WorkerStats:
        s = self._stats
        return WorkerStats(
            frames_processed=s["frames"],
            tracks_seen=s["tracks"],
            confirmed=s["confirmed"],
            unknown=s["unknown"],
            spoof=s["spoof"],
            spoof_inconclusive=s["spoof_inconclusive"],
            unresolved=s["unresolved"],
            presence=s["presence"],
        )

    # --------------------------------------------------------------- thread

    def run(self) -> None:
        logger.info("[%s] worker started (role=%s, detect_only=%s)",
                    self.camera.name, self.camera.role, self.camera.detect_only)
        last_sequence = 0
        raw_counter = 0
        every_n = max(1, self.settings.capture.process_every_n_frames)
        try:
            while not self._stop_event.is_set():
                item = self.capture.wait_for_frame(last_sequence, timeout=FRAME_WAIT_TIMEOUT)
                if item is None:
                    if self.capture.finished:  # file EOF or capture crash
                        break
                    continue
                last_sequence, frame = item
                raw_counter += 1
                if raw_counter % every_n != 0:
                    continue
                self.process_frame(frame)
        except Exception:
            logger.exception("[%s] worker crashed", self.camera.name)
        finally:
            self._finalize_remaining_tracks()
            logger.info("[%s] worker stopped", self.camera.name)

    # ---------------------------------------------------------- frame logic

    def process_frame(self, frame: np.ndarray) -> None:
        """One processed frame end to end (public for deterministic tests)."""
        self._frame_index += 1
        self._stats["frames"] += 1

        faces = self.detector.detect(frame)
        if faces:
            detections = np.array(
                [[*face.bbox[:4], face.confidence] for face in faces], dtype=np.float32
            )
        else:
            detections = np.empty((0, 5), dtype=np.float32)
        tracks = self.tracker.update(detections)  # (M,5) [x1,y1,x2,y2,track_id]

        annotated = (
            frame.copy()
            if self._frame_sink is not None and self._frame_sink.wants(self.camera.name)
            else None
        )

        for row in tracks:
            track_box = row[:4]
            track_id = int(row[4])  # uniface returns track_id as float
            record = self._tracks.get(track_id)
            if record is None:
                record = self.state_machine.new_track(track_id)
                self._tracks[track_id] = record
                self._stats["tracks"] += 1
            self._last_seen[track_id] = self._frame_index

            face = associate_track_to_face(track_box, faces)
            if self.camera.detect_only:
                self._handle_presence(record)
            elif face is not None:
                self._handle_recognition(frame, record, face)

            if annotated is not None:
                self._draw_track(annotated, track_box, record)

        self._reap_lost_tracks()
        if annotated is not None:
            self._frame_sink.push(self.camera.name, annotated)

    # ------------------------------------------------------- recognition path

    def _handle_recognition(self, frame: np.ndarray, record: TrackRecord, face) -> None:
        face_height = float(face.bbox[3] - face.bbox[1])
        record.max_face_height = max(record.max_face_height, face_height)
        # The absolute floor gates ALL state-machine input; the largest-crop
        # ratio gates ONLY the embedding (it selects good ArcFace crops - it
        # must not ration MiniFASNet votes, or a face that peaked and recedes
        # never reaches a spoof verdict and a decided identity dies PENDING
        # with its attendance event silently lost).
        spoof_eligible = face_height >= self.settings.recognition.min_face_height_px
        embed_eligible = (
            spoof_eligible
            and face_height >= record.max_face_height * EMBED_HEIGHT_RATIO
        )
        if not spoof_eligible or record.status is not TrackStatus.PENDING:
            return

        # Anti-spoof BEFORE embedding: on the frame where embed exhaustion
        # resolves UNKNOWN, the deciding fake vote must land first - else an
        # unthrottled SPOOF alert degrades to a throttled UNKNOWN event.
        if self.shared.has_antispoof and self.state_machine.needs_spoof_vote(record):
            height, width = frame.shape[:2]
            bbox = (
                max(0, int(face.bbox[0])),
                max(0, int(face.bbox[1])),
                min(width - 1, int(face.bbox[2])),
                min(height - 1, int(face.bbox[3])),
            )
            is_real, confidence = self.shared.spoof_check(frame, bbox)
            resolution = self.state_machine.record_spoof_vote(record, is_real, confidence)
            if record.spoof_inconclusive and record.track_id not in self._inconclusive_logged:
                self._inconclusive_logged.add(record.track_id)
                self._stats["spoof_inconclusive"] += 1
                logger.info(
                    "[%s] track %d spoof-inconclusive after %d checks (treated REAL): %s",
                    self.camera.name,
                    record.track_id,
                    record.spoof_checks,
                    record.spoof_trail_text(),
                )
            self._emit(resolution)
            if record.status is not TrackStatus.PENDING:
                return

        if embed_eligible and self.state_machine.needs_embedding(record):
            embedding = self.shared.embed(frame, face.landmarks)
            match = self.store.search(embedding)
            resolution = self.state_machine.record_observation(
                record, match.person_id, match.name, match.similarity
            )
            self._emit(resolution)

    def _emit(self, resolution: TrackResolution | None) -> None:
        if resolution is None:
            return
        meta = direction_meta(self.camera.role)
        if resolution.status is TrackStatus.CONFIRMED:
            self._stats["confirmed"] += 1
            self._submit(resolution, is_spoof=False, meta=meta)
        elif resolution.status is TrackStatus.SPOOF:
            self._stats["spoof"] += 1
            self._submit(resolution, is_spoof=True, meta=meta)
        elif resolution.status is TrackStatus.UNKNOWN:
            self._stats["unknown"] += 1
            if self._throttle_ok():
                self._submit(resolution, is_spoof=None, meta=meta)

    def _submit(self, resolution: TrackResolution, is_spoof: bool | None, meta: dict) -> None:
        self.writer.submit(
            EventJob(
                camera_id=self.camera.id,
                person_id=resolution.person_id,
                similarity=resolution.similarity,
                captured_at=utcnow(),
                is_spoof=is_spoof,
                track_id=resolution.track_id,
                meta=meta,
            )
        )

    # ------------------------------------------------------ detect-only path

    def _handle_presence(self, record: TrackRecord) -> None:
        if record.track_id in self._presence_logged:
            return
        if not self._throttle_ok():
            return
        self._presence_logged.add(record.track_id)
        self._stats["presence"] += 1
        self.writer.submit(
            EventJob(
                camera_id=self.camera.id,
                person_id=None,
                similarity=0.0,
                captured_at=utcnow(),
                is_spoof=None,
                track_id=record.track_id,
                meta={"detect_only": True, **direction_meta(self.camera.role)},
            )
        )

    def _throttle_ok(self) -> bool:
        """Per-camera throttle for Unknown/presence events."""
        now = self._clock()
        if now - self._throttle_stamp < self.settings.unknown_event_cooldown:
            return False
        self._throttle_stamp = now
        return True

    # ------------------------------------------------------------- lifecycle

    def _reap_lost_tracks(self) -> None:
        buffer_frames = self.settings.tracking.track_buffer
        gone = [
            tid
            for tid, seen in self._last_seen.items()
            if self._frame_index - seen > buffer_frames
        ]
        for track_id in gone:
            record = self._tracks.pop(track_id, None)
            self._last_seen.pop(track_id, None)
            self._presence_logged.discard(track_id)
            # BYTETracker ids are globally monotonic (never reused), so the
            # membership is only needed while the record is alive - without
            # this discard the set grows unboundedly in a 24/7 service.
            self._inconclusive_logged.discard(track_id)
            if record is not None:
                self._log_unresolved(record)

    def _finalize_remaining_tracks(self) -> None:
        for record in self._tracks.values():
            self._log_unresolved(record)
        self._tracks.clear()
        self._last_seen.clear()
        self._presence_logged.clear()
        self._inconclusive_logged.clear()

    def _log_unresolved(self, record: TrackRecord) -> None:
        summary = self.state_machine.finalize_lost(record)
        if summary is not None:
            self._stats["unresolved"] += 1
            logger.info("[%s] %s", self.camera.name, summary)

    # ----------------------------------------------------------------- show

    def _draw_track(self, frame: np.ndarray, box: np.ndarray, record: TrackRecord) -> None:
        import cv2

        x1, y1, x2, y2 = (int(v) for v in box)
        if record.status is TrackStatus.CONFIRMED:
            person_id, _, _ = record.leading_candidate()
            name = record.names.get(record.identity_person_id or "", "?")
            similarity = record.best_similarity.get(record.identity_person_id or "", 0.0)
            label, color = f"{record.track_id} {name} {similarity:.2f}", (0, 255, 0)
        elif record.status is TrackStatus.SPOOF:
            label, color = f"{record.track_id} SPOOF", (0, 0, 255)
        elif record.status is TrackStatus.UNKNOWN:
            label, color = f"{record.track_id} UNKNOWN", (0, 0, 255)
        else:
            label, color = f"{record.track_id} PENDING", (0, 255, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text_y = y1 - 8 if y1 - 8 > 16 else y1 + 20
        cv2.putText(frame, label, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
