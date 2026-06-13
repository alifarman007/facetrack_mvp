"""CameraWorker tests: fakes drive process_frame deterministically."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import numpy as np
import pytest

from facetrack.config import Settings
from facetrack.core.store import Match
from facetrack.service.state import TrackStateMachine
from facetrack.service.worker import (
    CameraInfo,
    CameraWorker,
    associate_track_to_face,
    direction_meta,
    iou,
)

PID_A = "11111111-1111-4111-8111-111111111111"
CAMERA_ID = uuid.uuid4()
FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
LANDMARKS = np.zeros((5, 2), dtype=np.float32)


@dataclass
class FakeFace:
    bbox: np.ndarray
    confidence: float = 0.9
    landmarks: np.ndarray = field(default_factory=lambda: LANDMARKS.copy())


def face(x1=100, y1=100, x2=200, y2=250) -> FakeFace:  # 150px tall by default
    return FakeFace(bbox=np.array([x1, y1, x2, y2], dtype=np.float32))


class FakeDetector:
    def __init__(self) -> None:
        self.faces: list = []

    def detect(self, _frame):
        return self.faces


class FakeTracker:
    """Echoes detections back as tracks with scripted ids (uniface float ids)."""

    def __init__(self) -> None:
        self.track_ids: list[float] = []

    def update(self, detections: np.ndarray) -> np.ndarray:
        if detections.shape[0] == 0:
            return np.empty((0, 5))
        rows = []
        for i, det in enumerate(detections):
            tid = self.track_ids[i] if i < len(self.track_ids) else float(i + 1)
            rows.append([*det[:4], tid])
        return np.array(rows)


class FakeShared:
    def __init__(
        self,
        spoof_real: bool = True,
        antispoof: bool = True,
        spoof_confidence: float = 0.95,
        spoof_schedule: list[tuple[bool, float]] | None = None,
    ) -> None:
        self.has_antispoof = antispoof
        self.spoof_real = spoof_real
        self.spoof_confidence = spoof_confidence
        self.spoof_schedule = spoof_schedule  # per-call (is_real, conf), then last repeats
        self.embed_calls = 0
        self.spoof_calls = 0

    def embed(self, _frame, _landmarks):
        self.embed_calls += 1
        return np.ones(8, dtype=np.float32)

    def spoof_check(self, _frame, _bbox) -> tuple[bool, float]:
        self.spoof_calls += 1
        if self.spoof_schedule is not None:
            index = min(self.spoof_calls - 1, len(self.spoof_schedule) - 1)
            return self.spoof_schedule[index]
        return self.spoof_real, self.spoof_confidence


class FakeStore:
    def __init__(self, match: Match) -> None:
        self.match = match

    def search(self, _embedding) -> Match:
        return self.match


class FakeWriter:
    def __init__(self) -> None:
        self.jobs: list = []

    def submit(self, job) -> None:
        self.jobs.append(job)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make_worker(
    *,
    role: str = "entry",
    detect_only: bool = False,
    match: Match | None = None,
    spoof_real: bool = True,
    antispoof: bool = True,
    spoof_confidence: float = 0.95,
    spoof_schedule: list[tuple[bool, float]] | None = None,
    clock: FakeClock | None = None,
) -> tuple[CameraWorker, FakeDetector, FakeWriter, FakeShared | None]:
    settings = Settings(data_dir="ignored")
    detector = FakeDetector()
    writer = FakeWriter()
    shared = (
        None
        if detect_only
        else FakeShared(
            spoof_real=spoof_real,
            antispoof=antispoof,
            spoof_confidence=spoof_confidence,
            spoof_schedule=spoof_schedule,
        )
    )
    store = None if detect_only else FakeStore(match or Match(PID_A, "Alif", 0.85))
    worker = CameraWorker(
        CameraInfo(id=CAMERA_ID, name="TestCam", role=role, detect_only=detect_only),
        capture=None,  # process_frame is driven directly
        detector=detector,
        tracker=FakeTracker(),
        state_machine=TrackStateMachine(
            confirm_matches=3,
            max_embed_attempts=10,
            votes_required=3,
            min_fake_confidence=0.75,
            max_checks=10,
            antispoof_enabled=antispoof and not detect_only,
            similarity_threshold=settings.similarity_threshold,
        ),
        writer=writer,
        settings=settings,
        shared=shared,
        store=store,
        clock=clock or FakeClock(),
    )
    return worker, detector, writer, shared


def test_iou_and_association() -> None:
    a = np.array([0, 0, 100, 100], dtype=np.float32)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, np.array([200, 200, 300, 300], dtype=np.float32)) == 0.0

    near = face(2, 2, 102, 102)
    far = face(300, 300, 400, 400)
    best = associate_track_to_face(np.array([0, 0, 100, 100]), [far, near])
    assert best is near


def test_direction_meta() -> None:
    assert direction_meta("entry") == {"direction": "in"}
    assert direction_meta("exit") == {"direction": "out"}
    assert direction_meta("monitor") == {}


def test_confirmed_track_emits_exactly_one_event_with_direction() -> None:
    worker, detector, writer, shared = make_worker(role="entry")
    detector.faces = [face()]

    for _ in range(8):  # plenty of frames; must still be exactly one event
        worker.process_frame(FRAME)

    assert len(writer.jobs) == 1
    job = writer.jobs[0]
    assert job.person_id == PID_A
    assert job.is_spoof is False
    assert job.track_id == 1
    assert job.meta == {"direction": "in"}
    assert job.similarity == pytest.approx(0.85)
    # Embedding stopped after confirmation (3 matches), spoofing after the
    # verdict (votes_required = 3 real votes).
    assert shared.embed_calls == 3
    assert shared.spoof_calls == 3
    assert worker.stats.confirmed == 1


def test_spoof_track_marks_event_and_keeps_person() -> None:
    worker, detector, writer, _ = make_worker(role="exit", spoof_real=False)
    detector.faces = [face()]

    for _ in range(5):
        worker.process_frame(FRAME)

    assert len(writer.jobs) == 1
    job = writer.jobs[0]
    assert job.is_spoof is True
    assert job.person_id == PID_A  # who was spoofed
    assert job.meta == {"direction": "out"}
    assert worker.stats.spoof == 1


def test_low_confidence_fakes_end_inconclusive_not_spoof(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Flickery fake checks must not accuse; the track confirms and the
    inconclusive trail is logged once for tuning."""
    import logging

    worker, detector, writer, shared = make_worker(
        spoof_real=False, spoof_confidence=0.60  # below the 0.75 gate: abstains
    )
    detector.faces = [face()]

    with caplog.at_level(logging.INFO, logger="facetrack.service.worker"):
        for _ in range(15):
            worker.process_frame(FRAME)

    assert len(writer.jobs) == 1
    job = writer.jobs[0]
    assert job.is_spoof is False  # confirmed, NOT accused
    assert job.person_id == PID_A
    assert worker.stats.spoof == 0
    assert worker.stats.spoof_inconclusive == 1
    inconclusive_logs = [r.message for r in caplog.records if "spoof-inconclusive" in r.message]
    assert len(inconclusive_logs) == 1  # logged exactly once, with the trail
    assert "abstain 0.60" in inconclusive_logs[0]


def test_unknown_tracks_are_throttled_per_camera() -> None:
    clock = FakeClock()
    worker, detector, writer, _ = make_worker(
        match=Match(None, None, 0.1), clock=clock
    )
    worker.state_machine.max_embed_attempts = 2
    detector.faces = [face()]

    for _ in range(3):  # track 1 resolves UNKNOWN after 2 attempts
        worker.process_frame(FRAME)
    assert len(writer.jobs) == 1
    assert writer.jobs[0].person_id is None

    # A second unknown track inside the cooldown window: counted, not logged.
    worker.tracker.track_ids = [2.0]
    for _ in range(3):
        worker.process_frame(FRAME)
    assert len(writer.jobs) == 1
    assert worker.stats.unknown == 2

    # After the window, a third unknown track logs again.
    clock.now += 31
    worker.tracker.track_ids = [3.0]
    for _ in range(3):
        worker.process_frame(FRAME)
    assert len(writer.jobs) == 2


def test_small_faces_are_not_embedded() -> None:
    worker, detector, writer, shared = make_worker()
    detector.faces = [face(100, 100, 150, 160)]  # 60px tall < 80 minimum

    for _ in range(5):
        worker.process_frame(FRAME)

    assert shared.embed_calls == 0
    assert writer.jobs == []


def test_detect_only_logs_throttled_presence_events() -> None:
    clock = FakeClock()
    worker, detector, writer, shared = make_worker(detect_only=True, role="monitor", clock=clock)
    detector.faces = [face()]

    for _ in range(4):
        worker.process_frame(FRAME)

    assert shared is None
    assert len(writer.jobs) == 1
    job = writer.jobs[0]
    assert job.person_id is None
    assert job.meta == {"detect_only": True}  # monitor: no direction
    assert worker.stats.presence == 1

    # New track within the throttle window: suppressed.
    worker.tracker.track_ids = [2.0]
    worker.process_frame(FRAME)
    assert len(writer.jobs) == 1

    clock.now += 31
    worker.tracker.track_ids = [3.0]
    worker.process_frame(FRAME)
    assert len(writer.jobs) == 2


def test_spoof_voting_continues_after_face_recedes() -> None:
    """Identity decided + abstaining spoof checks, then the face shrinks below
    90% of the max seen: spoof checks must continue (floor-gated only) so
    max_checks resolves inconclusive-REAL and the CONFIRMED event is emitted -
    not a track dying PENDING with the attendance event silently lost."""
    worker, detector, writer, shared = make_worker(
        spoof_real=False, spoof_confidence=0.60  # abstains: below the 0.75 gate
    )
    for height in (150, 160, 170):  # approach: 3/3 matches + 3 abstains
        detector.faces = [face(100, 100, 200, 100 + height)]
        worker.process_frame(FRAME)
    assert writer.jobs == []  # still PENDING: no spoof verdict yet

    detector.faces = [face(100, 100, 200, 202)]  # 102px: 60% of max, above 80 floor
    for _ in range(20):
        worker.process_frame(FRAME)

    assert shared.spoof_calls == 10  # max_checks reached, not frozen at 3
    assert len(writer.jobs) == 1
    assert writer.jobs[0].person_id == PID_A
    assert writer.jobs[0].is_spoof is False
    assert worker.stats.confirmed == 1
    assert worker.stats.spoof_inconclusive == 1


def test_deciding_fake_vote_lands_before_embed_exhaustion() -> None:
    """3rd gated fake due on the exhaustion frame: the spoof vote must run
    BEFORE the embed attempt that would resolve UNKNOWN, so an unthrottled
    SPOOF alert is not downgraded to a throttled UNKNOWN."""
    schedule = [(False, 0.60)] * 7 + [(False, 0.95)] * 5  # abstains, then gated fakes
    worker, detector, writer, shared = make_worker(
        match=Match(None, None, 0.1), spoof_schedule=schedule
    )
    detector.faces = [face()]

    for _ in range(12):
        worker.process_frame(FRAME)

    assert worker.stats.spoof == 1
    assert worker.stats.unknown == 0
    assert len(writer.jobs) == 1
    assert writer.jobs[0].is_spoof is True
    assert shared.spoof_calls == 10  # full configured budget, not max-1


def test_inconclusive_set_pruned_on_reap() -> None:
    """_inconclusive_logged must not grow unboundedly in a 24/7 service."""
    worker, detector, writer, _ = make_worker(
        spoof_real=False, spoof_confidence=0.60
    )
    detector.faces = [face()]
    for _ in range(12):  # drive to spoof-inconclusive (10 abstains)
        worker.process_frame(FRAME)
    assert worker._inconclusive_logged == {1}
    assert worker.stats.spoof_inconclusive == 1

    detector.faces = []
    for _ in range(35):  # > track_buffer: track reaped
        worker.process_frame(FRAME)

    assert worker._inconclusive_logged == set()
    assert worker.stats.spoof_inconclusive == 1  # stat survives the prune


def test_worker_exits_when_capture_finishes() -> None:
    """File EOF or a crashed capture (FAILED) must end the worker promptly
    instead of leaving it polling a dead thread forever."""

    class FinishedCapture:
        finished = True
        ended = True

        def wait_for_frame(self, _last, timeout):
            return None

    worker, _, _, _ = make_worker()
    worker.capture = FinishedCapture()
    worker.run()  # synchronous: must return, not spin

    assert worker.stats.frames_processed == 0


def test_lost_pending_track_is_counted_unresolved(caplog: pytest.LogCaptureFixture) -> None:
    import logging

    worker, detector, writer, _ = make_worker()
    detector.faces = [face()]
    worker.process_frame(FRAME)  # one embed attempt + one spoof vote on track 1

    detector.faces = []  # track disappears
    with caplog.at_level(logging.INFO, logger="facetrack.service.worker"):
        for _ in range(35):  # > track_buffer (30) empty frames
            worker.process_frame(FRAME)

    assert worker.stats.unresolved == 1
    assert any("died unresolved" in r.message for r in caplog.records)
    assert writer.jobs == []  # no event for an unresolved track
