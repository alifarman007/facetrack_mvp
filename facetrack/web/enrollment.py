"""Web enrollment: the exact CLI Enroller rules over uploaded photo bytes.

Shares the registry's ArcFace + FaissStore (same locks the camera workers
use); owns its own SCRFD + EDifFIQA lazily (neither is thread-safe, so one
enrollment runs at a time behind this manager's lock). If the camera service
is stopped, the registry lazy-inits models on the first request.
"""

from __future__ import annotations

import logging
import tempfile
import threading
from pathlib import Path

from facetrack.config import Settings, resolve_providers
from facetrack.core.enrollment import Enroller, EnrollmentSummary
from facetrack.core.store import sanitize_name
from facetrack.service.manager import InferenceRegistry

logger = logging.getLogger(__name__)


class _SharedRecognizer:
    """Enroller-compatible facade that routes embedding through the shared lock."""

    def __init__(self, shared) -> None:
        self._shared = shared
        self.input_size = shared.recognizer.input_size

    def get_normalized_embedding(self, image, landmarks):
        return self._shared.embed(image, landmarks)


class EnrollmentManager:
    def __init__(self, settings: Settings, registry: InferenceRegistry) -> None:
        self._settings = settings
        self.registry = registry
        self._lock = threading.Lock()  # one enrollment at a time (SCRFD/EDifFIQA)
        self._detector = None
        self._quality = None

    def enroll_photos(
        self, person_id: str, person_name: str, photos: list[tuple[str, bytes]]
    ) -> EnrollmentSummary:
        """(filename, bytes) uploads -> per-photo verdicts, CLI-identical rules."""
        shared, locked_store = self.registry.acquire()
        with self._lock:
            if self._detector is None:
                from facetrack.core.engine import build_detector
                from facetrack.core.quality import QualityAssessor

                providers = resolve_providers(self._settings.device)
                self._detector = build_detector(self._settings, providers)
                self._quality = QualityAssessor(
                    self._settings.min_quality, providers=providers
                )
            enroller = Enroller(
                self._detector, _SharedRecognizer(shared), self._quality, locked_store
            )
            # Write uploads to a temp dir under their original names so the
            # per-photo verdicts read naturally ("photo2.jpg: rejected ...").
            with tempfile.TemporaryDirectory(prefix="facetrack_upload_") as tmp:
                paths: list[Path] = []
                for index, (filename, data) in enumerate(photos):
                    safe = sanitize_name(Path(filename).name) or f"photo{index}"
                    path = Path(tmp) / f"{index:02d}_{safe}"
                    path.write_bytes(data)
                    paths.append(path)
                summary = enroller.enroll(person_name, paths, person_id=person_id)
        return summary
