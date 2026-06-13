"""Photo enrollment: detect -> align once -> quality gate -> embed -> store.

Each accepted photo contributes one embedding plus its 112x112 aligned crop
saved under ``data_dir/crops/<name>/<embedding_id>.png``. The crops make a
future recognition-model swap cheap: everyone can be re-embedded from the
stored crops instead of asking for new photos.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
from uniface import face_alignment

from facetrack.core.imgio import read_image, write_image
from facetrack.core.quality import QualityAssessor
from facetrack.core.store import FaissStore

logger = logging.getLogger(__name__)

DEFAULT_ALIGNED_SIZE = 112


class Detector(Protocol):
    def detect(self, image: np.ndarray) -> list: ...


class Recognizer(Protocol):
    def get_normalized_embedding(
        self, image: np.ndarray, landmarks: np.ndarray | None
    ) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class PhotoResult:
    """Outcome of enrolling a single photo."""

    photo: Path
    accepted: bool
    message: str
    quality: float | None = None
    embedding_id: int | None = None


@dataclass(frozen=True, slots=True)
class EnrollmentSummary:
    """Outcome of an enrollment run across all submitted photos."""

    name: str
    results: list[PhotoResult] = field(default_factory=list)

    @property
    def accepted_count(self) -> int:
        return sum(1 for result in self.results if result.accepted)


class Enroller:
    """Turns (name, photos) into quality-gated embeddings in the store."""

    def __init__(
        self,
        detector: Detector,
        recognizer: Recognizer,
        quality: QualityAssessor,
        store: FaissStore,
    ) -> None:
        self.detector = detector
        self.recognizer = recognizer
        self.quality = quality
        self.store = store
        # Align to the recognizer's expected input so the saved crop is the
        # exact tensor source for both today's and any future re-embedding.
        input_size = getattr(recognizer, "input_size", (DEFAULT_ALIGNED_SIZE,))
        self.aligned_size = int(input_size[0])

    def enroll(
        self, name: str, photos: Sequence[Path], person_id: str | None = None
    ) -> EnrollmentSummary:
        """Enroll a person from ``photos``; persists the store if anything was accepted.

        ``person_id`` is the UUID string from the persons table - the DB-backed
        CLI always supplies it (PostgreSQL owns identity); ``None`` is reserved
        for DB-less tests and produces v1-style records.
        """
        results = [self._enroll_photo(person_id, name, Path(photo)) for photo in photos]
        summary = EnrollmentSummary(name=name, results=results)
        if summary.accepted_count:
            self.store.save()
        logger.info(
            "Enrollment for '%s': %d/%d photos accepted",
            name,
            summary.accepted_count,
            len(results),
        )
        return summary

    def _enroll_photo(self, person_id: str | None, name: str, photo: Path) -> PhotoResult:
        image = read_image(photo)
        if image is None:
            return PhotoResult(
                photo, False, "could not read image (missing file or unsupported format)"
            )

        faces = self.detector.detect(image)
        if len(faces) == 0:
            return PhotoResult(photo, False, "no face detected")
        if len(faces) > 1:
            return PhotoResult(
                photo,
                False,
                f"{len(faces)} faces detected - enrollment photos must contain exactly one face",
            )

        face = faces[0]
        aligned, _ = face_alignment(image, face.landmarks, image_size=self.aligned_size)

        check = self.quality.assess_aligned(aligned)
        if not check.passed:
            return PhotoResult(
                photo,
                False,
                f"quality {check.score:.2f} is below the minimum {check.min_quality:.2f}",
                quality=check.score,
            )

        # landmarks=None: the crop is already aligned - embed from this exact
        # crop so the saved file reproduces the embedding bit-for-bit later.
        embedding = self.recognizer.get_normalized_embedding(aligned, None)
        embedding_id = self.store.add_embedding(
            person_id,
            name,
            embedding,
            quality=round(check.score, 4),
            source_photo=str(photo),
        )

        crop_rel = self.store.crop_path(name, embedding_id)
        if not write_image(self.store.data_dir / crop_rel, aligned):
            # Every accepted embedding must have its crop on disk (it is the
            # source for future model re-embedding) - roll back and reject.
            self.store.remove_embedding(embedding_id)
            return PhotoResult(
                photo,
                False,
                f"could not save aligned crop to {crop_rel} - photo rejected "
                "(is the data directory writable?)",
                quality=check.score,
            )
        self.store.update_record(embedding_id, crop_path=crop_rel.as_posix())

        logger.info(
            "Accepted %s for '%s' (quality %.2f, embedding id %d)",
            photo,
            name,
            check.score,
            embedding_id,
        )
        return PhotoResult(
            photo,
            True,
            f"accepted (quality {check.score:.2f})",
            quality=check.score,
            embedding_id=embedding_id,
        )
