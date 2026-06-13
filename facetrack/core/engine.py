"""Core recognition engine: BGR frame in -> identified faces out."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np
from uniface import SCRFD, ArcFace
from uniface.constants import ArcFaceWeights, SCRFDWeights

from facetrack.config import Settings, resolve_providers
from facetrack.core.store import FaissStore

logger = logging.getLogger(__name__)

UNKNOWN = "Unknown"

# person_id (UUID string) -> display name, or None when unknown to the caller.
# The DB-backed CLI injects a resolver fed from the persons table; without one
# the engine falls back to the name snapshot stored alongside each embedding,
# keeping the core fully usable with no database (DB stays an optional layer).
NameResolver = Callable[[str], str | None]


@dataclass(frozen=True, slots=True)
class RecognitionResult:
    """One recognized face in a frame."""

    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2 - pixel coords, clamped to frame
    name: str  # display name, or "Unknown"
    similarity: float  # cosine similarity of the best match (0.0 when store is empty)
    person_id: str | None = None  # UUID string; None when below threshold/unknown


def build_detector(settings: Settings, providers: list[str]) -> SCRFD:
    """Construct the configured SCRFD detector."""
    try:
        model = SCRFDWeights(settings.detection_model)
    except ValueError:
        valid = ", ".join(m.value for m in SCRFDWeights)
        raise ValueError(
            f"Unknown detection_model '{settings.detection_model}'. Valid values: {valid}"
        ) from None
    return SCRFD(model_name=model, providers=providers)


def build_recognizer(settings: Settings, providers: list[str]) -> ArcFace:
    """Construct the configured ArcFace recognizer."""
    try:
        model = ArcFaceWeights(settings.recognition_model)
    except ValueError:
        valid = ", ".join(m.value for m in ArcFaceWeights)
        raise ValueError(
            f"Unknown recognition_model '{settings.recognition_model}'. Valid values: {valid}"
        ) from None
    return ArcFace(model_name=model, providers=providers)


def embedding_dim(recognizer: ArcFace) -> int:
    """Embedding dimensionality from the model's ONNX output shape (512 fallback)."""
    shape = getattr(recognizer, "output_shape", None)
    if shape:
        last = shape[-1]
        if isinstance(last, int) and last > 0:
            return last
    logger.warning("Could not read embedding size from model output shape; assuming 512")
    return 512


class RecognitionEngine:
    """Detect + embed + identify every face in a frame with one batched FAISS search."""

    def __init__(
        self,
        settings: Settings,
        *,
        detector: SCRFD | None = None,
        recognizer: ArcFace | None = None,
        store: FaissStore | None = None,
        name_resolver: NameResolver | None = None,
    ) -> None:
        self.settings = settings
        self.name_resolver = name_resolver
        self.providers = resolve_providers(settings.device)
        self.detector = detector or build_detector(settings, self.providers)
        self.recognizer = recognizer or build_recognizer(settings, self.providers)
        self.embedding_dim = embedding_dim(self.recognizer)

        if store is None:
            store = FaissStore(
                settings.data_dir,
                recognition_model=settings.recognition_model,
                embedding_dim=self.embedding_dim,
            )
            store.load()  # raises ModelMismatchError on a cross-model index
        self.store = store

        session = getattr(self.recognizer, "session", None)
        if session is not None:
            logger.info("Recognition model active on %s", session.get_providers()[0])

    def recognize(self, frame: np.ndarray) -> list[RecognitionResult]:
        """Identify all faces in a BGR frame.

        Returns one result per detected face; faces whose best similarity is
        below ``similarity_threshold`` (or with an empty store) are "Unknown".
        """
        faces = self.detector.detect(frame)
        if not faces:
            return []

        embeddings = np.stack(
            [self.recognizer.get_normalized_embedding(frame, face.landmarks) for face in faces]
        )
        matches = self.store.search(embeddings)  # one batched FAISS call

        height, width = frame.shape[:2]
        results = []
        for face, match in zip(faces, matches):
            known = match.matched and match.similarity >= self.settings.similarity_threshold
            results.append(
                RecognitionResult(
                    bbox=_clamp_bbox(face.bbox, width, height),
                    name=self._display_name(match) if known else UNKNOWN,
                    similarity=match.similarity,
                    person_id=match.person_id if known else None,
                )
            )
        return results

    def set_name_resolver(self, resolver: NameResolver | None) -> None:
        """Swap the identity resolver (e.g. refresh after enrollment)."""
        self.name_resolver = resolver

    def _display_name(self, match) -> str:
        if self.name_resolver is not None and match.person_id is not None:
            resolved = self.name_resolver(match.person_id)
            if resolved:
                return resolved
        return match.name or UNKNOWN


def _clamp_bbox(bbox: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    """SCRFD boxes are not clipped to the frame - clamp before any drawing/cropping."""
    x1, y1, x2, y2 = (int(round(float(v))) for v in bbox[:4])
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1, min(x2, width - 1))
    y2 = max(y1, min(y2, height - 1))
    return x1, y1, x2, y2
