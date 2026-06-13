"""Shared inference resources for the camera service.

ArcFace R50 is too large to duplicate per camera; MiniFASNet rides behind the
same single inference lock (per CLAUDE.md, neither is verified thread-safe).
SCRFD is NOT here - it mutates an internal anchor cache during detect, so
each CameraWorker owns its own instance. FaissStore gets its own lock.
"""

from __future__ import annotations

import logging
import threading

import numpy as np

from facetrack.config import Settings
from facetrack.core.engine import build_recognizer
from facetrack.core.store import FaissStore, Match

logger = logging.getLogger(__name__)


def ensemble_verdict(probabilities: list[np.ndarray]) -> tuple[bool, float]:
    """Combine per-model softmax outputs into a real/fake verdict.

    Each array has shape (1, num_classes); class index 1 means real and ALL
    other classes are fake TYPES (Silent-Face label space: print vs replay).
    The verdict is decided by real-vs-fake probability MASS, not 3-class
    argmax - fake mass split across fake classes must not flip the verdict to
    real, and a fake verdict's confidence must be P(fake), not the winning
    fake class's share (two models 80% sure of *different* fake types are
    jointly 90% sure it's fake, not 45%).

    Returns (is_real, confidence) where confidence is P(real) for a real
    verdict and P(fake) = 1 - P(real) for a fake one - the state machine
    gates fake votes on it.
    """
    if not probabilities:
        raise ValueError("no probabilities to combine")
    summed = probabilities[0].copy()
    for probs in probabilities[1:]:
        summed = summed + probs
    p_real = float(summed[0, 1]) / len(probabilities)
    if p_real >= 0.5:
        return True, p_real
    return False, 1.0 - p_real


class SharedModels:
    """One ArcFace (+ optional MiniFASNet ensemble) behind a single inference lock.

    With ``antispoof.ensemble`` the original Silent-Face-Anti-Spoofing recipe
    runs: MiniFASNetV2 (crop scale 2.7) + MiniFASNetV1SE (crop scale 4.0),
    each cropping with its own scale in ``preprocess``, softmax outputs summed.
    """

    def __init__(self, settings: Settings, providers: list[str]) -> None:
        self._lock = threading.Lock()
        self.recognizer = build_recognizer(settings, providers)
        self.spoofers: list = []
        if settings.antispoof.enabled:
            from uniface import MiniFASNet
            from uniface.constants import MiniFASNetWeights

            variants = [MiniFASNetWeights.V2]
            if settings.antispoof.ensemble:
                variants.append(MiniFASNetWeights.V1SE)
            self.spoofers = [
                MiniFASNet(model_name=variant, providers=providers) for variant in variants
            ]
        logger.info(
            "Shared models ready (recognizer=%s, antispoof=%s)",
            settings.recognition_model,
            "+".join(type(s).__name__ + f"(scale={s.scale})" for s in self.spoofers) or "off",
        )

    @property
    def has_antispoof(self) -> bool:
        return bool(self.spoofers)

    def embed(self, frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        """L2-normalized (512,) embedding; aligns the full frame internally."""
        with self._lock:
            return self.recognizer.get_normalized_embedding(frame, landmarks)

    def spoof_check(
        self, frame: np.ndarray, bbox_xyxy: tuple[int, int, int, int]
    ) -> tuple[bool, float]:
        """One anti-spoof check: (is_real, confidence).

        Confidence is P(real) for a real verdict and P(fake) for a fake one,
        computed from real-vs-fake probability mass across the ensemble - the
        state machine gates fake votes on it.
        """
        if not self.spoofers:
            raise RuntimeError("anti-spoofing is disabled")
        from uniface.common import softmax

        probabilities = []
        with self._lock:
            for model in self.spoofers:
                tensor = model.preprocess(frame, list(bbox_xyxy))
                outputs = model.session.run(
                    [model.output_name], {model.input_name: tensor}
                )[0]
                probabilities.append(softmax(outputs))
        return ensemble_verdict(probabilities)


class LockedStore:
    """FaissStore behind a lock (index/metadata are not thread-safe).

    Covers every cross-thread store operation: worker searches, web
    enrollment mutations, identity migration, and thumbnail lookups all go
    through here in serve mode - exactly ONE FaissStore instance per process.
    """

    def __init__(self, store: FaissStore) -> None:
        self.store = store
        self._lock = threading.Lock()

    def search(self, embedding: np.ndarray) -> Match:
        with self._lock:
            return self.store.search(embedding)[0]

    def add_embedding(self, person_id, name, embedding, **metadata) -> int:
        with self._lock:
            return self.store.add_embedding(person_id, name, embedding, **metadata)

    def update_record(self, embedding_id: int, **metadata) -> None:
        with self._lock:
            self.store.update_record(embedding_id, **metadata)

    def remove_embedding(self, embedding_id: int) -> None:
        with self._lock:
            self.store.remove_embedding(embedding_id)

    def save(self) -> None:
        with self._lock:
            self.store.save()

    def remove_person_embeddings(self, person_id: str, *, delete_crops: bool = True) -> int:
        with self._lock:
            return self.store.remove_person_embeddings(person_id, delete_crops=delete_crops)

    def crop_paths_for(self, person_id: str):
        with self._lock:
            return self.store.crop_paths_for(person_id)

    def delete_crop_files(self, paths) -> None:
        with self._lock:
            self.store.delete_crop_files(paths)

    def count_by_person_id(self) -> dict[str, int]:
        with self._lock:
            return self.store.count_by_person_id()

    def newest_crop_path(self, person_id: str):
        with self._lock:
            return self.store.newest_crop_path(person_id)

    def pending_identity_migration(self) -> list[str]:
        with self._lock:
            return self.store.pending_identity_migration()

    def assign_person_ids(self, mapping: dict[str, str]) -> int:
        with self._lock:
            return self.store.assign_person_ids(mapping)

    # crop_path is pure path math - no lock needed
    def crop_path(self, person: str, embedding_id: int):
        return self.store.crop_path(person, embedding_id)

    @property
    def data_dir(self):
        return self.store.data_dir
