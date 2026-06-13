"""eDifFIQA face-quality gating with a configurable minimum threshold."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from uniface import EDifFIQA
from uniface.constants import EDifFIQAWeights

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class QualityCheck:
    """Outcome of a quality assessment against the configured gate."""

    score: float
    passed: bool
    min_quality: float


class QualityAssessor:
    """Wraps uniface's eDifFIQA model with a pass/fail quality gate.

    Scores are the raw model output (documented range [0, 1], higher = better).
    """

    def __init__(
        self,
        min_quality: float,
        model: EDifFIQAWeights = EDifFIQAWeights.T,
        providers: list[str] | None = None,
    ) -> None:
        self.min_quality = float(min_quality)
        self._model = EDifFIQA(model_name=model, providers=providers)
        logger.info("Quality gate ready (model=%s, min_quality=%.2f)", model.value, min_quality)

    def assess_aligned(self, aligned_face: np.ndarray) -> QualityCheck:
        """Score a pre-aligned (112x112 BGR) face crop against the gate."""
        score = float(self._model.score_aligned(aligned_face).score)
        return self._check(score)

    def assess(self, image: np.ndarray, landmarks: np.ndarray) -> QualityCheck:
        """Score a face within a full BGR frame using its 5-point landmarks."""
        landmarks = np.asarray(landmarks, dtype=np.float32)
        score = float(self._model.predict(image, landmarks).score)
        return self._check(score)

    def _check(self, score: float) -> QualityCheck:
        return QualityCheck(
            score=score, passed=score >= self.min_quality, min_quality=self.min_quality
        )
