"""Ensemble verdict math (pure - no models loaded).

MiniFASNet class layout (Silent-Face): index 1 = real, indices 0 and 2 are
two DIFFERENT fake types (print vs replay). Verdicts are decided by
real-vs-fake probability MASS and a fake verdict's confidence is P(fake) -
fake mass split across fake classes must neither flip the verdict to real
nor weaken the confidence below the voting gate.
"""

from __future__ import annotations

import numpy as np
import pytest

from facetrack.service.inference import ensemble_verdict

REAL_LEANING = np.array([[0.10, 0.80, 0.10]])
FAKE_LEANING = np.array([[0.70, 0.20, 0.10]])


def test_single_model_real() -> None:
    is_real, confidence = ensemble_verdict([REAL_LEANING])
    assert is_real is True
    assert confidence == pytest.approx(0.80)  # P(real)


def test_single_model_fake_reports_total_fake_mass() -> None:
    is_real, confidence = ensemble_verdict([FAKE_LEANING])
    assert is_real is False
    assert confidence == pytest.approx(0.80)  # P(fake) = 0.70 + 0.10


def test_single_model_split_fake_classes() -> None:
    # 90% fake split across both fake types - must NOT report 0.45.
    is_real, confidence = ensemble_verdict([np.array([[0.45, 0.10, 0.45]])])
    assert is_real is False
    assert confidence == pytest.approx(0.90)


def test_ensemble_models_disagreeing_on_fake_type_still_accuse() -> None:
    """The two crop scales often disagree on WHICH fake type - their joint
    fake evidence is the sum, not the winning class's share."""
    print_fake = np.array([[0.80, 0.10, 0.10]])
    replay_fake = np.array([[0.10, 0.10, 0.80]])
    is_real, confidence = ensemble_verdict([print_fake, replay_fake])
    assert is_real is False
    assert confidence == pytest.approx(0.90)  # jointly 90% fake, was 0.45 pre-fix

    certain_print = np.array([[0.99, 0.01, 0.0]])
    certain_replay = np.array([[0.0, 0.01, 0.99]])
    is_real, confidence = ensemble_verdict([certain_print, certain_replay])
    assert is_real is False
    assert confidence == pytest.approx(0.99)


def test_three_way_split_does_not_cast_real_vote() -> None:
    """Combined P(fake)=0.64 must yield a fake verdict (abstain at the 0.75
    gate), NOT an ungated real vote via 3-class argmax."""
    a = np.array([[0.34, 0.32, 0.34]])
    b = np.array([[0.30, 0.40, 0.30]])
    is_real, confidence = ensemble_verdict([a, b])
    assert is_real is False
    assert confidence == pytest.approx(0.64)


def test_ensemble_real_confidence_is_averaged_p_real() -> None:
    strong = np.array([[0.05, 0.90, 0.05]])
    weaker = np.array([[0.10, 0.80, 0.10]])
    is_real, confidence = ensemble_verdict([strong, weaker])
    assert is_real is True
    assert confidence == pytest.approx(0.85)


def test_ensemble_disagreement_resolved_by_real_mass() -> None:
    strong_fake = np.array([[0.90, 0.05, 0.05]])
    weak_real = np.array([[0.40, 0.55, 0.05]])
    is_real, confidence = ensemble_verdict([strong_fake, weak_real])
    assert is_real is False  # p_real = (0.05 + 0.55) / 2 = 0.30
    assert confidence == pytest.approx(0.70)


def test_empty_ensemble_rejected() -> None:
    with pytest.raises(ValueError):
        ensemble_verdict([])
