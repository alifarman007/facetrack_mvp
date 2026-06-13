"""Track state machine tests - pure logic, no models or I/O."""

from __future__ import annotations

import pytest

from facetrack.service.state import TrackStateMachine, TrackStatus

PID_A = "11111111-1111-4111-8111-111111111111"
PID_B = "22222222-2222-4222-8222-222222222222"


def machine(**overrides) -> TrackStateMachine:
    defaults = dict(
        confirm_matches=3,
        max_embed_attempts=10,
        votes_required=3,
        min_fake_confidence=0.75,
        max_checks=10,
        antispoof_enabled=True,
        similarity_threshold=0.40,
    )
    defaults.update(overrides)
    return TrackStateMachine(**defaults)


def test_confirms_after_n_matches_and_real_votes() -> None:
    sm = machine()
    track = sm.new_track(1)

    assert sm.record_spoof_vote(track, True, 0.93) is None
    assert sm.record_spoof_vote(track, True, 0.91) is None
    assert sm.record_spoof_vote(track, True, 0.95) is None  # votes_required reals
    assert sm.record_observation(track, PID_A, "Alif", 0.8) is None
    assert sm.record_observation(track, PID_A, "Alif", 0.7) is None
    resolution = sm.record_observation(track, PID_A, "Alif", 0.9)

    assert resolution is not None
    assert resolution.status is TrackStatus.CONFIRMED
    assert resolution.person_id == PID_A
    assert resolution.name == "Alif"
    assert resolution.similarity == pytest.approx(0.9)
    assert track.status is TrackStatus.CONFIRMED
    assert track.spoof_inconclusive is False


def test_identity_confirmed_waits_for_spoof_verdict() -> None:
    """Identity decided but spoof verdict outstanding -> stays PENDING; the
    final real vote later completes the confirmation."""
    sm = machine()
    track = sm.new_track(2)
    for _ in range(3):
        assert sm.record_observation(track, PID_A, "Alif", 0.8) is None
    assert track.status is TrackStatus.PENDING
    assert not sm.needs_embedding(track)  # embedding stops once identity decided
    assert sm.needs_spoof_vote(track)

    assert sm.record_spoof_vote(track, True) is None
    assert sm.record_spoof_vote(track, True) is None
    resolution = sm.record_spoof_vote(track, True)
    assert resolution is not None
    assert resolution.status is TrackStatus.CONFIRMED


def test_high_confidence_fakes_accuse_and_keep_identified_person() -> None:
    sm = machine()
    track = sm.new_track(3)
    sm.record_observation(track, PID_A, "Alif", 0.85)  # photo of Alif matches once

    assert sm.record_spoof_vote(track, False, 0.92) is None
    assert sm.record_spoof_vote(track, False, 0.88) is None
    resolution = sm.record_spoof_vote(track, False, 0.95)  # 3rd gated fake

    assert resolution is not None
    assert resolution.status is TrackStatus.SPOOF
    assert resolution.person_id == PID_A  # records WHO was spoofed
    assert resolution.name == "Alif"


def test_fakes_without_identity_are_spoof_null_person() -> None:
    sm = machine()
    track = sm.new_track(4)
    sm.record_spoof_vote(track, False, 0.9)
    sm.record_spoof_vote(track, False, 0.9)
    resolution = sm.record_spoof_vote(track, False, 0.9)
    assert resolution is not None
    assert resolution.status is TrackStatus.SPOOF
    assert resolution.person_id is None


def test_low_confidence_fakes_abstain_and_never_accuse() -> None:
    """Flickery fake checks below min_fake_confidence must not build a case."""
    sm = machine(max_checks=6)
    track = sm.new_track(12)
    for _ in range(5):
        assert sm.record_spoof_vote(track, False, 0.60) is None  # abstains
    assert track.spoof_fake_votes == 0
    assert track.status is TrackStatus.PENDING

    # 6th check hits max_checks with no verdict -> REAL + inconclusive.
    sm.record_spoof_vote(track, False, 0.55)
    assert track.spoof_verdict is True
    assert track.spoof_inconclusive is True
    assert track.status is TrackStatus.PENDING  # identity still undecided

    # Identity then confirms normally - the track was never accused.
    sm.record_observation(track, PID_A, "Alif", 0.8)
    sm.record_observation(track, PID_A, "Alif", 0.8)
    resolution = sm.record_observation(track, PID_A, "Alif", 0.8)
    assert resolution is not None
    assert resolution.status is TrackStatus.CONFIRMED


def test_inconclusive_mixed_votes_treated_real_with_trail() -> None:
    sm = machine(max_checks=5)
    track = sm.new_track(13)
    sm.record_spoof_vote(track, True, 0.93)
    sm.record_spoof_vote(track, False, 0.81)
    sm.record_spoof_vote(track, True, 0.88)
    sm.record_spoof_vote(track, False, 0.61)  # abstain
    sm.record_spoof_vote(track, False, 0.79)  # 5th check: cap reached

    assert track.spoof_verdict is True  # benefit of the doubt
    assert track.spoof_inconclusive is True
    assert track.spoof_real_votes == 2
    assert track.spoof_fake_votes == 2
    assert (
        track.spoof_trail_text()
        == "real 0.93, fake 0.81, real 0.88, abstain 0.61, fake 0.79"
    )


def test_confirm_matches_cross_clamps_max_embed_attempts() -> None:
    """confirm_matches > max_embed_attempts would resolve EVERY track UNKNOWN
    (perfect matches included) - the constructor must raise the cap."""
    sm = machine(confirm_matches=5, max_embed_attempts=3, antispoof_enabled=False)
    assert sm.max_embed_attempts == 5

    track = sm.new_track(20)
    for _ in range(4):
        assert sm.record_observation(track, PID_A, "Alif", 0.95) is None
    resolution = sm.record_observation(track, PID_A, "Alif", 0.95)
    assert resolution is not None
    assert resolution.status is TrackStatus.CONFIRMED  # was UNKNOWN pre-clamp
    assert resolution.person_id == PID_A


def test_antispoof_disabled_short_circuits_to_real() -> None:
    """antispoof.enabled=false: CONFIRMED must never wait for votes."""
    sm = machine(antispoof_enabled=False)
    track = sm.new_track(5)

    assert track.spoof_verdict is True  # short-circuit at creation
    assert not sm.needs_spoof_vote(track)
    sm.record_observation(track, PID_A, "Alif", 0.8)
    sm.record_observation(track, PID_A, "Alif", 0.8)
    resolution = sm.record_observation(track, PID_A, "Alif", 0.8)
    assert resolution is not None
    assert resolution.status is TrackStatus.CONFIRMED  # no spoof votes ever cast
    assert track.spoof_inconclusive is False


def test_exhausted_attempts_resolve_unknown() -> None:
    sm = machine(max_embed_attempts=4)
    track = sm.new_track(6)
    sm.record_spoof_vote(track, True)
    sm.record_spoof_vote(track, True)

    for _ in range(3):
        assert sm.record_observation(track, None, None, 0.1) is None
    resolution = sm.record_observation(track, None, None, 0.15)
    assert resolution is not None
    assert resolution.status is TrackStatus.UNKNOWN
    assert resolution.person_id is None


def test_below_threshold_matches_do_not_count() -> None:
    sm = machine(max_embed_attempts=3)
    track = sm.new_track(7)
    sm.record_observation(track, PID_A, "Alif", 0.30)  # below 0.40
    sm.record_observation(track, PID_A, "Alif", 0.35)
    resolution = sm.record_observation(track, PID_A, "Alif", 0.39)
    assert resolution is not None
    assert resolution.status is TrackStatus.UNKNOWN  # never counted as matches


def test_inconsistent_matches_do_not_confirm_prematurely() -> None:
    sm = machine()
    track = sm.new_track(8)
    for _ in range(3):
        sm.record_spoof_vote(track, True)
    sm.record_observation(track, PID_A, "Alif", 0.8)
    sm.record_observation(track, PID_B, "Bea", 0.7)
    sm.record_observation(track, PID_A, "Alif", 0.8)
    assert track.status is TrackStatus.PENDING  # 2 for A, 1 for B - no one at 3
    resolution = sm.record_observation(track, PID_A, "Alif", 0.8)
    assert resolution is not None
    assert resolution.status is TrackStatus.CONFIRMED
    assert resolution.person_id == PID_A


def test_resolution_is_exactly_once() -> None:
    sm = machine(antispoof_enabled=False)
    track = sm.new_track(9)
    for _ in range(2):
        sm.record_observation(track, PID_A, "Alif", 0.8)
    assert sm.record_observation(track, PID_A, "Alif", 0.8) is not None
    # Further observations/votes on a resolved track produce nothing.
    assert sm.record_observation(track, PID_A, "Alif", 0.9) is None
    assert sm.record_spoof_vote(track, False, 0.99) is None


def test_finalize_lost_reports_partial_evidence() -> None:
    sm = machine()
    track = sm.new_track(42)
    sm.record_observation(track, PID_A, "Alif", 0.8)
    sm.record_observation(track, PID_A, "Alif", 0.8)
    sm.record_spoof_vote(track, True, 0.9)

    summary = sm.finalize_lost(track)
    assert summary == (
        "track 42 died unresolved: 2/3 matches for Alif, "
        "spoof votes 1/3 real, 0/3 fake"
    )


def test_finalize_lost_silent_without_evidence_or_after_resolution() -> None:
    sm = machine(antispoof_enabled=False)
    fresh = sm.new_track(10)
    assert sm.finalize_lost(fresh) is None  # no evidence - brief pass-by

    resolved = sm.new_track(11)
    for _ in range(3):
        sm.record_observation(resolved, PID_A, "Alif", 0.8)
    assert resolved.status is TrackStatus.CONFIRMED
    assert sm.finalize_lost(resolved) is None
