"""Track state machine: PENDING -> CONFIRMED | UNKNOWN | SPOOF.

Pure logic, zero I/O - the worker feeds it identity observations and
anti-spoof votes; it decides transitions and exactly-once resolutions.

Rules (Phase 3 spec, accusation requires strong evidence):
- An identity CONFIRMS after ``confirm_matches`` matches of the SAME person
  at/above the similarity threshold, AND the anti-spoof verdict is real
  (or anti-spoofing is disabled, which short-circuits to real - CONFIRMED
  must never wait for votes that will never come).
- Spoof voting is confidence-gated: a FAKE check only becomes a vote at/above
  ``min_fake_confidence`` - below that it is an abstain. REAL votes are
  ungated. ``votes_required`` gated fakes -> SPOOF (keeping the leading
  identity candidate = "who was spoofed"); ``votes_required`` reals -> real
  verdict. ``max_checks`` reached with no verdict -> treated REAL but the
  track is marked spoof-inconclusive with its full vote trail (tuning data).
- ``max_embed_attempts`` exhausted without confirmation resolves to UNKNOWN.
- Embedding stops once the identity side is decided; spoof voting may
  continue on later frames until its verdict.
- A track that dies in PENDING resolves to nothing (brief pass-by), but is
  reported for observability: partial evidence is logged and counted so
  ``confirm_matches`` / camera placement can be tuned from data.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class TrackStatus(str, Enum):
    PENDING = "pending"
    CONFIRMED = "confirmed"
    UNKNOWN = "unknown"
    SPOOF = "spoof"


@dataclass(slots=True)
class TrackRecord:
    """Mutable per-track evidence."""

    track_id: int
    status: TrackStatus = TrackStatus.PENDING
    embed_attempts: int = 0
    identity_votes: dict[str, int] = field(default_factory=dict)  # person_id -> matches
    names: dict[str, str] = field(default_factory=dict)  # person_id -> display name
    best_similarity: dict[str, float] = field(default_factory=dict)
    spoof_real_votes: int = 0
    spoof_fake_votes: int = 0  # confidence-gated fakes only
    spoof_checks: int = 0  # every check, including abstains
    spoof_trail: list[tuple[str, float]] = field(default_factory=list)
    spoof_inconclusive: bool = False  # max_checks hit without a verdict
    spoof_verdict: bool | None = None  # True=real, False=fake, None=undecided
    identity_person_id: str | None = None  # set when identity side decides
    max_face_height: float = 0.0  # largest face seen (frame-selection aid)

    def spoof_trail_text(self) -> str:
        """Human-readable vote trail, e.g. 'real 0.93, fake 0.81, abstain 0.61'."""
        return ", ".join(f"{label} {conf:.2f}" for label, conf in self.spoof_trail)

    def leading_candidate(self) -> tuple[str | None, str | None, float]:
        """(person_id, name, similarity) of the best-supported identity so far."""
        if not self.identity_votes:
            return None, None, 0.0
        person_id = max(
            self.identity_votes,
            key=lambda pid: (self.identity_votes[pid], self.best_similarity.get(pid, 0.0)),
        )
        return person_id, self.names.get(person_id), self.best_similarity.get(person_id, 0.0)


@dataclass(frozen=True, slots=True)
class TrackResolution:
    """Emitted exactly once per track when it leaves PENDING."""

    track_id: int
    status: TrackStatus
    person_id: str | None
    name: str | None
    similarity: float


class TrackStateMachine:
    """Decides track transitions from identity observations and spoof votes."""

    def __init__(
        self,
        *,
        confirm_matches: int = 3,
        max_embed_attempts: int = 10,
        votes_required: int = 3,
        min_fake_confidence: float = 0.75,
        max_checks: int = 10,
        antispoof_enabled: bool = True,
        similarity_threshold: float = 0.40,
    ) -> None:
        self.confirm_matches = max(1, confirm_matches)
        # Cross-clamp: confirm_matches > max_embed_attempts would silently
        # resolve EVERY track UNKNOWN (perfect matches included).
        self.max_embed_attempts = max(self.confirm_matches, max(1, max_embed_attempts))
        if self.max_embed_attempts != max(1, max_embed_attempts):
            logger.warning(
                "max_embed_attempts (%d) < confirm_matches (%d): raising "
                "max_embed_attempts to %d so confirmation stays reachable",
                max_embed_attempts,
                self.confirm_matches,
                self.max_embed_attempts,
            )
        self.votes_required = max(1, votes_required)
        self.min_fake_confidence = min_fake_confidence
        self.max_checks = max(self.votes_required, max_checks)
        self.antispoof_enabled = antispoof_enabled
        self.similarity_threshold = similarity_threshold

    def new_track(self, track_id: int) -> TrackRecord:
        record = TrackRecord(track_id=track_id)
        if not self.antispoof_enabled:
            record.spoof_verdict = True  # short-circuit: everything is real
        return record

    # ------------------------------------------------------------ what next

    def needs_embedding(self, record: TrackRecord) -> bool:
        """Embed only while PENDING, identity undecided, attempts remain."""
        return (
            record.status is TrackStatus.PENDING
            and record.identity_person_id is None
            and record.embed_attempts < self.max_embed_attempts
        )

    def needs_spoof_vote(self, record: TrackRecord) -> bool:
        return record.status is TrackStatus.PENDING and record.spoof_verdict is None

    # --------------------------------------------------------- observations

    def record_observation(
        self,
        record: TrackRecord,
        person_id: str | None,
        name: str | None,
        similarity: float,
    ) -> TrackResolution | None:
        """One embed+search attempt. Returns a resolution if the track leaves PENDING."""
        if record.status is not TrackStatus.PENDING:
            return None
        record.embed_attempts += 1

        if person_id is not None and similarity >= self.similarity_threshold:
            record.identity_votes[person_id] = record.identity_votes.get(person_id, 0) + 1
            if name:
                record.names[person_id] = name
            record.best_similarity[person_id] = max(
                record.best_similarity.get(person_id, 0.0), similarity
            )
            if record.identity_votes[person_id] >= self.confirm_matches:
                record.identity_person_id = person_id  # identity decided; stop embedding

        if record.identity_person_id is None and record.embed_attempts >= self.max_embed_attempts:
            return self._resolve(record, TrackStatus.UNKNOWN)
        return self._maybe_confirm(record)

    def record_spoof_vote(
        self, record: TrackRecord, is_real: bool, confidence: float = 1.0
    ) -> TrackResolution | None:
        """One anti-spoof check. Returns a resolution if the track leaves PENDING.

        ``confidence`` is P(fake) when ``is_real`` is False, P(real) otherwise
        (real-vs-fake mass from the checker). Low-confidence fakes ABSTAIN -
        accusation requires strong evidence; real votes are ungated.
        """
        if record.status is not TrackStatus.PENDING or record.spoof_verdict is not None:
            return None
        record.spoof_checks += 1
        if is_real:
            record.spoof_real_votes += 1
            record.spoof_trail.append(("real", confidence))
        elif confidence >= self.min_fake_confidence:
            record.spoof_fake_votes += 1
            record.spoof_trail.append(("fake", confidence))
        else:
            record.spoof_trail.append(("abstain", confidence))

        if record.spoof_fake_votes >= self.votes_required:
            record.spoof_verdict = False
            return self._resolve(record, TrackStatus.SPOOF)
        if record.spoof_real_votes >= self.votes_required:
            record.spoof_verdict = True
        elif record.spoof_checks >= self.max_checks:
            # Benefit of the doubt: treat as real, but flag for tuning.
            record.spoof_verdict = True
            record.spoof_inconclusive = True
        return self._maybe_confirm(record)

    # ------------------------------------------------------------ lifecycle

    def finalize_lost(self, record: TrackRecord) -> str | None:
        """Called when a PENDING track disappears. Returns an observability
        summary line for INFO logging, or None if the track had no evidence
        or had already resolved."""
        if record.status is not TrackStatus.PENDING:
            return None
        if record.embed_attempts == 0 and record.spoof_checks == 0:
            return None
        person_id, name, _ = record.leading_candidate()
        votes = record.identity_votes.get(person_id, 0) if person_id else 0
        identity_part = (
            f"{votes}/{self.confirm_matches} matches for {name or person_id}"
            if person_id
            else f"0/{self.confirm_matches} matches ({record.embed_attempts} attempts)"
        )
        spoof_part = (
            "antispoof disabled"
            if not self.antispoof_enabled
            else f"spoof votes {record.spoof_real_votes}/{self.votes_required} real, "
            f"{record.spoof_fake_votes}/{self.votes_required} fake"
        )
        return f"track {record.track_id} died unresolved: {identity_part}, {spoof_part}"

    # -------------------------------------------------------------- internal

    def _maybe_confirm(self, record: TrackRecord) -> TrackResolution | None:
        if record.identity_person_id is not None and record.spoof_verdict is True:
            return self._resolve(record, TrackStatus.CONFIRMED)
        return None

    def _resolve(self, record: TrackRecord, status: TrackStatus) -> TrackResolution:
        record.status = status
        if status is TrackStatus.CONFIRMED:
            person_id = record.identity_person_id
            name = record.names.get(person_id) if person_id else None
            similarity = record.best_similarity.get(person_id, 0.0) if person_id else 0.0
        elif status is TrackStatus.SPOOF:
            # Keep the leading candidate so the event records WHO was spoofed.
            person_id, name, similarity = record.leading_candidate()
        else:  # UNKNOWN
            _, _, similarity = record.leading_candidate()
            person_id, name = None, None
        return TrackResolution(
            track_id=record.track_id,
            status=status,
            person_id=person_id,
            name=name,
            similarity=similarity,
        )
