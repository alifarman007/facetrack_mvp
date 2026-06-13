"""Pydantic API schemas - deliberately separate from the ORM models."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field

# ------------------------------------------------------------------------ auth


class LoginRequest(BaseModel):
    username: str
    password: str


class UserOut(BaseModel):
    id: uuid.UUID
    username: str


# ---------------------------------------------------------------------- people


class PersonOut(BaseModel):
    id: uuid.UUID
    name: str
    employee_code: str | None
    department: str | None
    is_active: bool
    embeddings: int = 0
    has_thumbnail: bool = False


class PersonCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    employee_code: str | None = None
    department: str | None = None


class PersonUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    employee_code: str | None = None
    department: str | None = None
    is_active: bool | None = None


class PhotoVerdict(BaseModel):
    photo: str
    accepted: bool
    message: str
    quality: float | None = None


class EnrollResponse(BaseModel):
    person: PersonOut | None  # None: nothing accepted, new person rolled back
    created: bool
    accepted: int
    verdicts: list[PhotoVerdict]


class DeletePersonResponse(BaseModel):
    action: str  # "deleted" | "deactivated"
    embeddings_removed: int


# --------------------------------------------------------------------- cameras


class CameraOut(BaseModel):
    id: uuid.UUID
    name: str
    source: str
    type: str
    role: str
    gate: str | None
    enabled: bool
    detect_only: bool


class CameraCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    source: str = Field(min_length=1)
    role: str
    gate: str | None = None
    type: str | None = None
    detect_only: bool = False


class CameraUpdate(BaseModel):
    source: str | None = None
    role: str | None = None
    gate: str | None = None
    type: str | None = None
    detect_only: bool | None = None
    enabled: bool | None = None


class ProbeOut(BaseModel):
    ok: bool
    message: str
    width: int
    height: int
    fps: float
    first_frame_seconds: float
    frames_read: int
    duration: float


# ----------------------------------------------------------------------- gates


class GateOut(BaseModel):
    id: uuid.UUID
    name: str
    description: str | None
    cameras: list[str]


class GateCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str | None = None


# ---------------------------------------------------------------------- events


class EventOut(BaseModel):
    id: uuid.UUID
    captured_at: datetime
    person: str | None  # display name; None = Unknown
    person_id: uuid.UUID | None
    camera: str
    direction: str | None
    similarity: float
    is_spoof: bool | None
    track_id: int | None
    detect_only: bool


class EventsPage(BaseModel):
    items: list[EventOut]
    total: int
    limit: int
    offset: int


# --------------------------------------------------------------------- service


class CameraStatusOut(BaseModel):
    name: str
    role: str
    detect_only: bool
    health: str
    last_frame_age: float | None
    tracks_seen: int
    confirmed: int
    unknown: int
    spoof: int
    unresolved: int


class ServiceStatusOut(BaseModel):
    running: bool
    started_at: float | None
    last_error: str | None
    cameras: list[CameraStatusOut]
    events_written: int
    events_suppressed: int
    events_dropped: int


class TodayStats(BaseModel):
    events: int
    unique_persons: int
    unknowns: int
    spoofs: int


class MessageResponse(BaseModel):
    message: str
