"""Initial schema: persons, gates, cameras, recognition_events.

Revision ID: 0001
Revises:
Create Date: 2026-06-13
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "persons",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("employee_code", sa.String(length=100), nullable=True),
        sa.Column("department", sa.String(length=200), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_persons")),
        sa.UniqueConstraint("employee_code", name=op.f("uq_persons_employee_code")),
    )

    op.create_table(
        "gates",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("description", sa.String(length=500), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_gates")),
        sa.UniqueConstraint("name", name=op.f("uq_gates_name")),
    )

    op.create_table(
        "cameras",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("source", sa.String(length=500), nullable=False),
        sa.Column("type", sa.String(length=10), nullable=False),
        sa.Column("role", sa.String(length=10), nullable=False),
        sa.Column("gate_id", sa.Uuid(), nullable=True),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_cameras")),
        sa.UniqueConstraint("name", name=op.f("uq_cameras_name")),
        sa.ForeignKeyConstraint(["gate_id"], ["gates.id"], name=op.f("fk_cameras_gate_id_gates")),
        sa.CheckConstraint("type IN ('webcam', 'rtsp')", name=op.f("ck_cameras_type")),
        sa.CheckConstraint("role IN ('entry', 'exit', 'monitor')", name=op.f("ck_cameras_role")),
        sa.CheckConstraint(
            "(role = 'monitor' AND gate_id IS NULL) "
            "OR (role IN ('entry', 'exit') AND gate_id IS NOT NULL)",
            name=op.f("ck_cameras_role_gate"),
        ),
    )

    op.create_table(
        "recognition_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("person_id", sa.Uuid(), nullable=True),
        sa.Column("camera_id", sa.Uuid(), nullable=False),
        sa.Column("similarity", sa.Float(), nullable=False),
        sa.Column("captured_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("is_spoof", sa.Boolean(), nullable=True),
        sa.Column("track_id", sa.Integer(), nullable=True),
        sa.Column("meta", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_recognition_events")),
        sa.ForeignKeyConstraint(
            ["person_id"], ["persons.id"], name=op.f("fk_recognition_events_person_id_persons")
        ),
        sa.ForeignKeyConstraint(
            ["camera_id"], ["cameras.id"], name=op.f("fk_recognition_events_camera_id_cameras")
        ),
    )
    op.create_index(
        op.f("ix_recognition_events_person_id"), "recognition_events", ["person_id"]
    )
    op.create_index(
        op.f("ix_recognition_events_camera_id"), "recognition_events", ["camera_id"]
    )
    op.create_index(
        op.f("ix_recognition_events_captured_at"), "recognition_events", ["captured_at"]
    )


def downgrade() -> None:
    op.drop_table("recognition_events")
    op.drop_table("cameras")
    op.drop_table("gates")
    op.drop_table("persons")
