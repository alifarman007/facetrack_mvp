"""Widen cameras.type to webcam/rtsp/http/file; add cameras.detect_only.

Revision ID: 0002
Revises: 0001
Create Date: 2026-06-13
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # batch_alter_table: plain ALTERs on PostgreSQL, table-recreate on SQLite
    # (the drift gate runs this chain on SQLite).
    with op.batch_alter_table("cameras") as batch:
        batch.drop_constraint(op.f("ck_cameras_type"), type_="check")
        batch.create_check_constraint(
            op.f("ck_cameras_type"), "type IN ('webcam', 'rtsp', 'http', 'file')"
        )
        batch.add_column(
            sa.Column("detect_only", sa.Boolean(), nullable=False, server_default=sa.false())
        )


def downgrade() -> None:
    with op.batch_alter_table("cameras") as batch:
        batch.drop_column("detect_only")
        batch.drop_constraint(op.f("ck_cameras_type"), type_="check")
        batch.create_check_constraint(op.f("ck_cameras_type"), "type IN ('webcam', 'rtsp')")
