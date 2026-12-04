"""Add verified_corrections table for verified ML training examples.

Revision ID: 0003_add_verified_corrections
Revises: 0002_add_district
Create Date: 2026-12-02 21:25:00.000000
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0003_add_verified_corrections"
down_revision = "0002_add_district"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing = set(inspector.get_table_names())

    if "verified_corrections" not in existing:
        op.create_table(
            "verified_corrections",
            sa.Column("id", sa.Uuid(), nullable=False),
            sa.Column("contact_id", sa.Uuid(), nullable=True),
            sa.Column("scan_history_id", sa.Uuid(), nullable=True),
            sa.Column("field_name", sa.String(length=60), nullable=False),
            sa.Column("extracted_value", sa.Text(), nullable=True),
            sa.Column("corrected_value", sa.Text(), nullable=False),
            sa.Column("was_modified", sa.Boolean(), nullable=False, server_default=sa.text("0")),
            sa.Column("ocr_confidence", sa.Float(), nullable=True),
            sa.Column("ml_confidence", sa.Float(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["contact_id"], ["contacts.id"], ondelete="SET NULL"),
            sa.ForeignKeyConstraint(["scan_history_id"], ["scan_history.id"], ondelete="SET NULL"),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_verified_corrections_field", "verified_corrections", ["field_name"])


def downgrade() -> None:
    op.drop_index("ix_verified_corrections_field", table_name="verified_corrections")
    op.drop_table("verified_corrections")
