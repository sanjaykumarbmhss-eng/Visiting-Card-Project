"""Add district column to contacts table.

Revision ID: 0002_add_district
Revises: 0001_initial_schema
Create Date: 2026-12-02 13:45:00.000000
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002_add_district"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("contacts", sa.Column("district", sa.String(length=100), nullable=True))


def downgrade() -> None:
    op.drop_column("contacts", "district")
