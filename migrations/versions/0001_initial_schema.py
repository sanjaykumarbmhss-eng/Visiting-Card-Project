"""Initial SmartBiz single-admin supplier directory schema with pg_trgm and FTS.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-02 00:00:00.000000
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

from database.db import DEFAULT_CATEGORIES, DEFAULT_MATERIALS

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    is_postgres = bind.dialect.name == "postgresql"

    if is_postgres:
        op.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")
        op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")

    json_type = postgresql.JSONB() if is_postgres else sa.JSON()
    tsvector_type = postgresql.TSVECTOR() if is_postgres else sa.Text()

    op.create_table(
        "admin_users",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("username", sa.String(length=80), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("failed_attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("locked_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("username"),
    )
    op.create_index("ix_admin_users_username", "admin_users", ["username"], unique=True)

    op.create_table(
        "categories",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(length=80), nullable=False),
        sa.Column("slug", sa.String(length=80), nullable=False),
        sa.Column("is_default", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("slug"),
    )
    op.create_index("ix_categories_slug", "categories", ["slug"], unique=True)

    op.create_table(
        "materials",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("slug", sa.String(length=120), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("slug"),
    )
    op.create_index("ix_materials_slug", "materials", ["slug"], unique=True)

    op.create_table(
        "contacts",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("company_name", sa.String(length=200), nullable=True),
        sa.Column("primary_contact_person", sa.String(length=150), nullable=True),
        sa.Column("designation", sa.String(length=120), nullable=True),
        sa.Column("primary_mobile", sa.String(length=30), nullable=True),
        sa.Column("primary_mobile_norm", sa.String(length=20), nullable=True),
        sa.Column("secondary_contact_person", sa.String(length=150), nullable=True),
        sa.Column("secondary_mobile", sa.String(length=30), nullable=True),
        sa.Column("secondary_mobile_norm", sa.String(length=20), nullable=True),
        sa.Column("landline", sa.String(length=30), nullable=True),
        sa.Column("gst_number", sa.String(length=20), nullable=True),
        sa.Column("email", sa.String(length=255), nullable=True),
        sa.Column("email_lower", sa.String(length=255), nullable=True),
        sa.Column("website", sa.String(length=255), nullable=True),
        sa.Column("full_address", sa.Text(), nullable=True),
        sa.Column("city", sa.String(length=100), nullable=True),
        sa.Column("state", sa.String(length=100), nullable=True),
        sa.Column("pin_code", sa.String(length=10), nullable=True),
        sa.Column("equipment_supplied", sa.Text(), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("search_vector", tsvector_type, nullable=True),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_contacts_created_desc", "contacts", [sa.text("created_at DESC")])
    op.create_index("ix_contacts_primary_mobile_norm", "contacts", ["primary_mobile_norm"])
    op.create_index("ix_contacts_secondary_mobile_norm", "contacts", ["secondary_mobile_norm"])
    op.create_index("ix_contacts_email_lower", "contacts", ["email_lower"])
    op.create_index("ix_contacts_gst_number", "contacts", ["gst_number"])
    op.create_index("ix_contacts_deleted_at", "contacts", ["deleted_at"])

    if is_postgres:
        op.execute(
            "CREATE INDEX ix_contacts_search_vector_gin ON contacts USING GIN (search_vector)"
        )
        op.execute(
            "CREATE INDEX ix_contacts_company_trgm ON contacts USING GIN (company_name gin_trgm_ops)"
        )
        op.execute(
            "CREATE INDEX ix_contacts_person_trgm ON contacts USING GIN (primary_contact_person gin_trgm_ops)"
        )
        op.execute(
            "CREATE INDEX ix_contacts_city_trgm ON contacts USING GIN (city gin_trgm_ops)"
        )
        op.execute(
            "CREATE INDEX ix_materials_name_trgm ON materials USING GIN (name gin_trgm_ops)"
        )

    op.create_table(
        "contact_categories",
        sa.Column("contact_id", sa.Uuid(), nullable=False),
        sa.Column("category_id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(["category_id"], ["categories.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["contact_id"], ["contacts.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("contact_id", "category_id"),
    )

    op.create_table(
        "contact_materials",
        sa.Column("contact_id", sa.Uuid(), nullable=False),
        sa.Column("material_id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(["contact_id"], ["contacts.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["material_id"], ["materials.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("contact_id", "material_id"),
    )
    op.create_index(
        "ix_contact_materials_mat_contact",
        "contact_materials",
        ["material_id", "contact_id"],
    )

    op.create_table(
        "card_images",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("contact_id", sa.Uuid(), nullable=False),
        sa.Column("side", sa.String(length=10), nullable=False),
        sa.Column("storage_path", sa.String(length=512), nullable=False),
        sa.Column("mime_type", sa.String(length=50), nullable=False),
        sa.Column("file_size_bytes", sa.Integer(), nullable=False),
        sa.Column("width", sa.Integer(), nullable=True),
        sa.Column("height", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("side IN ('front', 'back')", name="ck_card_images_side"),
        sa.ForeignKeyConstraint(["contact_id"], ["contacts.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("contact_id", "side", name="uq_card_images_contact_side"),
    )
    op.create_index("ix_card_images_contact_id", "card_images", ["contact_id"])

    op.create_table(
        "scan_history",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("contact_id", sa.Uuid(), nullable=True),
        sa.Column("ocr_engine", sa.String(length=50), nullable=False),
        sa.Column("raw_text_front", sa.Text(), nullable=True),
        sa.Column("raw_text_back", sa.Text(), nullable=True),
        sa.Column("extracted_json", json_type, nullable=True),
        sa.Column("avg_confidence", sa.Float(), nullable=True),
        sa.Column("duplicate_action", sa.String(length=30), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["contact_id"], ["contacts.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_scan_history_created_desc", "scan_history", [sa.text("created_at DESC")])
    op.create_index("ix_scan_history_contact_id", "scan_history", ["contact_id"])

    if is_postgres:
        op.execute(
            """
            CREATE OR REPLACE FUNCTION update_contact_search_vector()
            RETURNS TRIGGER AS $$
            BEGIN
                NEW.search_vector :=
                    setweight(to_tsvector('english', coalesce(NEW.company_name, '')), 'A') ||
                    setweight(to_tsvector('english', coalesce(NEW.gst_number, '')), 'A') ||
                    setweight(to_tsvector('english', coalesce(NEW.primary_contact_person, '') || ' ' || coalesce(NEW.secondary_contact_person, '')), 'B') ||
                    setweight(to_tsvector('english', coalesce(NEW.equipment_supplied, '')), 'B') ||
                    setweight(to_tsvector('english', coalesce(NEW.full_address, '') || ' ' || coalesce(NEW.city, '') || ' ' || coalesce(NEW.state, '')), 'C') ||
                    setweight(to_tsvector('english', coalesce(NEW.email, '') || ' ' || coalesce(NEW.notes, '')), 'D');
                RETURN NEW;
            END;
            $$ LANGUAGE plpgsql;
            """
        )
        op.execute(
            """
            CREATE TRIGGER trg_contacts_search_vector
                BEFORE INSERT OR UPDATE ON contacts
                FOR EACH ROW EXECUTE FUNCTION update_contact_search_vector();
            """
        )

    now = datetime.now(timezone.utc)
    categories_table = sa.table(
        "categories",
        sa.column("id", sa.Uuid()),
        sa.column("name", sa.String()),
        sa.column("slug", sa.String()),
        sa.column("is_default", sa.Boolean()),
        sa.column("created_at", sa.DateTime(timezone=True)),
    )
    op.bulk_insert(
        categories_table,
        [
            {"id": uuid.uuid4(), "name": name, "slug": slug, "is_default": True, "created_at": now}
            for name, slug in DEFAULT_CATEGORIES
        ],
    )

    materials_table = sa.table(
        "materials",
        sa.column("id", sa.Uuid()),
        sa.column("name", sa.String()),
        sa.column("slug", sa.String()),
        sa.column("created_at", sa.DateTime(timezone=True)),
    )
    op.bulk_insert(
        materials_table,
        [
            {"id": uuid.uuid4(), "name": name, "slug": slug, "created_at": now}
            for name, slug in DEFAULT_MATERIALS
        ],
    )


def downgrade() -> None:
    op.drop_table("scan_history")
    op.drop_table("card_images")
    op.drop_table("contact_materials")
    op.drop_table("contact_categories")
    op.drop_table("contacts")
    op.drop_table("materials")
    op.drop_table("categories")
    op.drop_table("admin_users")
