"""Add normalized suppliers, contacts, phones, emails, materials, and ocr_scans tables.

Revision ID: 0004_normalized_suppliers_schema
Revises: 0003_add_verified_corrections
Create Date: 2026-12-09 09:50:00.000000
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

from database.db import normalize_phone, slugify_text

revision = "0004_normalized_suppliers_schema"
down_revision = "0003_add_verified_corrections"
branch_labels = None
depends_on = None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_uuid(val: object) -> uuid.UUID | None:
    if val is None:
        return None
    if isinstance(val, uuid.UUID):
        return val
    return uuid.UUID(str(val))


def _as_dt(val: object) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val if val.tzinfo else val.replace(tzinfo=timezone.utc)
    dt = datetime.fromisoformat(str(val))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def upgrade() -> None:
    bind = op.get_bind()
    is_postgres = bind.dialect.name == "postgresql"
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    json_type = postgresql.JSONB() if is_postgres else sa.JSON()
    tsvector_type = postgresql.TSVECTOR() if is_postgres else sa.Text()

    # Ensure materials.name index exists
    mat_indexes = {idx["name"] for idx in inspector.get_indexes("materials")} if "materials" in existing_tables else set()
    if "ix_materials_name" not in mat_indexes:
        op.create_index("ix_materials_name", "materials", ["name"])

    if "suppliers" not in existing_tables:
        op.create_table(
            "suppliers",
            sa.Column("id", sa.Uuid(), nullable=False),
            sa.Column("company_name", sa.String(length=500), nullable=True),
            sa.Column("company_type", sa.String(length=120), nullable=True),
            sa.Column("website", sa.String(length=500), nullable=True),
            sa.Column("gstin", sa.String(length=32), nullable=True),
            sa.Column("address_line", sa.Text(), nullable=True),
            sa.Column("city", sa.String(length=120), nullable=True),
            sa.Column("district", sa.String(length=120), nullable=True),
            sa.Column("state", sa.String(length=120), nullable=True),
            sa.Column("pincode", sa.String(length=20), nullable=True),
            sa.Column("country", sa.String(length=100), nullable=False, server_default="India"),
            sa.Column("main_category", sa.String(length=120), nullable=True),
            sa.Column("equipment_supplied", sa.Text(), nullable=True),
            sa.Column("notes", sa.Text(), nullable=True),
            sa.Column("front_image_path", sa.String(length=512), nullable=True),
            sa.Column("back_image_path", sa.String(length=512), nullable=True),
            sa.Column("search_vector", tsvector_type, nullable=True),
            sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_suppliers_created_desc", "suppliers", [sa.text("created_at DESC")])
        op.create_index("ix_suppliers_gstin", "suppliers", ["gstin"])
        op.create_index(
            "uq_suppliers_gstin_not_null",
            "suppliers",
            ["gstin"],
            unique=True,
            sqlite_where=sa.text("gstin IS NOT NULL AND deleted_at IS NULL"),
            postgresql_where=sa.text("gstin IS NOT NULL AND deleted_at IS NULL"),
        )
        op.create_index(
            "ix_suppliers_company_name_lower",
            "suppliers",
            [sa.text("lower(company_name)")],
        )
        op.create_index("ix_suppliers_deleted_at", "suppliers", ["deleted_at"])

        if is_postgres:
            op.execute(
                "CREATE INDEX IF NOT EXISTS ix_suppliers_search_vector_gin ON suppliers USING GIN (search_vector)"
            )
            op.execute(
                "CREATE INDEX IF NOT EXISTS ix_suppliers_company_trgm ON suppliers USING GIN (company_name gin_trgm_ops)"
            )
            op.execute(
                "CREATE INDEX IF NOT EXISTS ix_suppliers_city_trgm ON suppliers USING GIN (city gin_trgm_ops)"
            )
            op.execute(
                """
                CREATE OR REPLACE FUNCTION update_supplier_search_vector()
                RETURNS TRIGGER AS $$
                BEGIN
                    NEW.search_vector :=
                        setweight(to_tsvector('english', coalesce(NEW.company_name, '')), 'A') ||
                        setweight(to_tsvector('english', coalesce(NEW.gstin, '')), 'A') ||
                        setweight(to_tsvector('english', coalesce(NEW.main_category, '') || ' ' || coalesce(NEW.equipment_supplied, '')), 'B') ||
                        setweight(to_tsvector('english', coalesce(NEW.address_line, '') || ' ' || coalesce(NEW.city, '') || ' ' || coalesce(NEW.state, '')), 'C') ||
                        setweight(to_tsvector('english', coalesce(NEW.notes, '')), 'D');
                    RETURN NEW;
                END;
                $$ LANGUAGE plpgsql;
                """
            )
            op.execute(
                """
                CREATE TRIGGER trg_suppliers_search_vector
                    BEFORE INSERT OR UPDATE ON suppliers
                    FOR EACH ROW EXECUTE FUNCTION update_supplier_search_vector();
                """
            )

    if "supplier_categories" not in existing_tables:
        op.create_table(
            "supplier_categories",
            sa.Column("supplier_id", sa.Uuid(), nullable=False),
            sa.Column("category_id", sa.Uuid(), nullable=False),
            sa.ForeignKeyConstraint(["category_id"], ["categories.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["supplier_id"], ["suppliers.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("supplier_id", "category_id"),
        )

    if "supplier_contacts" not in existing_tables:
        op.create_table(
            "supplier_contacts",
            sa.Column("id", sa.Uuid(), nullable=False),
            sa.Column("supplier_id", sa.Uuid(), nullable=False),
            sa.Column("name", sa.String(length=255), nullable=False),
            sa.Column("designation", sa.String(length=255), nullable=True),
            sa.Column("is_primary", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.ForeignKeyConstraint(["supplier_id"], ["suppliers.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_supplier_contacts_supplier_id", "supplier_contacts", ["supplier_id"])

    if "supplier_phones" not in existing_tables:
        op.create_table(
            "supplier_phones",
            sa.Column("id", sa.Uuid(), nullable=False),
            sa.Column("supplier_id", sa.Uuid(), nullable=False),
            sa.Column("contact_id", sa.Uuid(), nullable=True),
            sa.Column("raw_number", sa.String(length=100), nullable=False),
            sa.Column("normalized_number", sa.String(length=32), nullable=True),
            sa.Column("phone_type", sa.String(length=20), nullable=False, server_default="mobile"),
            sa.Column("source_side", sa.String(length=10), nullable=False, server_default="front"),
            sa.CheckConstraint(
                "phone_type IN ('mobile', 'landline', 'other')",
                name="ck_supplier_phones_type",
            ),
            sa.ForeignKeyConstraint(["contact_id"], ["supplier_contacts.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["supplier_id"], ["suppliers.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_supplier_phones_supplier_id", "supplier_phones", ["supplier_id"])
        op.create_index(
            "ix_supplier_phones_normalized_number", "supplier_phones", ["normalized_number"]
        )

    if "supplier_emails" not in existing_tables:
        op.create_table(
            "supplier_emails",
            sa.Column("id", sa.Uuid(), nullable=False),
            sa.Column("supplier_id", sa.Uuid(), nullable=False),
            sa.Column("email", sa.String(length=255), nullable=False),
            sa.Column("is_primary", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("source_side", sa.String(length=10), nullable=False, server_default="front"),
            sa.ForeignKeyConstraint(["supplier_id"], ["suppliers.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_supplier_emails_supplier_id", "supplier_emails", ["supplier_id"])
        op.create_index("ix_supplier_emails_email", "supplier_emails", ["email"])

    if "supplier_materials" not in existing_tables:
        op.create_table(
            "supplier_materials",
            sa.Column("id", sa.Uuid(), nullable=False),
            sa.Column("supplier_id", sa.Uuid(), nullable=False),
            sa.Column("material_id", sa.Uuid(), nullable=True),
            sa.Column("name", sa.String(length=255), nullable=False),
            sa.Column("item_type", sa.String(length=30), nullable=False, server_default="product"),
            sa.Column("category", sa.String(length=120), nullable=True),
            sa.Column("subcategory", sa.String(length=120), nullable=True),
            sa.Column("evidence_text", sa.Text(), nullable=True),
            sa.CheckConstraint(
                "item_type IN ('product', 'material', 'equipment', 'service')",
                name="ck_supplier_materials_item_type",
            ),
            sa.ForeignKeyConstraint(["material_id"], ["materials.id"], ondelete="SET NULL"),
            sa.ForeignKeyConstraint(["supplier_id"], ["suppliers.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_supplier_materials_supplier_id", "supplier_materials", ["supplier_id"])
        op.create_index("ix_supplier_materials_name", "supplier_materials", ["name"])

    if "ocr_scans" not in existing_tables:
        op.create_table(
            "ocr_scans",
            sa.Column("id", sa.Uuid(), nullable=False),
            sa.Column("supplier_id", sa.Uuid(), nullable=True),
            sa.Column("ocr_engine", sa.String(length=50), nullable=False, server_default="easyocr"),
            sa.Column("raw_text_front", sa.Text(), nullable=True),
            sa.Column("raw_text_back", sa.Text(), nullable=True),
            sa.Column("extraction_json", json_type, nullable=True),
            sa.Column("field_confidence", json_type, nullable=True),
            sa.Column("avg_confidence", sa.Float(), nullable=True),
            sa.Column("duplicate_action", sa.String(length=30), nullable=False, server_default="none"),
            sa.Column("scanned_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["supplier_id"], ["suppliers.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_ocr_scans_scanned_at_desc", "ocr_scans", [sa.text("scanned_at DESC")])
        op.create_index("ix_ocr_scans_supplier_id", "ocr_scans", ["supplier_id"])

    if "bulk_jobs" not in existing_tables:
        op.create_table(
            "bulk_jobs",
            sa.Column("id", sa.Uuid(), nullable=False),
            sa.Column("job_type", sa.String(length=20), nullable=False, server_default="upload"),
            sa.Column("status", sa.String(length=30), nullable=False, server_default="pending"),
            sa.Column("total_items", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("completed_items", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("failed_items", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
            sa.PrimaryKeyConstraint("id"),
        )

    if "bulk_job_items" not in existing_tables:
        op.create_table(
            "bulk_job_items",
            sa.Column("id", sa.Uuid(), nullable=False),
            sa.Column("job_id", sa.Uuid(), nullable=False),
            sa.Column("contact_id", sa.Uuid(), nullable=True),
            sa.Column("supplier_id", sa.Uuid(), nullable=True),
            sa.Column("filename", sa.String(length=255), nullable=False, server_default="card.jpg"),
            sa.Column("image_path", sa.String(length=512), nullable=True),
            sa.Column("status", sa.String(length=30), nullable=False, server_default="pending"),
            sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("error_message", sa.Text(), nullable=True),
            sa.Column("extracted_json", json_type, nullable=True),
            sa.Column("duplicates_json", json_type, nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["job_id"], ["bulk_jobs.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["supplier_id"], ["suppliers.id"], ondelete="SET NULL"),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_bulk_job_items_job_status", "bulk_job_items", ["job_id", "status"])
    else:
        bji_cols = {c["name"] for c in inspector.get_columns("bulk_job_items")}
        if "supplier_id" not in bji_cols:
            if not is_postgres:
                op.execute("DROP TABLE IF EXISTS _alembic_tmp_bulk_job_items")
            with op.batch_alter_table("bulk_job_items") as batch_op:
                batch_op.add_column(sa.Column("supplier_id", sa.Uuid(), nullable=True))
                batch_op.create_foreign_key(
                    "fk_bulk_job_items_supplier_id",
                    "suppliers",
                    ["supplier_id"],
                    ["id"],
                    ondelete="SET NULL",
                )

    if "verified_corrections" in existing_tables:
        vc_cols = {c["name"] for c in inspector.get_columns("verified_corrections")}
        if "supplier_id" not in vc_cols or "ocr_scan_id" not in vc_cols:
            if not is_postgres:
                op.execute("DROP TABLE IF EXISTS _alembic_tmp_verified_corrections")
            with op.batch_alter_table("verified_corrections") as batch_op:
                if "supplier_id" not in vc_cols:
                    batch_op.add_column(sa.Column("supplier_id", sa.Uuid(), nullable=True))
                    batch_op.create_foreign_key(
                        "fk_verified_corrections_supplier_id",
                        "suppliers",
                        ["supplier_id"],
                        ["id"],
                        ondelete="SET NULL",
                    )
                if "ocr_scan_id" not in vc_cols:
                    batch_op.add_column(sa.Column("ocr_scan_id", sa.Uuid(), nullable=True))
                    batch_op.create_foreign_key(
                        "fk_verified_corrections_ocr_scan_id",
                        "ocr_scans",
                        ["ocr_scan_id"],
                        ["id"],
                        ondelete="SET NULL",
                    )

    # Backfill existing data from legacy contacts / card_images / scan_history without dropping anything
    if "contacts" in existing_tables:
        existing_supplier_ids = {
            _as_uuid(row[0]) for row in bind.execute(sa.text("SELECT id FROM suppliers")).fetchall()
        }
        contact_rows = bind.execute(
            sa.text(
                "SELECT id, company_name, primary_contact_person, designation, "
                "primary_mobile, primary_mobile_norm, secondary_contact_person, "
                "secondary_mobile, secondary_mobile_norm, landline, gst_number, "
                "email, website, full_address, city, district, state, pin_code, "
                "equipment_supplied, notes, deleted_at, created_at, updated_at "
                "FROM contacts"
            )
        ).mappings().all()

        image_map: dict[str, dict[str, str]] = {}
        if "card_images" in existing_tables:
            for img in bind.execute(
                sa.text("SELECT contact_id, side, storage_path FROM card_images")
            ).mappings():
                cid = str(img["contact_id"])
                image_map.setdefault(cid, {})[img["side"]] = img["storage_path"]

        seen_active_gstins: set[str] = set()
        now = _utcnow()

        suppliers_t = sa.table(
            "suppliers",
            sa.column("id", sa.Uuid()),
            sa.column("company_name", sa.String()),
            sa.column("company_type", sa.String()),
            sa.column("website", sa.String()),
            sa.column("gstin", sa.String()),
            sa.column("address_line", sa.Text()),
            sa.column("city", sa.String()),
            sa.column("district", sa.String()),
            sa.column("state", sa.String()),
            sa.column("pincode", sa.String()),
            sa.column("country", sa.String()),
            sa.column("main_category", sa.String()),
            sa.column("equipment_supplied", sa.Text()),
            sa.column("notes", sa.Text()),
            sa.column("front_image_path", sa.String()),
            sa.column("back_image_path", sa.String()),
            sa.column("deleted_at", sa.DateTime(timezone=True)),
            sa.column("created_at", sa.DateTime(timezone=True)),
            sa.column("updated_at", sa.DateTime(timezone=True)),
        )
        sc_t = sa.table(
            "supplier_contacts",
            sa.column("id", sa.Uuid()),
            sa.column("supplier_id", sa.Uuid()),
            sa.column("name", sa.String()),
            sa.column("designation", sa.String()),
            sa.column("is_primary", sa.Boolean()),
        )
        sp_t = sa.table(
            "supplier_phones",
            sa.column("id", sa.Uuid()),
            sa.column("supplier_id", sa.Uuid()),
            sa.column("contact_id", sa.Uuid()),
            sa.column("raw_number", sa.String()),
            sa.column("normalized_number", sa.String()),
            sa.column("phone_type", sa.String()),
            sa.column("source_side", sa.String()),
        )
        se_t = sa.table(
            "supplier_emails",
            sa.column("id", sa.Uuid()),
            sa.column("supplier_id", sa.Uuid()),
            sa.column("email", sa.String()),
            sa.column("is_primary", sa.Boolean()),
            sa.column("source_side", sa.String()),
        )
        sm_t = sa.table(
            "supplier_materials",
            sa.column("id", sa.Uuid()),
            sa.column("supplier_id", sa.Uuid()),
            sa.column("material_id", sa.Uuid()),
            sa.column("name", sa.String()),
            sa.column("item_type", sa.String()),
            sa.column("category", sa.String()),
            sa.column("subcategory", sa.String()),
            sa.column("evidence_text", sa.Text()),
        )

        migrated_supplier_ids: set[uuid.UUID] = set()
        for row in contact_rows:
            cid_val = _as_uuid(row["id"])
            if cid_val is None or cid_val in existing_supplier_ids:
                continue
            cid_str = str(row["id"])
            migrated_supplier_ids.add(cid_val)

            raw_gst = (row["gst_number"] or "").strip().upper() or None
            if raw_gst and row["deleted_at"] is None:
                if raw_gst in seen_active_gstins:
                    raw_gst = None
                else:
                    seen_active_gstins.add(raw_gst)

            imgs = image_map.get(cid_str, {})
            bind.execute(
                suppliers_t.insert().values(
                    id=cid_val,
                    company_name=row["company_name"],
                    company_type=None,
                    website=row["website"],
                    gstin=raw_gst,
                    address_line=row["full_address"],
                    city=row["city"],
                    district=row["district"],
                    state=row["state"],
                    pincode=row["pin_code"],
                    country="India",
                    main_category=None,
                    equipment_supplied=row["equipment_supplied"],
                    notes=row["notes"],
                    front_image_path=imgs.get("front"),
                    back_image_path=imgs.get("back"),
                    deleted_at=_as_dt(row["deleted_at"]),
                    created_at=_as_dt(row["created_at"]) or now,
                    updated_at=_as_dt(row["updated_at"]) or now,
                )
            )

            primary_contact_id = None
            if (row["primary_contact_person"] or "").strip() or (row["designation"] or "").strip():
                primary_contact_id = uuid.uuid4()
                bind.execute(
                    sc_t.insert().values(
                        id=primary_contact_id,
                        supplier_id=cid_val,
                        name=(row["primary_contact_person"] or "").strip(),
                        designation=(row["designation"] or "").strip() or None,
                        is_primary=True,
                    )
                )
            if (row["secondary_contact_person"] or "").strip():
                bind.execute(
                    sc_t.insert().values(
                        id=uuid.uuid4(),
                        supplier_id=cid_val,
                        name=row["secondary_contact_person"].strip(),
                        designation=None,
                        is_primary=False,
                    )
                )

            if (row["primary_mobile"] or "").strip():
                raw_p = row["primary_mobile"].strip()
                bind.execute(
                    sp_t.insert().values(
                        id=uuid.uuid4(),
                        supplier_id=cid_val,
                        contact_id=primary_contact_id,
                        raw_number=raw_p,
                        normalized_number=row["primary_mobile_norm"] or normalize_phone(raw_p),
                        phone_type="mobile",
                        source_side="front",
                    )
                )
            if (row["secondary_mobile"] or "").strip():
                raw_s = row["secondary_mobile"].strip()
                bind.execute(
                    sp_t.insert().values(
                        id=uuid.uuid4(),
                        supplier_id=cid_val,
                        contact_id=None,
                        raw_number=raw_s,
                        normalized_number=row["secondary_mobile_norm"] or normalize_phone(raw_s),
                        phone_type="mobile",
                        source_side="front",
                    )
                )
            if (row["landline"] or "").strip():
                raw_l = row["landline"].strip()
                bind.execute(
                    sp_t.insert().values(
                        id=uuid.uuid4(),
                        supplier_id=cid_val,
                        contact_id=None,
                        raw_number=raw_l,
                        normalized_number=normalize_phone(raw_l),
                        phone_type="landline",
                        source_side="front",
                    )
                )
            if (row["email"] or "").strip():
                bind.execute(
                    se_t.insert().values(
                        id=uuid.uuid4(),
                        supplier_id=cid_val,
                        email=row["email"].strip().lower(),
                        is_primary=True,
                        source_side="front",
                    )
                )

        if "contact_categories" in existing_tables:
            cc_rows = bind.execute(
                sa.text("SELECT contact_id, category_id FROM contact_categories")
            ).mappings().all()
            sup_cat_t = sa.table(
                "supplier_categories",
                sa.column("supplier_id", sa.Uuid()),
                sa.column("category_id", sa.Uuid()),
            )
            for cc in cc_rows:
                cc_cid = _as_uuid(cc["contact_id"])
                if cc_cid in migrated_supplier_ids:
                    bind.execute(
                        sup_cat_t.insert().values(
                            supplier_id=cc_cid,
                            category_id=_as_uuid(cc["category_id"]),
                        )
                    )

        if "contact_materials" in existing_tables and "materials" in existing_tables:
            cm_rows = bind.execute(
                sa.text(
                    "SELECT cm.contact_id, cm.material_id, m.name "
                    "FROM contact_materials cm "
                    "JOIN materials m ON m.id = cm.material_id"
                )
            ).mappings().all()
            for cm in cm_rows:
                cm_cid = _as_uuid(cm["contact_id"])
                if cm_cid in migrated_supplier_ids:
                    bind.execute(
                        sm_t.insert().values(
                            id=uuid.uuid4(),
                            supplier_id=cm_cid,
                            material_id=_as_uuid(cm["material_id"]),
                            name=cm["name"],
                            item_type="material",
                            category=None,
                            subcategory=None,
                            evidence_text=None,
                        )
                    )

        if "scan_history" in existing_tables:
            existing_scan_ids = {
                _as_uuid(r[0]) for r in bind.execute(sa.text("SELECT id FROM ocr_scans")).fetchall()
            }
            scan_rows = bind.execute(
                sa.text(
                    "SELECT id, contact_id, ocr_engine, raw_text_front, raw_text_back, "
                    "extracted_json, avg_confidence, duplicate_action, created_at "
                    "FROM scan_history"
                )
            ).mappings().all()
            os_t = sa.table(
                "ocr_scans",
                sa.column("id", sa.Uuid()),
                sa.column("supplier_id", sa.Uuid()),
                sa.column("ocr_engine", sa.String()),
                sa.column("raw_text_front", sa.Text()),
                sa.column("raw_text_back", sa.Text()),
                sa.column("extraction_json", json_type),
                sa.column("field_confidence", json_type),
                sa.column("avg_confidence", sa.Float()),
                sa.column("duplicate_action", sa.String()),
                sa.column("scanned_at", sa.DateTime(timezone=True)),
            )
            all_sup_ids = {
                _as_uuid(r[0]) for r in bind.execute(sa.text("SELECT id FROM suppliers")).fetchall()
            }
            for sr in scan_rows:
                sr_id = _as_uuid(sr["id"])
                if sr_id in existing_scan_ids:
                    continue
                raw_sup_id = _as_uuid(sr["contact_id"])
                sup_id = raw_sup_id if raw_sup_id in all_sup_ids else None
                ext_val = sr["extracted_json"]
                if isinstance(ext_val, str):
                    try:
                        ext_val = json.loads(ext_val)
                    except ValueError:
                        ext_val = None
                bind.execute(
                    os_t.insert().values(
                        id=sr_id,
                        supplier_id=sup_id,
                        ocr_engine=sr["ocr_engine"] or "easyocr",
                        raw_text_front=sr["raw_text_front"],
                        raw_text_back=sr["raw_text_back"],
                        extraction_json=ext_val,
                        field_confidence=None,
                        avg_confidence=sr["avg_confidence"],
                        duplicate_action=sr["duplicate_action"] or "none",
                        scanned_at=_as_dt(sr["created_at"]) or now,
                    )
                )


def downgrade() -> None:
    op.drop_table("ocr_scans")
    op.drop_table("supplier_materials")
    op.drop_table("supplier_emails")
    op.drop_table("supplier_phones")
    op.drop_table("supplier_contacts")
    op.drop_table("supplier_categories")
    op.drop_table("suppliers")
