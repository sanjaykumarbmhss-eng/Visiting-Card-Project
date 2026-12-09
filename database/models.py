"""SQLAlchemy 2.x ORM models for SmartBiz (Single-Admin Supplier Directory)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from flask_login import UserMixin
from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Table,
    Text,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column, relationship
from werkzeug.security import check_password_hash, generate_password_hash

from database.db import db, normalize_phone


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


JSONVariant = JSON().with_variant(JSONB(), "postgresql")
TSVectorVariant = Text().with_variant(TSVECTOR(), "postgresql")

# Many-to-many association table linking suppliers to catalog categories
supplier_categories = Table(
    "supplier_categories",
    db.metadata,
    Column(
        "supplier_id",
        Uuid,
        ForeignKey("suppliers.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column(
        "category_id",
        Uuid,
        ForeignKey("categories.id", ondelete="CASCADE"),
        primary_key=True,
    ),
)


class AdminUser(UserMixin, db.Model):
    """Single administrator account authenticated from environment-backed credentials."""

    __tablename__ = "admin_users"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    username: Mapped[str] = mapped_column(String(80), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    failed_attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    def set_password(self, raw_password: str) -> None:
        """Hash and store the admin password."""
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        """Verify raw password against stored hash."""
        return check_password_hash(self.password_hash, raw_password)

    def is_locked(self) -> bool:
        """Return True if the admin account is temporarily locked due to failed attempts."""
        if not self.locked_until:
            return False
        locked_dt = self.locked_until
        if locked_dt.tzinfo is None:
            locked_dt = locked_dt.replace(tzinfo=timezone.utc)
        return locked_dt > _utcnow()

    def get_id(self) -> str:
        """Return string UUID for Flask-Login."""
        return str(self.id)


class Category(db.Model):
    """Supplier business category."""

    __tablename__ = "categories"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(80), nullable=False)
    slug: Mapped[str] = mapped_column(String(80), unique=True, nullable=False, index=True)
    is_default: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    suppliers: Mapped[list["Supplier"]] = relationship(
        secondary=supplier_categories, back_populates="categories"
    )


class Material(db.Model):
    """Catalog of normalized industrial materials and equipment."""

    __tablename__ = "materials"
    __table_args__ = (Index("ix_materials_name", "name"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    slug: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    supplier_materials: Mapped[list["SupplierMaterial"]] = relationship(
        back_populates="catalog_material"
    )


class Supplier(db.Model):
    """Normalized supplier record extracted from visiting cards or entered manually."""

    __tablename__ = "suppliers"
    __table_args__ = (
        Index("ix_suppliers_created_desc", text("created_at DESC")),
        Index("ix_suppliers_gstin", "gstin"),
        Index(
            "uq_suppliers_gstin_not_null",
            "gstin",
            unique=True,
            sqlite_where=text("gstin IS NOT NULL AND deleted_at IS NULL"),
            postgresql_where=text("gstin IS NOT NULL AND deleted_at IS NULL"),
        ),
        Index("ix_suppliers_company_name_lower", text("lower(company_name)")),
        Index("ix_suppliers_deleted_at", "deleted_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    company_name: Mapped[str | None] = mapped_column(String(500), nullable=True)
    company_type: Mapped[str | None] = mapped_column(String(120), nullable=True)
    website: Mapped[str | None] = mapped_column(String(500), nullable=True)
    gstin: Mapped[str | None] = mapped_column(String(32), nullable=True)

    address_line: Mapped[str | None] = mapped_column(Text, nullable=True)
    city: Mapped[str | None] = mapped_column(String(120), nullable=True)
    district: Mapped[str | None] = mapped_column(String(120), nullable=True)
    state: Mapped[str | None] = mapped_column(String(120), nullable=True)
    pincode: Mapped[str | None] = mapped_column(String(20), nullable=True)
    country: Mapped[str] = mapped_column(String(100), nullable=False, default="India")

    main_category: Mapped[str | None] = mapped_column(String(120), nullable=True)
    equipment_supplied: Mapped[str | None] = mapped_column(Text, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    front_image_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    back_image_path: Mapped[str | None] = mapped_column(String(512), nullable=True)

    search_vector: Mapped[str | None] = mapped_column(TSVectorVariant, nullable=True)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    contacts: Mapped[list["SupplierContact"]] = relationship(
        back_populates="supplier",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="SupplierContact.is_primary.desc()",
    )
    phones: Mapped[list["SupplierPhone"]] = relationship(
        back_populates="supplier",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    emails: Mapped[list["SupplierEmail"]] = relationship(
        back_populates="supplier",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="SupplierEmail.is_primary.desc()",
    )
    materials: Mapped[list["SupplierMaterial"]] = relationship(
        back_populates="supplier",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    scans: Mapped[list["OCRScan"]] = relationship(
        back_populates="supplier",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="OCRScan.scanned_at.desc()",
    )
    categories: Mapped[list["Category"]] = relationship(
        secondary=supplier_categories, back_populates="suppliers"
    )

    # Convenience properties for HTML templates & legacy accessors
    @property
    def primary_contact(self) -> "SupplierContact | None":
        if not self.contacts:
            return None
        for c in self.contacts:
            if c.is_primary:
                return c
        return self.contacts[0]

    @property
    def secondary_contact(self) -> "SupplierContact | None":
        if len(self.contacts) < 2:
            return None
        prim = self.primary_contact
        for c in self.contacts:
            if c is not prim:
                return c
        return None

    @property
    def primary_contact_person(self) -> str | None:
        c = self.primary_contact
        return c.name if c and c.name else None

    @property
    def designation(self) -> str | None:
        c = self.primary_contact
        return c.designation if c and c.designation else None

    @property
    def secondary_contact_person(self) -> str | None:
        c = self.secondary_contact
        return c.name if c and c.name else None

    @property
    def mobile_phones(self) -> list["SupplierPhone"]:
        return [p for p in self.phones if p.phone_type != "landline"]

    @property
    def landline_phones(self) -> list["SupplierPhone"]:
        return [p for p in self.phones if p.phone_type == "landline"]

    @property
    def primary_mobile(self) -> str | None:
        mobs = self.mobile_phones
        if mobs:
            return mobs[0].raw_number
        return self.phones[0].raw_number if self.phones else None

    @property
    def secondary_mobile(self) -> str | None:
        mobs = self.mobile_phones
        return mobs[1].raw_number if len(mobs) > 1 else None

    @property
    def landline(self) -> str | None:
        lls = self.landline_phones
        return lls[0].raw_number if lls else None

    @property
    def email(self) -> str | None:
        if not self.emails:
            return None
        for e in self.emails:
            if e.is_primary:
                return e.email
        return self.emails[0].email

    @property
    def gst_number(self) -> str | None:
        return self.gstin

    @property
    def full_address(self) -> str | None:
        return self.address_line

    @property
    def pin_code(self) -> str | None:
        return self.pincode

    @property
    def whatsapp_number(self) -> str | None:
        """Return E.164-style 91XXXXXXXXXX digits for wa.me links."""
        raw = self.primary_mobile
        norm = None
        mobs = self.mobile_phones
        if mobs:
            norm = mobs[0].normalized_number or normalize_phone(mobs[0].raw_number)
        elif raw:
            norm = normalize_phone(raw)
        if not norm:
            return None
        if len(norm) == 10 and norm[0] in "6789":
            return f"91{norm}"
        return norm

    def to_api_dict(self) -> dict[str, Any]:
        """Serialize supplier in the canonical nested JSON API contract."""
        contact_idx_by_id = {c.id: idx for idx, c in enumerate(self.contacts)}
        return {
            "id": str(self.id),
            "company": {
                "name": self.company_name or "",
                "type": self.company_type or "",
                "website": self.website or "",
                "gstin": self.gstin or "",
            },
            "address": {
                "line": self.address_line or "",
                "city": self.city or "",
                "district": self.district or "",
                "state": self.state or "",
                "pincode": self.pincode or "",
                "country": self.country or "India",
            },
            "main_category": self.main_category or "",
            "categories": [
                {"id": str(c.id), "name": c.name, "slug": c.slug} for c in self.categories
            ],
            "contacts": [
                {
                    "id": str(c.id),
                    "name": c.name,
                    "designation": c.designation or "",
                    "is_primary": bool(c.is_primary),
                }
                for c in self.contacts
            ],
            "phones": [
                {
                    "id": str(p.id),
                    "raw": p.raw_number,
                    "normalized": p.normalized_number or "",
                    "type": p.phone_type,
                    "contact_index": contact_idx_by_id.get(p.contact_id)
                    if p.contact_id
                    else None,
                    "source": p.source_side,
                }
                for p in self.phones
            ],
            "emails": [
                {
                    "id": str(e.id),
                    "email": e.email,
                    "is_primary": bool(e.is_primary),
                    "source": e.source_side,
                }
                for e in self.emails
            ],
            "materials": [
                {
                    "id": str(m.id),
                    "name": m.name,
                    "item_type": m.item_type,
                    "category": m.category or "",
                    "subcategory": m.subcategory or "",
                    "evidence_text": m.evidence_text or "",
                }
                for m in self.materials
            ],
            "images": {
                "front_path": self.front_image_path or "",
                "back_path": self.back_image_path or "",
            },
            "notes": self.notes or "",
            "scans": [
                {
                    "id": str(s.id),
                    "ocr_engine": s.ocr_engine,
                    "raw_text_front": s.raw_text_front or "",
                    "raw_text_back": s.raw_text_back or "",
                    "avg_confidence": s.avg_confidence,
                    "field_confidence": s.field_confidence or {},
                    "scanned_at": s.scanned_at.isoformat() if s.scanned_at else None,
                }
                for s in self.scans
            ],
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize supplier in flat shape for dashboard, duplicates, and exports."""
        cat_names = sorted(c.name for c in self.categories)
        mat_names = []
        seen_mats: set[str] = set()
        for m in self.materials:
            if m.name and m.name.lower() not in seen_mats:
                seen_mats.add(m.name.lower())
                mat_names.append(m.name)
        mat_names.sort()
        all_phones = [p.raw_number for p in self.phones if p.raw_number]
        all_emails = [e.email for e in self.emails if e.email]
        return {
            "id": str(self.id),
            "company_name": self.company_name or "",
            "company_type": self.company_type or "",
            "main_category": self.main_category or "",
            "primary_contact_person": self.primary_contact_person or "",
            "designation": self.designation or "",
            "primary_mobile": self.primary_mobile or "",
            "secondary_contact_person": self.secondary_contact_person or "",
            "secondary_mobile": self.secondary_mobile or "",
            "landline": self.landline or "",
            "all_phones": all_phones,
            "gst_number": self.gstin or "",
            "gstin": self.gstin or "",
            "email": self.email or "",
            "all_emails": all_emails,
            "website": self.website or "",
            "full_address": self.address_line or "",
            "address_line": self.address_line or "",
            "city": self.city or "",
            "district": self.district or "",
            "state": self.state or "",
            "pin_code": self.pincode or "",
            "pincode": self.pincode or "",
            "country": self.country or "India",
            "categories": cat_names,
            "category_ids": [str(c.id) for c in self.categories],
            "materials": mat_names,
            "equipment_supplied": self.equipment_supplied or ", ".join(mat_names),
            "notes": self.notes or "",
            "front_image_path": self.front_image_path or "",
            "back_image_path": self.back_image_path or "",
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class SupplierContact(db.Model):
    """Individual contact person associated with a supplier."""

    __tablename__ = "supplier_contacts"
    __table_args__ = (Index("ix_supplier_contacts_supplier_id", "supplier_id"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    supplier_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("suppliers.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    designation: Mapped[str | None] = mapped_column(String(255), nullable=True)
    is_primary: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    supplier: Mapped["Supplier"] = relationship(back_populates="contacts")
    phones: Mapped[list["SupplierPhone"]] = relationship(
        back_populates="contact",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class SupplierPhone(db.Model):
    """Normalized phone number associated with a supplier (and optionally a contact)."""

    __tablename__ = "supplier_phones"
    __table_args__ = (
        CheckConstraint(
            "phone_type IN ('mobile', 'landline', 'other')",
            name="ck_supplier_phones_type",
        ),
        Index("ix_supplier_phones_supplier_id", "supplier_id"),
        Index("ix_supplier_phones_normalized_number", "normalized_number"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    supplier_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("suppliers.id", ondelete="CASCADE"), nullable=False
    )
    contact_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("supplier_contacts.id", ondelete="CASCADE"), nullable=True
    )
    raw_number: Mapped[str] = mapped_column(String(100), nullable=False)
    normalized_number: Mapped[str | None] = mapped_column(String(32), nullable=True)
    phone_type: Mapped[str] = mapped_column(String(20), nullable=False, default="mobile")
    source_side: Mapped[str] = mapped_column(String(10), nullable=False, default="front")

    supplier: Mapped["Supplier"] = relationship(back_populates="phones")
    contact: Mapped["SupplierContact | None"] = relationship(back_populates="phones")


class SupplierEmail(db.Model):
    """Email address associated with a supplier."""

    __tablename__ = "supplier_emails"
    __table_args__ = (
        Index("ix_supplier_emails_supplier_id", "supplier_id"),
        Index("ix_supplier_emails_email", "email"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    supplier_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("suppliers.id", ondelete="CASCADE"), nullable=False
    )
    email: Mapped[str] = mapped_column(String(255), nullable=False)
    is_primary: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    source_side: Mapped[str] = mapped_column(String(10), nullable=False, default="front")

    supplier: Mapped["Supplier"] = relationship(back_populates="emails")


class SupplierMaterial(db.Model):
    """Product, material, equipment, or service supplied by a supplier."""

    __tablename__ = "supplier_materials"
    __table_args__ = (
        CheckConstraint(
            "item_type IN ('product', 'material', 'equipment', 'service')",
            name="ck_supplier_materials_item_type",
        ),
        Index("ix_supplier_materials_supplier_id", "supplier_id"),
        Index("ix_supplier_materials_name", "name"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    supplier_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("suppliers.id", ondelete="CASCADE"), nullable=False
    )
    material_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("materials.id", ondelete="SET NULL"), nullable=True
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    item_type: Mapped[str] = mapped_column(String(30), nullable=False, default="product")
    category: Mapped[str | None] = mapped_column(String(120), nullable=True)
    subcategory: Mapped[str | None] = mapped_column(String(120), nullable=True)
    evidence_text: Mapped[str | None] = mapped_column(Text, nullable=True)

    supplier: Mapped["Supplier"] = relationship(back_populates="materials")
    catalog_material: Mapped["Material | None"] = relationship(
        back_populates="supplier_materials"
    )


class OCRScan(db.Model):
    """Extracted OCR scan record (created on scan, linked to supplier on save)."""

    __tablename__ = "ocr_scans"
    __table_args__ = (
        Index("ix_ocr_scans_scanned_at_desc", text("scanned_at DESC")),
        Index("ix_ocr_scans_supplier_id", "supplier_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    supplier_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("suppliers.id", ondelete="CASCADE"), nullable=True
    )
    ocr_engine: Mapped[str] = mapped_column(String(50), nullable=False, default="easyocr")
    raw_text_front: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_text_back: Mapped[str | None] = mapped_column(Text, nullable=True)
    extraction_json: Mapped[dict[str, Any] | None] = mapped_column(JSONVariant, nullable=True)
    field_confidence: Mapped[dict[str, Any] | None] = mapped_column(JSONVariant, nullable=True)
    avg_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    duplicate_action: Mapped[str] = mapped_column(
        String(30), nullable=False, default="none"
    )
    scanned_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    supplier: Mapped["Supplier | None"] = relationship(back_populates="scans")


class BulkJob(db.Model):
    """Background batch OCR job for 500-1,000+ visiting cards."""

    __tablename__ = "bulk_jobs"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    job_type: Mapped[str] = mapped_column(String(20), nullable=False, default="upload")
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="pending")
    total_items: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completed_items: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_items: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    items: Mapped[list["BulkJobItem"]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )


class BulkJobItem(db.Model):
    """Individual card processing job inside a BulkJob."""

    __tablename__ = "bulk_job_items"
    __table_args__ = (Index("ix_bulk_job_items_job_status", "job_id", "status"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    job_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("bulk_jobs.id", ondelete="CASCADE"), nullable=False
    )
    contact_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True)
    supplier_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("suppliers.id", ondelete="SET NULL"), nullable=True
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False, default="card.jpg")
    image_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="pending")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    extracted_json: Mapped[dict[str, Any] | None] = mapped_column(JSONVariant, nullable=True)
    duplicates_json: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONVariant, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    job: Mapped["BulkJob"] = relationship(back_populates="items")


class VerifiedCorrection(db.Model):
    """Manually verified OCR/ML corrections stored for offline retraining."""

    __tablename__ = "verified_corrections"
    __table_args__ = (Index("ix_verified_corrections_field", "field_name"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    contact_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True)
    supplier_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("suppliers.id", ondelete="SET NULL"), nullable=True
    )
    scan_history_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True)
    ocr_scan_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("ocr_scans.id", ondelete="SET NULL"), nullable=True
    )
    field_name: Mapped[str] = mapped_column(String(60), nullable=False)
    extracted_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    corrected_value: Mapped[str] = mapped_column(Text, nullable=False)
    was_modified: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    ocr_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    ml_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
