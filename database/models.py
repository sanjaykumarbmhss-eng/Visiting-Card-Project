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
    UniqueConstraint,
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

# Many-to-many association tables
contact_categories = Table(
    "contact_categories",
    db.metadata,
    Column(
        "contact_id",
        Uuid,
        ForeignKey("contacts.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column(
        "category_id",
        Uuid,
        ForeignKey("categories.id", ondelete="CASCADE"),
        primary_key=True,
    ),
)

contact_materials = Table(
    "contact_materials",
    db.metadata,
    Column(
        "contact_id",
        Uuid,
        ForeignKey("contacts.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column(
        "material_id",
        Uuid,
        ForeignKey("materials.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Index("ix_contact_materials_mat_contact", "material_id", "contact_id"),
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

    contacts: Mapped[list["Contact"]] = relationship(
        secondary=contact_categories, back_populates="categories"
    )


class Material(db.Model):
    """Material or equipment supplied by suppliers."""

    __tablename__ = "materials"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    slug: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    contacts: Mapped[list["Contact"]] = relationship(
        secondary=contact_materials, back_populates="materials"
    )


class Contact(db.Model):
    """Supplier record extracted from visiting cards or entered manually."""

    __tablename__ = "contacts"
    __table_args__ = (
        Index("ix_contacts_created_desc", text("created_at DESC")),
        Index("ix_contacts_primary_mobile_norm", "primary_mobile_norm"),
        Index("ix_contacts_secondary_mobile_norm", "secondary_mobile_norm"),
        Index("ix_contacts_email_lower", "email_lower"),
        Index("ix_contacts_gst_number", "gst_number"),
        Index("ix_contacts_deleted_at", "deleted_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)

    company_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    primary_contact_person: Mapped[str | None] = mapped_column(String(150), nullable=True)
    designation: Mapped[str | None] = mapped_column(String(120), nullable=True)

    primary_mobile: Mapped[str | None] = mapped_column(String(30), nullable=True)
    primary_mobile_norm: Mapped[str | None] = mapped_column(String(20), nullable=True)

    secondary_contact_person: Mapped[str | None] = mapped_column(String(150), nullable=True)
    secondary_mobile: Mapped[str | None] = mapped_column(String(30), nullable=True)
    secondary_mobile_norm: Mapped[str | None] = mapped_column(String(20), nullable=True)

    landline: Mapped[str | None] = mapped_column(String(30), nullable=True)
    gst_number: Mapped[str | None] = mapped_column(String(20), nullable=True)
    email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    email_lower: Mapped[str | None] = mapped_column(String(255), nullable=True)
    website: Mapped[str | None] = mapped_column(String(255), nullable=True)

    full_address: Mapped[str | None] = mapped_column(Text, nullable=True)
    city: Mapped[str | None] = mapped_column(String(100), nullable=True)
    district: Mapped[str | None] = mapped_column(String(100), nullable=True)
    state: Mapped[str | None] = mapped_column(String(100), nullable=True)
    pin_code: Mapped[str | None] = mapped_column(String(10), nullable=True)

    equipment_supplied: Mapped[str | None] = mapped_column(Text, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    search_vector: Mapped[str | None] = mapped_column(TSVectorVariant, nullable=True)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    categories: Mapped[list["Category"]] = relationship(
        secondary=contact_categories, back_populates="contacts"
    )
    materials: Mapped[list["Material"]] = relationship(
        secondary=contact_materials, back_populates="contacts"
    )
    images: Mapped[list["CardImage"]] = relationship(
        back_populates="contact", cascade="all, delete-orphan", passive_deletes=True
    )
    scan_histories: Mapped[list["ScanHistory"]] = relationship(back_populates="contact")

    def sync_normalized_fields(self) -> None:
        """Keep normalized phone, email, and GST fields synchronized for fast lookup."""
        self.primary_mobile_norm = normalize_phone(self.primary_mobile)
        self.secondary_mobile_norm = normalize_phone(self.secondary_mobile)
        self.email_lower = self.email.strip().lower() if self.email else None
        self.gst_number = self.gst_number.strip().upper() if self.gst_number else None

    @property
    def whatsapp_number(self) -> str | None:
        """Return E.164-style 91XXXXXXXXXX digits for wa.me links."""
        norm = self.primary_mobile_norm or normalize_phone(self.primary_mobile)
        if not norm:
            return None
        if len(norm) == 10 and norm[0] in "6789":
            return f"91{norm}"
        return norm

    def to_dict(self) -> dict[str, Any]:
        """Serialize supplier contact for JSON responses and exports."""
        cat_names = sorted(c.name for c in self.categories)
        mat_names = sorted(m.name for m in self.materials)
        return {
            "id": str(self.id),
            "company_name": self.company_name or "",
            "primary_contact_person": self.primary_contact_person or "",
            "designation": self.designation or "",
            "primary_mobile": self.primary_mobile or "",
            "secondary_contact_person": self.secondary_contact_person or "",
            "secondary_mobile": self.secondary_mobile or "",
            "landline": self.landline or "",
            "gst_number": self.gst_number or "",
            "email": self.email or "",
            "website": self.website or "",
            "full_address": self.full_address or "",
            "city": self.city or "",
            "district": self.district or "",
            "state": self.state or "",
            "pin_code": self.pin_code or "",
            "categories": cat_names,
            "category_ids": [str(c.id) for c in self.categories],
            "materials": mat_names,
            "equipment_supplied": self.equipment_supplied or "",
            "notes": self.notes or "",
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class CardImage(db.Model):
    """Metadata for private Supabase Storage visiting card images."""

    __tablename__ = "card_images"
    __table_args__ = (
        CheckConstraint("side IN ('front', 'back')", name="ck_card_images_side"),
        UniqueConstraint("contact_id", "side", name="uq_card_images_contact_side"),
        Index("ix_card_images_contact_id", "contact_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    contact_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("contacts.id", ondelete="CASCADE"), nullable=False
    )
    side: Mapped[str] = mapped_column(String(10), nullable=False)
    storage_path: Mapped[str] = mapped_column(String(512), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(50), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    contact: Mapped["Contact"] = relationship(back_populates="images")


class ScanHistory(db.Model):
    """Audit trail of confirmed OCR scans and duplicate resolution actions."""

    __tablename__ = "scan_history"
    __table_args__ = (
        Index("ix_scan_history_created_desc", text("created_at DESC")),
        Index("ix_scan_history_contact_id", "contact_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    contact_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("contacts.id", ondelete="SET NULL"), nullable=True
    )
    ocr_engine: Mapped[str] = mapped_column(String(50), nullable=False, default="easyocr")
    raw_text_front: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_text_back: Mapped[str | None] = mapped_column(Text, nullable=True)
    extracted_json: Mapped[dict[str, Any] | None] = mapped_column(JSONVariant, nullable=True)
    avg_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    duplicate_action: Mapped[str] = mapped_column(
        String(30), nullable=False, default="none"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    contact: Mapped["Contact | None"] = relationship(back_populates="scan_histories")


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
    contact_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("contacts.id", ondelete="SET NULL"), nullable=True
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
    contact_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("contacts.id", ondelete="SET NULL"), nullable=True
    )
    scan_history_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("scan_history.id", ondelete="SET NULL"), nullable=True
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
