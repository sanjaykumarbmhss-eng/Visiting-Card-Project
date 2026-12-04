"""Supplier contact business logic: search, duplicate detection, atomic save/merge, and materials."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from typing import Any

from flask import current_app
from sqlalchemy import Select, case, func, or_, select
from sqlalchemy.orm import selectinload

from database.db import db, normalize_phone, slugify_text
from database.models import (
    CardImage,
    Category,
    Contact,
    Material,
    ScanHistory,
    VerifiedCorrection,
)
from services.image_service import ValidatedImage
from services.storage_service import StorageService

logger = logging.getLogger(__name__)


class ContactServiceError(Exception):
    """Raised when a supplier contact operation fails."""


def get_all_categories() -> list[Category]:
    """Return all supplier categories ordered by default first, then name."""
    return (
        db.session.query(Category)
        .order_by(Category.is_default.desc(), Category.name.asc())
        .all()
    )


def get_all_materials() -> list[Material]:
    """Return all materials ordered alphabetically."""
    return db.session.query(Material).order_by(Material.name.asc()).all()


def get_today_scan_count() -> int:
    """Return the number of cards scanned since UTC midnight today."""
    today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    return (
        db.session.query(func.count(ScanHistory.id))
        .filter(ScanHistory.created_at >= today_start)
        .scalar()
        or 0
    )


def resolve_category_ids(raw_ids_or_slugs: list[str] | None) -> list[Category]:
    """Resolve a list of category UUIDs or slugs to Category ORM objects."""
    if not raw_ids_or_slugs:
        return []
    uuids: list[uuid.UUID] = []
    slugs: list[str] = []
    for item in raw_ids_or_slugs:
        clean = str(item).strip()
        if not clean:
            continue
        try:
            uuids.append(uuid.UUID(clean))
        except ValueError:
            slugs.append(clean.lower())

    filters = []
    if uuids:
        filters.append(Category.id.in_(uuids))
    if slugs:
        filters.append(Category.slug.in_(slugs))
    if not filters:
        return []
    return db.session.query(Category).filter(or_(*filters)).all()


def resolve_or_create_materials(material_names: list[str] | None) -> list[Material]:
    """Resolve material names to Material ORM objects, creating custom ones on the fly."""
    if not material_names:
        return []
    seen_slugs: set[str] = set()
    resolved: list[Material] = []

    with db.session.no_autoflush:
        for raw in material_names:
            name = raw.strip()
            if not name or len(name) > 120:
                continue
            slug = slugify_text(name)
            if slug in seen_slugs:
                continue
            seen_slugs.add(slug)

            mat = db.session.query(Material).filter(Material.slug == slug).first()
            if mat is None:
                mat = Material(name=name, slug=slug)
                db.session.add(mat)
                db.session.flush()
            resolved.append(mat)

    return resolved


def find_duplicates(
    primary_mobile: str | None = None,
    secondary_mobile: str | None = None,
    email: str | None = None,
    gst_number: str | None = None,
    company_name: str | None = None,
    exclude_contact_id: uuid.UUID | None = None,
) -> list[dict[str, Any]]:
    """Detect exact (phone, email, GSTIN) and fuzzy (company_name > 0.8) duplicate suppliers."""
    base_query = (
        db.session.query(Contact)
        .options(selectinload(Contact.categories), selectinload(Contact.materials))
        .filter(Contact.deleted_at.is_(None))
    )
    if exclude_contact_id:
        base_query = base_query.filter(Contact.id != exclude_contact_id)

    matches_by_id: dict[uuid.UUID, dict[str, Any]] = {}

    def _add_match(contact: Contact, reason: str, score: float) -> None:
        existing = matches_by_id.get(contact.id)
        if existing is None or score > existing["score"]:
            matches_by_id[contact.id] = {
                "contact": contact.to_dict(),
                "reason": reason,
                "score": round(score, 2),
            }

    phone_norms = {
        p for p in (normalize_phone(primary_mobile), normalize_phone(secondary_mobile)) if p
    }
    if phone_norms:
        phone_hits = base_query.filter(
            or_(
                Contact.primary_mobile_norm.in_(phone_norms),
                Contact.secondary_mobile_norm.in_(phone_norms),
            )
        ).all()
        for hit in phone_hits:
            _add_match(hit, "Exact mobile number match", 1.0)

    email_lower = email.strip().lower() if email else None
    if email_lower:
        email_hits = base_query.filter(Contact.email_lower == email_lower).all()
        for hit in email_hits:
            _add_match(hit, "Exact email match", 1.0)

    gst_upper = gst_number.strip().upper() if gst_number else None
    if gst_upper:
        gst_hits = base_query.filter(Contact.gst_number == gst_upper).all()
        for hit in gst_hits:
            _add_match(hit, "Exact GSTIN match", 1.0)

    threshold = float(current_app.config.get("FUZZY_DUPLICATE_THRESHOLD", 0.80))
    comp_clean = (company_name or "").strip()

    if comp_clean:
        dialect = db.session.get_bind().dialect.name
        if dialect == "postgresql":
            comp_sim = func.similarity(func.coalesce(Contact.company_name, ""), comp_clean)
            fuzzy_hits = (
                base_query.add_columns(comp_sim.label("sim"))
                .filter(comp_sim > threshold)
                .order_by(comp_sim.desc())
                .limit(5)
                .all()
            )
            for hit, sim in fuzzy_hits:
                _add_match(hit, "Similar company name", float(sim))
        else:
            candidates = (
                base_query.filter(Contact.company_name.isnot(None))
                .limit(500)
                .all()
            )
            for cand in candidates:
                c_sim = SequenceMatcher(
                    None, (cand.company_name or "").lower(), comp_clean.lower()
                ).ratio()
                if c_sim > threshold:
                    _add_match(cand, "Similar company name", c_sim)

    return sorted(matches_by_id.values(), key=lambda x: x["score"], reverse=True)


def _apply_contact_fields(
    contact: Contact,
    data: dict[str, Any],
    category_inputs: list[str] | None = None,
    material_names: list[str] | None = None,
) -> None:
    """Populate Contact attributes, categories, and materials."""
    text_fields = (
        "company_name",
        "primary_contact_person",
        "designation",
        "primary_mobile",
        "secondary_contact_person",
        "secondary_mobile",
        "landline",
        "gst_number",
        "email",
        "website",
        "full_address",
        "city",
        "district",
        "state",
        "pin_code",
        "equipment_supplied",
        "notes",
    )
    for field in text_fields:
        val = (data.get(field) or "").strip() or None
        setattr(contact, field, val)

    if category_inputs is not None:
        contact.categories = resolve_category_ids(category_inputs)

    if material_names is not None:
        contact.materials = resolve_or_create_materials(material_names)

    contact.sync_normalized_fields()


def save_scanned_contact(
    form_data: dict[str, Any],
    category_inputs: list[str],
    material_names: list[str],
    front_image: ValidatedImage | None = None,
    back_image: ValidatedImage | None = None,
    scan_meta: dict[str, Any] | None = None,
    duplicate_action: str = "none",
    merge_contact_id: str | None = None,
) -> Contact:
    """Upload card images and persist Contact + Categories + Materials + CardImage + ScanHistory."""
    uploaded_paths: list[str] = []
    meta = scan_meta or {}

    try:
        if duplicate_action == "merged" and merge_contact_id:
            try:
                target_uuid = uuid.UUID(merge_contact_id)
            except ValueError as exc:
                raise ContactServiceError("Invalid merge target supplier ID.") from exc

            contact = (
                db.session.query(Contact)
                .options(selectinload(Contact.images))
                .filter(Contact.id == target_uuid, Contact.deleted_at.is_(None))
                .first()
            )
            if contact is None:
                raise ContactServiceError("Target supplier for update was not found.")

            _apply_contact_fields(
                contact,
                form_data,
                category_inputs=category_inputs,
                material_names=material_names,
            )
            old_paths: list[str] = []
            for img in list(contact.images):
                if (img.side == "front" and front_image) or (img.side == "back" and back_image):
                    old_paths.append(img.storage_path)
                    db.session.delete(img)
            db.session.flush()
        else:
            contact = Contact()
            _apply_contact_fields(
                contact,
                form_data,
                category_inputs=category_inputs,
                material_names=material_names,
            )
            db.session.add(contact)
            db.session.flush()
            old_paths = []

        if front_image is not None:
            front_path = StorageService.upload_card_image(
                contact_id=str(contact.id),
                file_bytes=front_image.raw_bytes,
                extension=front_image.extension,
                mime_type=front_image.mime_type,
                side="front",
            )
            uploaded_paths.append(front_path)
            db.session.add(
                CardImage(
                    contact_id=contact.id,
                    side="front",
                    storage_path=front_path,
                    mime_type=front_image.mime_type,
                    file_size_bytes=len(front_image.raw_bytes),
                    width=front_image.width,
                    height=front_image.height,
                )
            )

        if back_image is not None:
            back_path = StorageService.upload_card_image(
                contact_id=str(contact.id),
                file_bytes=back_image.raw_bytes,
                extension=back_image.extension,
                mime_type=back_image.mime_type,
                side="back",
            )
            uploaded_paths.append(back_path)
            db.session.add(
                CardImage(
                    contact_id=contact.id,
                    side="back",
                    storage_path=back_path,
                    mime_type=back_image.mime_type,
                    file_size_bytes=len(back_image.raw_bytes),
                    width=back_image.width,
                    height=back_image.height,
                )
            )

        scan_row = ScanHistory(
            contact_id=contact.id,
            ocr_engine=str(meta.get("ocr_engine", "rapidocr"))[:50],
            raw_text_front=meta.get("raw_text_front"),
            raw_text_back=meta.get("raw_text_back"),
            extracted_json=meta.get("extracted_json"),
            avg_confidence=meta.get("avg_confidence"),
            duplicate_action=duplicate_action,
        )
        db.session.add(scan_row)
        db.session.flush()

        extracted_fields = meta.get("extracted_json") if isinstance(meta.get("extracted_json"), dict) else {}
        if extracted_fields:
            track_fields = (
                "company_name",
                "primary_contact_person",
                "primary_mobile",
                "secondary_mobile",
                "email",
                "gst_number",
                "full_address",
                "equipment_supplied",
            )
            for fname in track_fields:
                confirmed_val = (form_data.get(fname) or "").strip()
                if not confirmed_val:
                    continue
                f_meta = extracted_fields.get(fname) if isinstance(extracted_fields.get(fname), dict) else {}
                orig_val = (f_meta.get("value") or "").strip()
                db.session.add(
                    VerifiedCorrection(
                        contact_id=contact.id,
                        scan_history_id=scan_row.id,
                        field_name=fname,
                        extracted_value=orig_val or None,
                        corrected_value=confirmed_val,
                        was_modified=(orig_val != confirmed_val),
                        ocr_confidence=f_meta.get("ocr_confidence", f_meta.get("confidence")),
                        ml_confidence=f_meta.get("ml_confidence"),
                    )
                )

        db.session.commit()

        if old_paths:
            StorageService.delete_objects(old_paths)

        return contact

    except Exception as exc:
        db.session.rollback()
        if uploaded_paths:
            StorageService.delete_objects(uploaded_paths)
        if isinstance(exc, ContactServiceError):
            raise
        logger.exception(
            "Atomic supplier save failed; rolled back DB and deleted %d file(s)",
            len(uploaded_paths),
        )
        raise ContactServiceError("Could not save supplier. Please check storage/DB configuration.") from exc


def soft_delete_contact(contact_id: uuid.UUID) -> bool:
    """Soft-delete a supplier contact."""
    contact = (
        db.session.query(Contact)
        .filter(Contact.id == contact_id, Contact.deleted_at.is_(None))
        .first()
    )
    if contact is None:
        return False
    contact.deleted_at = datetime.now(timezone.utc)
    db.session.commit()
    return True


def get_contact_by_id(contact_id: uuid.UUID) -> Contact | None:
    """Fetch a single active supplier with categories, materials, and images eager-loaded."""
    return (
        db.session.query(Contact)
        .options(
            selectinload(Contact.categories),
            selectinload(Contact.materials),
            selectinload(Contact.images),
        )
        .filter(Contact.id == contact_id, Contact.deleted_at.is_(None))
        .first()
    )


def update_contact(
    contact_id: uuid.UUID,
    data: dict[str, Any],
    category_inputs: list[str] | None = None,
    material_names: list[str] | None = None,
) -> Contact | None:
    """Update an existing supplier contact."""
    contact = get_contact_by_id(contact_id)
    if contact is None:
        return None
    _apply_contact_fields(
        contact,
        data,
        category_inputs=category_inputs,
        material_names=material_names,
    )
    db.session.commit()
    return contact


def create_manual_contact(
    data: dict[str, Any],
    category_inputs: list[str] | None = None,
    material_names: list[str] | None = None,
) -> Contact:
    """Create a new supplier manually without scanning images."""
    contact = Contact()
    _apply_contact_fields(
        contact,
        data,
        category_inputs=category_inputs or [],
        material_names=material_names or [],
    )
    db.session.add(contact)
    db.session.commit()
    return contact


def build_filtered_contacts_query(
    q: str | None = None,
    category_id: str | None = None,
    material_id: str | None = None,
    city: str | None = None,
    state: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sort: str = "newest",
) -> Select[tuple[Contact]]:
    """Build a fast SQLAlchemy Select with FTS/pg_trgm search, ranking, filters, and sorting."""
    stmt = (
        select(Contact)
        .options(selectinload(Contact.categories), selectinload(Contact.materials))
        .where(Contact.deleted_at.is_(None))
    )

    rank_expr = None
    if q and q.strip():
        raw_q = q.strip()
        lower_q = raw_q.lower()
        stem_q = lower_q[:-1] if lower_q.endswith("s") and len(lower_q) > 3 else lower_q
        term = f"%{raw_q}%"
        stem_term = f"%{stem_q}%"
        norm_digits = normalize_phone(raw_q)

        conditions = [
            Contact.company_name.ilike(term),
            Contact.primary_contact_person.ilike(term),
            Contact.secondary_contact_person.ilike(term),
            Contact.gst_number.ilike(term),
            Contact.email.ilike(term),
            Contact.full_address.ilike(term),
            Contact.city.ilike(term),
            Contact.state.ilike(term),
            Contact.equipment_supplied.ilike(stem_term),
            Contact.materials.any(Material.name.ilike(stem_term)),
            Contact.categories.any(Category.name.ilike(stem_term)),
        ]
        if norm_digits and len(norm_digits) >= 4:
            conditions.append(Contact.primary_mobile_norm.ilike(f"%{norm_digits}%"))
            conditions.append(Contact.secondary_mobile_norm.ilike(f"%{norm_digits}%"))

        bind = db.session.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            conditions.append(
                Contact.search_vector.op("@@")(func.plainto_tsquery("english", raw_q))
            )

        stmt = stmt.where(or_(*conditions))

        # Exact company, GSTIN, or mobile match ranks first
        exact_cases = [
            (func.lower(func.coalesce(Contact.company_name, "")) == lower_q, 0),
            (func.upper(func.coalesce(Contact.gst_number, "")) == raw_q.upper(), 0),
        ]
        if norm_digits:
            exact_cases.append((Contact.primary_mobile_norm == norm_digits, 0))
            exact_cases.append((Contact.secondary_mobile_norm == norm_digits, 0))
        rank_expr = case(*exact_cases, else_=1)

    if category_id and category_id.strip():
        try:
            cat_uuid = uuid.UUID(category_id.strip())
            stmt = stmt.where(Contact.categories.any(Category.id == cat_uuid))
        except ValueError:
            pass

    if material_id and material_id.strip():
        try:
            mat_uuid = uuid.UUID(material_id.strip())
            stmt = stmt.where(Contact.materials.any(Material.id == mat_uuid))
        except ValueError:
            pass

    if city and city.strip():
        stmt = stmt.where(Contact.city.ilike(f"%{city.strip()}%"))

    if state and state.strip():
        stmt = stmt.where(Contact.state.ilike(f"%{state.strip()}%"))

    if date_from and date_from.strip():
        try:
            dt_from = datetime.strptime(date_from.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
            stmt = stmt.where(Contact.created_at >= dt_from)
        except ValueError:
            pass

    if date_to and date_to.strip():
        try:
            dt_to = datetime.strptime(date_to.strip(), "%Y-%m-%d").replace(
                tzinfo=timezone.utc
            ) + timedelta(days=1)
            stmt = stmt.where(Contact.created_at < dt_to)
        except ValueError:
            pass

    sort_map = {
        "newest": Contact.created_at.desc(),
        "oldest": Contact.created_at.asc(),
        "company_asc": func.coalesce(Contact.company_name, "zzz").asc(),
        "name_asc": func.coalesce(Contact.primary_contact_person, "zzz").asc(),
    }
    primary_order = sort_map.get(sort, Contact.created_at.desc())
    if rank_expr is not None:
        stmt = stmt.order_by(rank_expr.asc(), primary_order)
    else:
        stmt = stmt.order_by(primary_order)
    return stmt
