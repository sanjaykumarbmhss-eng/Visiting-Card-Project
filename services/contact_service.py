"""Supplier business logic: validation, duplicate detection, atomic CRUD, search, and materials."""

from __future__ import annotations

import logging
import re
import uuid
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from typing import Any

from flask import current_app
from sqlalchemy import Select, case, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import selectinload

from database.db import db, normalize_phone, slugify_text
from database.models import (
    Category,
    Material,
    OCRScan,
    Supplier,
    SupplierContact,
    SupplierEmail,
    SupplierMaterial,
    SupplierPhone,
    VerifiedCorrection,
)
from services.image_service import ValidatedImage
from services.storage_service import StorageService

logger = logging.getLogger(__name__)


class ContactServiceError(Exception):
    """Raised when a supplier operation fails."""


class SupplierValidationError(ContactServiceError):
    """Raised when supplier input validation fails with per-field errors."""

    def __init__(self, fields: dict[str, str], message: str = "Validation failed.") -> None:
        super().__init__(message)
        self.fields = fields
        self.message = message


class DuplicateSupplierError(ContactServiceError):
    """Raised when matching supplier(s) exist and force_create is False."""

    def __init__(self, duplicates: list[dict[str, Any]]) -> None:
        super().__init__("Matching supplier(s) already exist.")
        self.duplicates = duplicates


class SupplierNotFoundError(ContactServiceError):
    """Raised when a target supplier is not found."""


def get_all_categories() -> list[Category]:
    """Return all supplier categories ordered by default first, then name."""
    return (
        db.session.query(Category)
        .order_by(Category.is_default.desc(), Category.name.asc())
        .all()
    )


def get_all_materials() -> list[Material]:
    """Return all catalog materials ordered alphabetically."""
    return db.session.query(Material).order_by(Material.name.asc()).all()


SUPPLIER_DONUT_BUCKETS: tuple[str, ...] = (
    "Automation",
    "Electrical",
    "Mechanical",
    "Motors & Pumps",
    "O-Ring",
    "Others",
)

SUPPLIER_BUCKET_COLORS: dict[str, str] = {
    "Automation": "#3B82F6",
    "Electrical": "#0D9488",
    "Mechanical": "#8B5CF6",
    "Motors & Pumps": "#0891B2",
    "O-Ring": "#10B981",
    "Others": "#64748B",
}


def get_supplier_bucket_color(bucket: str) -> str:
    """Return the fixed HEX color mapped to a supplier category bucket."""
    return SUPPLIER_BUCKET_COLORS.get(bucket, SUPPLIER_BUCKET_COLORS["Others"])


def classify_supplier_bucket(supplier: Supplier) -> str:
    """Deterministically assign each unique supplier to one of the 6 dashboard donut buckets."""
    cat_slugs = {c.slug.lower() for c in (supplier.categories or []) if c.slug}
    mat_parts = [m.name.lower() for m in (supplier.materials or []) if m.name]
    mat_cats = [(m.category or "").lower() for m in (supplier.materials or []) if m.category]
    if supplier.main_category:
        mat_cats.append(supplier.main_category.lower())
    if supplier.equipment_supplied:
        mat_parts.append(supplier.equipment_supplied.lower())
    mat_text = " ".join(mat_parts + mat_cats)

    if any(k in mat_text for k in ("o-ring", "o ring", "oring", "seal", "gasket")):
        return "O-Ring"
    if "motors-drives" in cat_slugs or "pumps-valves" in cat_slugs or any(
        k in mat_text for k in ("motor", "pump", "valve")
    ):
        return "Motors & Pumps"
    if "electrical-automation" in cat_slugs and any(
        k in mat_text for k in ("automation", "plc", "scada", "vfd", "hmi", "sensor")
    ):
        return "Automation"
    if "electrical-automation" in cat_slugs or "cables-wires" in cat_slugs or any(
        k in mat_text for k in ("electrical", "cable", "wire", "switchgear", "panel")
    ):
        return "Electrical"
    if (
        cat_slugs
        & {
            "bearings-transmission",
            "hydraulics-pneumatics",
            "welding-fabrication",
            "industrial-tools-hardware",
            "manufacturing-engineering",
        }
        or "mechanical" in mat_text
    ):
        return "Mechanical"
    return "Others"


def compute_supplier_donut_counts(suppliers: list[Supplier]) -> dict[str, Any]:
    """Count each unique active supplier once across the 6 Supplier Categories buckets."""
    counts: dict[str, int] = {b: 0 for b in SUPPLIER_DONUT_BUCKETS}
    for s in suppliers:
        counts[classify_supplier_bucket(s)] += 1
    total = sum(counts.values())
    items = []
    for name in SUPPLIER_DONUT_BUCKETS:
        cnt = counts[name]
        pct = round((cnt / total) * 100, 1) if total > 0 else 0.0
        items.append(
            {
                "name": name,
                "count": cnt,
                "percentage": pct,
                "color": get_supplier_bucket_color(name),
            }
        )
    return {
        "labels": list(SUPPLIER_DONUT_BUCKETS),
        "values": [counts[b] for b in SUPPLIER_DONUT_BUCKETS],
        "colors": [get_supplier_bucket_color(b) for b in SUPPLIER_DONUT_BUCKETS],
        "items": items,
        "total": total,
    }


def get_today_scan_count() -> int:
    """Return the number of cards scanned since UTC midnight today."""
    today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    return (
        db.session.query(func.count(OCRScan.id))
        .filter(OCRScan.scanned_at >= today_start, OCRScan.supplier_id.isnot(None))
        .scalar()
        or 0
    )


def resolve_category_ids(raw_ids_or_slugs: list[str] | None) -> list[Category]:
    """Resolve a list of category UUIDs, slugs, or names to Category ORM objects."""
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
            slugs.append(slugify_text(clean))
            slugs.append(clean.lower())

    filters = []
    if uuids:
        filters.append(Category.id.in_(uuids))
    if slugs:
        filters.append(Category.slug.in_(slugs))
    if not filters:
        return []
    return db.session.query(Category).filter(or_(*filters)).all()


def _resolve_or_create_catalog_material(name: str) -> Material | None:
    """Resolve a material name to a catalog Material row, creating it if missing."""
    clean = name.strip()
    if not clean or len(clean) > 120:
        return None
    slug = slugify_text(clean)
    mat = db.session.query(Material).filter(Material.slug == slug).first()
    if mat is None:
        mat = Material(name=clean, slug=slug)
        db.session.add(mat)
        db.session.flush()
    return mat


def resolve_or_create_materials(material_names: list[str] | None) -> list[Material]:
    """Resolve material names to catalog Material ORM objects, creating custom ones on the fly."""
    if not material_names:
        return []
    seen_slugs: set[str] = set()
    resolved: list[Material] = []

    with db.session.no_autoflush:
        for raw in material_names:
            clean = raw.strip()
            if not clean or len(clean) > 120:
                continue
            slug = slugify_text(clean)
            if slug in seen_slugs:
                continue
            seen_slugs.add(slug)
            mat = _resolve_or_create_catalog_material(clean)
            if mat is not None:
                resolved.append(mat)

    return resolved


def _normalize_phone_entry(raw: str, provided_norm: str = "", phone_type: str = "mobile") -> tuple[str, str]:
    """Compute normalized digits and validate a phone entry."""
    clean_raw = raw.strip()
    digits = re.sub(r"\D", "", clean_raw)
    if provided_norm:
        norm_digits = re.sub(r"\D", "", provided_norm)
    else:
        norm_digits = normalize_phone(clean_raw) or digits

    if not digits:
        return "", ""

    if len(digits) < 7 or len(digits) > 15:
        return norm_digits, f"Phone number must have 7 to 15 digits (got {len(digits)})."

    if phone_type == "mobile" and len(norm_digits) == 10 and not clean_raw.startswith("+"):
        # Allow standard 10-digit Indian mobile (6-9) or general 10-digit numbers
        if norm_digits[0] not in "6789" and not digits.startswith("0"):
            pass  # international 10-digit like US 6508533000 is valid

    return norm_digits, ""


def validate_supplier_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Validate the canonical nested JSON save/update payload and return (normalized, field_errors)."""
    from services.ocr_service import validate_email, validate_gstin_detailed

    if not isinstance(payload, dict):
        return {}, {"_body": "Request body must be a JSON object."}

    errors: dict[str, str] = {}

    company_in = payload.get("company") if isinstance(payload.get("company"), dict) else {}
    address_in = payload.get("address") if isinstance(payload.get("address"), dict) else {}
    contacts_in = payload.get("contacts") if isinstance(payload.get("contacts"), list) else []
    phones_in = payload.get("phones") if isinstance(payload.get("phones"), list) else []
    emails_in = payload.get("emails") if isinstance(payload.get("emails"), list) else []
    materials_in = payload.get("materials") if isinstance(payload.get("materials"), list) else []
    images_in = payload.get("images") if isinstance(payload.get("images"), dict) else {}
    ocr_in = payload.get("ocr") if isinstance(payload.get("ocr"), dict) else None

    comp_name = str(company_in.get("name") or "").strip()
    comp_type = str(company_in.get("type") or "").strip()
    website = str(company_in.get("website") or "").strip()
    gstin = re.sub(r"[\s\-]+", "", str(company_in.get("gstin") or "").strip().upper())

    if gstin:
        gst_res = validate_gstin_detailed(gstin)
        valid_format = bool(
            len(gstin) == 15
            and gst_res.get("valid_state_code")
            and gst_res.get("valid_pan")
            and gst_res.get("valid_entity")
            and re.fullmatch(r"[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]", gstin)
        )
        if not valid_format:
            reason = gst_res.get("reason") or "invalid GSTIN format"
            errors["company.gstin"] = f"Invalid GSTIN: {reason}"

    addr_line = str(address_in.get("line") or "").strip()
    city = str(address_in.get("city") or "").strip()
    district = str(address_in.get("district") or "").strip()
    state = str(address_in.get("state") or "").strip()
    pincode = str(address_in.get("pincode") or "").strip()
    country = str(address_in.get("country") or "India").strip() or "India"

    clean_contacts: list[dict[str, Any]] = []
    for idx, c in enumerate(contacts_in):
        if not isinstance(c, dict):
            continue
        c_name = str(c.get("name") or "").strip()
        c_desig = str(c.get("designation") or "").strip()
        if not c_name and not c_desig:
            continue
        clean_contacts.append(
            {
                "name": c_name,
                "designation": c_desig or None,
                "is_primary": bool(c.get("is_primary", False)),
            }
        )
    if clean_contacts and not any(c["is_primary"] for c in clean_contacts):
        clean_contacts[0]["is_primary"] = True

    clean_phones: list[dict[str, Any]] = []
    for idx, p in enumerate(phones_in):
        if not isinstance(p, dict):
            continue
        raw_num = str(p.get("raw") or "").strip()
        prov_norm = str(p.get("normalized") or "").strip()
        if not raw_num and not prov_norm:
            continue
        raw_num = raw_num or prov_norm
        p_type = str(p.get("type") or "mobile").strip().lower()
        if p_type not in ("mobile", "landline", "other"):
            p_type = "mobile"
        src = str(p.get("source") or "front").strip().lower()
        if src not in ("front", "back", "manual"):
            src = "front"
        c_idx = p.get("contact_index")
        if not isinstance(c_idx, int) or c_idx < 0 or c_idx >= len(clean_contacts):
            c_idx = None

        norm_num, phone_err = _normalize_phone_entry(raw_num, prov_norm, p_type)
        if phone_err:
            errors[f"phones.{idx}.raw"] = phone_err
        else:
            clean_phones.append(
                {
                    "raw": raw_num,
                    "normalized": norm_num or None,
                    "type": p_type,
                    "contact_index": c_idx,
                    "source": src,
                }
            )

    clean_emails: list[dict[str, Any]] = []
    for idx, e in enumerate(emails_in):
        if not isinstance(e, dict):
            continue
        em_val = str(e.get("email") or "").strip().lower()
        if not em_val:
            continue
        is_valid, reason = validate_email(em_val)
        if not is_valid:
            errors[f"emails.{idx}.email"] = reason or "Invalid email format."
        else:
            src = str(e.get("source") or "front").strip().lower()
            if src not in ("front", "back", "manual"):
                src = "front"
            clean_emails.append(
                {
                    "email": em_val,
                    "is_primary": bool(e.get("is_primary", False)),
                    "source": src,
                }
            )
    if clean_emails and not any(e["is_primary"] for e in clean_emails):
        clean_emails[0]["is_primary"] = True

    clean_materials: list[dict[str, Any]] = []
    seen_mat_keys: set[str] = set()
    for m in materials_in:
        if isinstance(m, str):
            m_name = m.strip()
            m_dict: dict[str, Any] = {"name": m_name}
        elif isinstance(m, dict):
            m_dict = m
            m_name = str(m.get("name") or "").strip()
        else:
            continue
        if not m_name:
            continue
        key_lower = m_name.lower()
        if key_lower in seen_mat_keys:
            continue
        seen_mat_keys.add(key_lower)
        item_type = str(m_dict.get("item_type") or "product").strip().lower()
        if item_type not in ("product", "material", "equipment", "service"):
            item_type = "product"
        clean_materials.append(
            {
                "name": m_name[:255],
                "item_type": item_type,
                "category": str(m_dict.get("category") or "").strip()[:120] or None,
                "subcategory": str(m_dict.get("subcategory") or "").strip()[:120] or None,
                "evidence_text": str(m_dict.get("evidence_text") or "").strip() or None,
            }
        )

    has_identity = bool(
        comp_name
        or any(c["name"] for c in clean_contacts)
        or clean_phones
        or clean_emails
    )
    if not has_identity:
        errors["company.name"] = (
            "Please enter at least a company name, contact person, phone number, or email."
        )

    main_category = str(
        payload.get("main_category") or company_in.get("main_category") or ""
    ).strip() or None
    if not main_category:
        for m in clean_materials:
            if m.get("category"):
                main_category = m["category"]
                break

    category_inputs = payload.get("category_ids")
    if not isinstance(category_inputs, list):
        category_inputs = []

    normalized = {
        "company": {
            "name": comp_name or None,
            "type": comp_type or None,
            "website": website or None,
            "gstin": gstin or None,
        },
        "address": {
            "line": addr_line or None,
            "city": city or None,
            "district": district or None,
            "state": state or None,
            "pincode": pincode or None,
            "country": country,
        },
        "main_category": main_category,
        "category_ids": [str(x).strip() for x in category_inputs if str(x).strip()],
        "notes": str(payload.get("notes") or "").strip() or None,
        "contacts": clean_contacts,
        "phones": clean_phones,
        "emails": clean_emails,
        "materials": clean_materials,
        "images": {
            "front_path": str(images_in.get("front_path") or "").strip() or None,
            "back_path": str(images_in.get("back_path") or "").strip() or None,
        },
        "ocr": ocr_in,
        "force_create": bool(payload.get("force_create", False)),
    }
    return normalized, errors


def find_duplicates(
    primary_mobile: str | None = None,
    secondary_mobile: str | None = None,
    email: str | None = None,
    gst_number: str | None = None,
    company_name: str | None = None,
    exclude_contact_id: uuid.UUID | None = None,
    phones: list[str] | None = None,
    emails: list[str] | None = None,
    gstin: str | None = None,
    exclude_supplier_id: uuid.UUID | None = None,
) -> list[dict[str, Any]]:
    """Detect exact (GSTIN, phone, email) and fuzzy (company_name > 0.80) duplicate suppliers."""
    excl_id = exclude_supplier_id or exclude_contact_id

    base_query = (
        db.session.query(Supplier)
        .options(
            selectinload(Supplier.contacts),
            selectinload(Supplier.phones),
            selectinload(Supplier.emails),
            selectinload(Supplier.materials),
            selectinload(Supplier.categories),
        )
        .filter(Supplier.deleted_at.is_(None))
    )
    if excl_id:
        base_query = base_query.filter(Supplier.id != excl_id)

    matches_by_id: dict[uuid.UUID, dict[str, Any]] = {}

    def _add_match(supplier: Supplier, reason: str, score: float) -> None:
        existing = matches_by_id.get(supplier.id)
        if existing is None or score > existing["score"]:
            matches_by_id[supplier.id] = {
                "supplier": supplier.to_api_dict(),
                "contact": supplier.to_dict(),
                "reason": reason,
                "score": round(score, 2),
            }

    raw_gst = gstin if gstin is not None else gst_number
    gst_upper = raw_gst.strip().upper() if raw_gst else None
    if gst_upper:
        gst_hits = base_query.filter(Supplier.gstin == gst_upper).all()
        for hit in gst_hits:
            _add_match(hit, "Exact GSTIN match", 1.0)

    raw_phones = list(phones or [])
    for p in (primary_mobile, secondary_mobile):
        if p:
            raw_phones.append(p)
    phone_norms = {
        norm
        for p in raw_phones
        for norm in (normalize_phone(p) or re.sub(r"\D", "", p),)
        if norm
    }
    if phone_norms:
        phone_hits = base_query.filter(
            Supplier.phones.any(SupplierPhone.normalized_number.in_(phone_norms))
        ).all()
        for hit in phone_hits:
            _add_match(hit, "Exact phone number match", 1.0)

    raw_emails = list(emails or [])
    if email:
        raw_emails.append(email)
    email_lowers = {e.strip().lower() for e in raw_emails if e and e.strip()}
    if email_lowers:
        email_hits = base_query.filter(
            Supplier.emails.any(func.lower(SupplierEmail.email).in_(email_lowers))
        ).all()
        for hit in email_hits:
            _add_match(hit, "Exact email match", 1.0)

    threshold = float(current_app.config.get("FUZZY_DUPLICATE_THRESHOLD", 0.80))
    comp_clean = (company_name or "").strip()

    if comp_clean:
        dialect = db.session.get_bind().dialect.name
        if dialect == "postgresql":
            comp_sim = func.similarity(func.coalesce(Supplier.company_name, ""), comp_clean)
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
                base_query.filter(Supplier.company_name.isnot(None))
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


def _delete_unreferenced_images(paths: list[str | None]) -> None:
    """Delete storage objects only if no active or stored supplier row still references them."""
    to_delete: list[str] = []
    for p in paths:
        if not p:
            continue
        ref = (
            db.session.query(Supplier.id)
            .filter(or_(Supplier.front_image_path == p, Supplier.back_image_path == p))
            .first()
        )
        if ref is None:
            to_delete.append(p)
    if to_delete:
        StorageService.delete_objects(to_delete)


def _populate_supplier_children(
    supplier: Supplier,
    normalized: dict[str, Any],
) -> None:
    """Insert contacts, phones, emails, materials, and categories onto a flushed Supplier."""
    created_contacts: list[SupplierContact] = []
    for c in normalized["contacts"]:
        sc = SupplierContact(
            supplier_id=supplier.id,
            name=c["name"],
            designation=c["designation"],
            is_primary=c["is_primary"],
        )
        db.session.add(sc)
        created_contacts.append(sc)
    if created_contacts:
        db.session.flush()

    for p in normalized["phones"]:
        c_idx = p.get("contact_index")
        contact_id = (
            created_contacts[c_idx].id
            if c_idx is not None and 0 <= c_idx < len(created_contacts)
            else None
        )
        db.session.add(
            SupplierPhone(
                supplier_id=supplier.id,
                contact_id=contact_id,
                raw_number=p["raw"],
                normalized_number=p["normalized"],
                phone_type=p["type"],
                source_side=p["source"],
            )
        )

    for e in normalized["emails"]:
        db.session.add(
            SupplierEmail(
                supplier_id=supplier.id,
                email=e["email"],
                is_primary=e["is_primary"],
                source_side=e["source"],
            )
        )

    mat_names: list[str] = []
    for m in normalized["materials"]:
        cat_mat = _resolve_or_create_catalog_material(m["name"])
        db.session.add(
            SupplierMaterial(
                supplier_id=supplier.id,
                material_id=cat_mat.id if cat_mat else None,
                name=m["name"],
                item_type=m["item_type"],
                category=m["category"],
                subcategory=m["subcategory"],
                evidence_text=m["evidence_text"],
            )
        )
        mat_names.append(m["name"])

    supplier.equipment_supplied = ", ".join(mat_names) if mat_names else None

    cat_inputs = list(normalized.get("category_ids") or [])
    if not cat_inputs and normalized.get("main_category"):
        cat_inputs = [normalized["main_category"]]
    if cat_inputs:
        supplier.categories = resolve_category_ids(cat_inputs)


def get_supplier_by_id(supplier_id: uuid.UUID) -> Supplier | None:
    """Fetch a single active supplier with all child collections eager-loaded."""
    return (
        db.session.query(Supplier)
        .options(
            selectinload(Supplier.contacts),
            selectinload(Supplier.phones),
            selectinload(Supplier.emails),
            selectinload(Supplier.materials),
            selectinload(Supplier.categories),
            selectinload(Supplier.scans),
        )
        .filter(Supplier.id == supplier_id, Supplier.deleted_at.is_(None))
        .first()
    )


def get_contact_by_id(contact_id: uuid.UUID) -> Supplier | None:
    """Alias for get_supplier_by_id used by HTML supplier detail routes."""
    return get_supplier_by_id(contact_id)


def create_supplier_from_payload(payload: dict[str, Any]) -> Supplier:
    """Validate, check duplicates, and atomically persist a Supplier and all child rows."""
    normalized, errors = validate_supplier_payload(payload)
    if errors:
        raise SupplierValidationError(errors)

    if not normalized["force_create"]:
        dups = find_duplicates(
            gstin=normalized["company"]["gstin"],
            phones=[p["raw"] for p in normalized["phones"]],
            emails=[e["email"] for e in normalized["emails"]],
            company_name=normalized["company"]["name"],
        )
        if dups:
            raise DuplicateSupplierError(dups)

    img_paths = [
        normalized["images"].get("front_path"),
        normalized["images"].get("back_path"),
    ]

    try:
        supplier = Supplier(
            company_name=normalized["company"]["name"],
            company_type=normalized["company"]["type"],
            website=normalized["company"]["website"],
            gstin=normalized["company"]["gstin"],
            address_line=normalized["address"]["line"],
            city=normalized["address"]["city"],
            district=normalized["address"]["district"],
            state=normalized["address"]["state"],
            pincode=normalized["address"]["pincode"],
            country=normalized["address"]["country"],
            main_category=normalized["main_category"],
            notes=normalized["notes"],
            front_image_path=normalized["images"].get("front_path"),
            back_image_path=normalized["images"].get("back_path"),
        )
        db.session.add(supplier)
        db.session.flush()

        _populate_supplier_children(supplier, normalized)

        ocr_in = normalized.get("ocr")
        if ocr_in is not None:
            raw_scan_id = ocr_in.get("scan_id")
            scan_row: OCRScan | None = None
            if raw_scan_id:
                try:
                    scan_uuid = uuid.UUID(str(raw_scan_id))
                    scan_row = db.session.get(OCRScan, scan_uuid)
                except ValueError:
                    scan_row = None

            raw_front = str(ocr_in.get("raw_text_front") or "") or None
            raw_back = str(ocr_in.get("raw_text_back") or "") or None
            conf_map = ocr_in.get("confidence") if isinstance(ocr_in.get("confidence"), dict) else None
            avg_conf = ocr_in.get("avg_confidence")
            if avg_conf is None and conf_map:
                numeric_confs = [float(v) for v in conf_map.values() if isinstance(v, (int, float))]
                avg_conf = round(sum(numeric_confs) / len(numeric_confs), 2) if numeric_confs else None

            if scan_row is not None:
                scan_row.supplier_id = supplier.id
                if raw_front is not None:
                    scan_row.raw_text_front = raw_front
                if raw_back is not None:
                    scan_row.raw_text_back = raw_back
                if conf_map is not None:
                    scan_row.field_confidence = conf_map
                if avg_conf is not None:
                    scan_row.avg_confidence = avg_conf
                scan_row.duplicate_action = "saved_anyway" if normalized["force_create"] else "none"
            else:
                scan_row = OCRScan(
                    supplier_id=supplier.id,
                    ocr_engine=str(ocr_in.get("ocr_engine") or "easyocr")[:50],
                    raw_text_front=raw_front,
                    raw_text_back=raw_back,
                    extraction_json=ocr_in.get("extraction_json") if isinstance(ocr_in.get("extraction_json"), dict) else None,
                    field_confidence=conf_map,
                    avg_confidence=avg_conf,
                    duplicate_action="saved_anyway" if normalized["force_create"] else "none",
                )
                db.session.add(scan_row)

        db.session.commit()
    except IntegrityError as exc:
        db.session.rollback()
        _delete_unreferenced_images(img_paths)
        logger.exception("IntegrityError saving supplier")
        if normalized["company"]["gstin"]:
            existing = (
                db.session.query(Supplier)
                .filter(
                    Supplier.gstin == normalized["company"]["gstin"],
                    Supplier.deleted_at.is_(None),
                )
                .first()
            )
            if existing is not None:
                raise DuplicateSupplierError(
                    [
                        {
                            "supplier": existing.to_api_dict(),
                            "contact": existing.to_dict(),
                            "reason": "Exact GSTIN match",
                            "score": 1.0,
                        }
                    ]
                ) from exc
        raise ContactServiceError("Database constraint prevented saving supplier.") from exc
    except Exception as exc:
        db.session.rollback()
        _delete_unreferenced_images(img_paths)
        logger.exception("Failed to save supplier; rolled back transaction")
        raise ContactServiceError(f"Could not save supplier: {exc}") from exc

    supplier_id = supplier.id
    db.session.expire_all()
    saved = get_supplier_by_id(supplier_id)
    if saved is None:
        raise ContactServiceError("Supplier committed but could not be re-queried.")
    return saved


def update_supplier_from_payload(
    supplier_id: uuid.UUID,
    payload: dict[str, Any],
) -> Supplier:
    """Validate and update a supplier, replacing all child rows inside one transaction."""
    normalized, errors = validate_supplier_payload(payload)
    if errors:
        raise SupplierValidationError(errors)

    try:
        supplier = get_supplier_by_id(supplier_id)
        if supplier is None:
            raise SupplierNotFoundError("Supplier not found.")

        supplier.company_name = normalized["company"]["name"]
        supplier.company_type = normalized["company"]["type"]
        supplier.website = normalized["company"]["website"]
        supplier.gstin = normalized["company"]["gstin"]
        supplier.address_line = normalized["address"]["line"]
        supplier.city = normalized["address"]["city"]
        supplier.district = normalized["address"]["district"]
        supplier.state = normalized["address"]["state"]
        supplier.pincode = normalized["address"]["pincode"]
        supplier.country = normalized["address"]["country"]
        supplier.main_category = normalized["main_category"]
        if normalized["notes"] is not None or "notes" in payload:
            supplier.notes = normalized["notes"]
        if normalized["images"].get("front_path"):
            supplier.front_image_path = normalized["images"]["front_path"]
        if normalized["images"].get("back_path"):
            supplier.back_image_path = normalized["images"]["back_path"]

        db.session.query(SupplierPhone).filter(SupplierPhone.supplier_id == supplier.id).delete(
            synchronize_session=False
        )
        db.session.query(SupplierContact).filter(SupplierContact.supplier_id == supplier.id).delete(
            synchronize_session=False
        )
        db.session.query(SupplierEmail).filter(SupplierEmail.supplier_id == supplier.id).delete(
            synchronize_session=False
        )
        db.session.query(SupplierMaterial).filter(SupplierMaterial.supplier_id == supplier.id).delete(
            synchronize_session=False
        )
        db.session.flush()

        _populate_supplier_children(supplier, normalized)
        db.session.commit()
    except (SupplierNotFoundError, SupplierValidationError):
        db.session.rollback()
        raise
    except IntegrityError as exc:
        db.session.rollback()
        logger.exception("IntegrityError updating supplier %s", supplier_id)
        raise ContactServiceError("Duplicate GSTIN or constraint violation.") from exc
    except Exception as exc:
        db.session.rollback()
        logger.exception("Failed to update supplier %s", supplier_id)
        raise ContactServiceError(f"Could not update supplier: {exc}") from exc

    db.session.expire_all()
    updated = get_supplier_by_id(supplier_id)
    if updated is None:
        raise SupplierNotFoundError("Supplier not found after update.")
    return updated


def delete_supplier(supplier_id: uuid.UUID) -> bool:
    """Delete a supplier (cascading child rows) and remove unreferenced images."""
    try:
        supplier = (
            db.session.query(Supplier)
            .filter(Supplier.id == supplier_id, Supplier.deleted_at.is_(None))
            .first()
        )
        if supplier is None:
            return False
        img_paths = [supplier.front_image_path, supplier.back_image_path]
        db.session.delete(supplier)
        db.session.commit()
        _delete_unreferenced_images(img_paths)
        return True
    except Exception as exc:
        db.session.rollback()
        logger.exception("Failed to delete supplier %s", supplier_id)
        raise ContactServiceError(f"Could not delete supplier: {exc}") from exc


def soft_delete_contact(supplier_id: uuid.UUID) -> bool:
    """Soft-delete a supplier record for HTML UI delete."""
    try:
        supplier = (
            db.session.query(Supplier)
            .filter(Supplier.id == supplier_id, Supplier.deleted_at.is_(None))
            .first()
        )
        if supplier is None:
            return False
        supplier.deleted_at = datetime.now(timezone.utc)
        db.session.commit()
        return True
    except Exception as exc:
        db.session.rollback()
        logger.exception("Failed to soft-delete supplier %s", supplier_id)
        raise ContactServiceError(f"Could not delete supplier: {exc}") from exc


def _flat_to_payload(
    data: dict[str, Any],
    category_inputs: list[str] | None = None,
    material_names: list[str] | None = None,
) -> dict[str, Any]:
    """Convert flat form dictionary (manual add / legacy edit / bulk approve) into nested save payload."""
    contacts: list[dict[str, Any]] = []
    prim_name = (data.get("primary_contact_person") or "").strip()
    desig = (data.get("designation") or "").strip()
    if prim_name or desig:
        contacts.append({"name": prim_name, "designation": desig, "is_primary": True})
    sec_name = (data.get("secondary_contact_person") or "").strip()
    if sec_name:
        contacts.append({"name": sec_name, "designation": "", "is_primary": False})

    phones: list[dict[str, Any]] = []
    if (data.get("primary_mobile") or "").strip():
        phones.append(
            {
                "raw": data["primary_mobile"].strip(),
                "type": "mobile",
                "contact_index": 0 if contacts else None,
                "source": "front",
            }
        )
    if (data.get("secondary_mobile") or "").strip():
        phones.append(
            {
                "raw": data["secondary_mobile"].strip(),
                "type": "mobile",
                "contact_index": 1 if len(contacts) > 1 else None,
                "source": "front",
            }
        )
    if (data.get("landline") or "").strip():
        phones.append(
            {
                "raw": data["landline"].strip(),
                "type": "landline",
                "contact_index": None,
                "source": "front",
            }
        )

    emails: list[dict[str, Any]] = []
    if (data.get("email") or "").strip():
        emails.append({"email": data["email"].strip(), "is_primary": True, "source": "front"})

    mat_list: list[dict[str, Any]] = []
    raw_mats = list(material_names or [])
    if not raw_mats and (data.get("equipment_supplied") or "").strip():
        raw_mats = [m.strip() for m in data["equipment_supplied"].split(",") if m.strip()]
    for m_name in raw_mats:
        if m_name.strip():
            mat_list.append({"name": m_name.strip(), "item_type": "material"})

    return {
        "company": {
            "name": (data.get("company_name") or "").strip(),
            "type": (data.get("company_type") or "").strip(),
            "website": (data.get("website") or "").strip(),
            "gstin": (data.get("gst_number") or data.get("gstin") or "").strip(),
        },
        "address": {
            "line": (data.get("full_address") or data.get("address_line") or "").strip(),
            "city": (data.get("city") or "").strip(),
            "district": (data.get("district") or "").strip(),
            "state": (data.get("state") or "").strip(),
            "pincode": (data.get("pin_code") or data.get("pincode") or "").strip(),
            "country": (data.get("country") or "India").strip(),
        },
        "category_ids": list(category_inputs or []),
        "notes": (data.get("notes") or "").strip(),
        "contacts": contacts,
        "phones": phones,
        "emails": emails,
        "materials": mat_list,
    }


def create_manual_contact(
    data: dict[str, Any],
    category_inputs: list[str] | None = None,
    material_names: list[str] | None = None,
) -> Supplier:
    """Create a new supplier manually from flat form data."""
    payload = _flat_to_payload(data, category_inputs=category_inputs, material_names=material_names)
    payload["force_create"] = True
    return create_supplier_from_payload(payload)


def update_contact(
    contact_id: uuid.UUID,
    data: dict[str, Any],
    category_inputs: list[str] | None = None,
    material_names: list[str] | None = None,
) -> Supplier | None:
    """Update an existing supplier from flat form data (preserving omitted fields)."""
    existing = get_supplier_by_id(contact_id)
    if existing is None:
        return None
    merged_data = existing.to_dict()
    merged_data.update(data)
    cats = category_inputs if category_inputs is not None else [str(c.id) for c in existing.categories]
    mats = material_names if material_names is not None else [m.name for m in existing.materials]
    payload = _flat_to_payload(merged_data, category_inputs=cats, material_names=mats)
    return update_supplier_from_payload(contact_id, payload)


def save_scanned_contact(
    form_data: dict[str, Any],
    category_inputs: list[str],
    material_names: list[str],
    front_image: ValidatedImage | None = None,
    back_image: ValidatedImage | None = None,
    scan_meta: dict[str, Any] | None = None,
    duplicate_action: str = "none",
    merge_contact_id: str | None = None,
) -> Supplier:
    """Upload card images and persist Supplier + children + OCRScan + VerifiedCorrection atomically."""
    uploaded_paths: list[str] = []
    meta = scan_meta or {}
    payload = _flat_to_payload(form_data, category_inputs=category_inputs, material_names=material_names)

    try:
        if duplicate_action == "merged" and merge_contact_id:
            try:
                target_uuid = uuid.UUID(merge_contact_id)
            except ValueError as exc:
                raise ContactServiceError("Invalid merge target supplier ID.") from exc
            supplier = get_supplier_by_id(target_uuid)
            if supplier is None:
                raise ContactServiceError("Target supplier for update was not found.")
            old_paths: list[str] = []
            if front_image and supplier.front_image_path:
                old_paths.append(supplier.front_image_path)
            if back_image and supplier.back_image_path:
                old_paths.append(supplier.back_image_path)

            if front_image is not None:
                front_path = StorageService.upload_card_image(
                    contact_id=str(supplier.id),
                    file_bytes=front_image.raw_bytes,
                    extension=front_image.extension,
                    mime_type=front_image.mime_type,
                    side="front",
                )
                uploaded_paths.append(front_path)
                payload["images"] = {"front_path": front_path, "back_path": supplier.back_image_path}
            if back_image is not None:
                back_path = StorageService.upload_card_image(
                    contact_id=str(supplier.id),
                    file_bytes=back_image.raw_bytes,
                    extension=back_image.extension,
                    mime_type=back_image.mime_type,
                    side="back",
                )
                uploaded_paths.append(back_path)
                payload.setdefault("images", {})["back_path"] = back_path

            supplier = update_supplier_from_payload(target_uuid, payload)
        else:
            temp_id = str(uuid.uuid4())
            front_path = None
            back_path = None
            if front_image is not None:
                front_path = StorageService.upload_card_image(
                    contact_id=temp_id,
                    file_bytes=front_image.raw_bytes,
                    extension=front_image.extension,
                    mime_type=front_image.mime_type,
                    side="front",
                )
                uploaded_paths.append(front_path)
            if back_image is not None:
                back_path = StorageService.upload_card_image(
                    contact_id=temp_id,
                    file_bytes=back_image.raw_bytes,
                    extension=back_image.extension,
                    mime_type=back_image.mime_type,
                    side="back",
                )
                uploaded_paths.append(back_path)

            payload["images"] = {"front_path": front_path, "back_path": back_path}
            payload["force_create"] = True
            payload["ocr"] = {
                "ocr_engine": meta.get("ocr_engine", "easyocr"),
                "raw_text_front": meta.get("raw_text_front"),
                "raw_text_back": meta.get("raw_text_back"),
                "extraction_json": meta.get("extracted_json"),
                "avg_confidence": meta.get("avg_confidence"),
            }
            old_paths = []
            supplier = create_supplier_from_payload(payload)

        extracted_fields = (
            meta.get("extracted_json") if isinstance(meta.get("extracted_json"), dict) else {}
        )
        if extracted_fields:
            latest_scan = supplier.scans[0] if supplier.scans else None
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
                f_meta = (
                    extracted_fields.get(fname)
                    if isinstance(extracted_fields.get(fname), dict)
                    else {}
                )
                orig_val = (f_meta.get("value") or "").strip()
                db.session.add(
                    VerifiedCorrection(
                        supplier_id=supplier.id,
                        ocr_scan_id=latest_scan.id if latest_scan else None,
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
            _delete_unreferenced_images(old_paths)

        return supplier
    except Exception as exc:
        db.session.rollback()
        if uploaded_paths:
            _delete_unreferenced_images(uploaded_paths)
        if isinstance(exc, ContactServiceError):
            raise
        logger.exception(
            "Atomic supplier save failed; rolled back DB and deleted %d file(s)",
            len(uploaded_paths),
        )
        raise ContactServiceError(
            "Could not save supplier. Please check storage/DB configuration."
        ) from exc


def build_filtered_contacts_query(
    q: str | None = None,
    category_id: str | None = None,
    material_id: str | None = None,
    city: str | None = None,
    state: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sort: str = "newest",
) -> Select[tuple[Supplier]]:
    """Build a fast SQLAlchemy Select across Supplier and all normalized child tables."""
    stmt = (
        select(Supplier)
        .options(
            selectinload(Supplier.contacts),
            selectinload(Supplier.phones),
            selectinload(Supplier.emails),
            selectinload(Supplier.materials),
            selectinload(Supplier.categories),
        )
        .where(Supplier.deleted_at.is_(None))
    )

    rank_expr = None
    if q and q.strip():
        raw_q = q.strip()
        lower_q = raw_q.lower()
        stem_q = lower_q[:-1] if lower_q.endswith("s") and len(lower_q) > 3 else lower_q
        term = f"%{raw_q}%"
        stem_term = f"%{stem_q}%"
        norm_digits = normalize_phone(raw_q) or re.sub(r"\D", "", raw_q)

        conditions = [
            Supplier.company_name.ilike(term),
            Supplier.company_type.ilike(term),
            Supplier.gstin.ilike(term),
            Supplier.website.ilike(term),
            Supplier.address_line.ilike(term),
            Supplier.city.ilike(term),
            Supplier.district.ilike(term),
            Supplier.state.ilike(term),
            Supplier.pincode.ilike(term),
            Supplier.main_category.ilike(stem_term),
            Supplier.equipment_supplied.ilike(stem_term),
            Supplier.contacts.any(
                or_(
                    SupplierContact.name.ilike(term),
                    SupplierContact.designation.ilike(term),
                )
            ),
            Supplier.emails.any(SupplierEmail.email.ilike(term)),
            Supplier.phones.any(SupplierPhone.raw_number.ilike(term)),
            Supplier.materials.any(
                or_(
                    SupplierMaterial.name.ilike(stem_term),
                    SupplierMaterial.category.ilike(stem_term),
                    SupplierMaterial.subcategory.ilike(stem_term),
                )
            ),
            Supplier.categories.any(Category.name.ilike(stem_term)),
        ]
        if norm_digits and len(norm_digits) >= 4:
            conditions.append(
                Supplier.phones.any(SupplierPhone.normalized_number.ilike(f"%{norm_digits}%"))
            )

        bind = db.session.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            conditions.append(
                Supplier.search_vector.op("@@")(func.plainto_tsquery("english", raw_q))
            )

        stmt = stmt.where(or_(*conditions))

        exact_cases = [
            (func.lower(func.coalesce(Supplier.company_name, "")) == lower_q, 0),
            (func.upper(func.coalesce(Supplier.gstin, "")) == raw_q.upper(), 0),
        ]
        if norm_digits:
            exact_cases.append(
                (Supplier.phones.any(SupplierPhone.normalized_number == norm_digits), 0)
            )
        rank_expr = case(*exact_cases, else_=1)

    if category_id and category_id.strip():
        clean_cat = category_id.strip()
        try:
            cat_uuid = uuid.UUID(clean_cat)
            stmt = stmt.where(Supplier.categories.any(Category.id == cat_uuid))
        except ValueError:
            stmt = stmt.where(
                or_(
                    Supplier.main_category.ilike(f"%{clean_cat}%"),
                    Supplier.categories.any(
                        or_(
                            Category.name.ilike(f"%{clean_cat}%"),
                            Category.slug == slugify_text(clean_cat),
                        )
                    ),
                    Supplier.materials.any(SupplierMaterial.category.ilike(f"%{clean_cat}%")),
                )
            )

    if material_id and material_id.strip():
        clean_mat = material_id.strip()
        try:
            mat_uuid = uuid.UUID(clean_mat)
            stmt = stmt.where(Supplier.materials.any(SupplierMaterial.material_id == mat_uuid))
        except ValueError:
            stmt = stmt.where(Supplier.materials.any(SupplierMaterial.name.ilike(f"%{clean_mat}%")))

    if city and city.strip():
        stmt = stmt.where(Supplier.city.ilike(f"%{city.strip()}%"))

    if state and state.strip():
        stmt = stmt.where(Supplier.state.ilike(f"%{state.strip()}%"))

    if date_from and date_from.strip():
        try:
            dt_from = datetime.strptime(date_from.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
            stmt = stmt.where(Supplier.created_at >= dt_from)
        except ValueError:
            pass

    if date_to and date_to.strip():
        try:
            dt_to = datetime.strptime(date_to.strip(), "%Y-%m-%d").replace(
                tzinfo=timezone.utc
            ) + timedelta(days=1)
            stmt = stmt.where(Supplier.created_at < dt_to)
        except ValueError:
            pass

    sort_map = {
        "newest": Supplier.created_at.desc(),
        "oldest": Supplier.created_at.asc(),
        "company_asc": func.coalesce(Supplier.company_name, "zzz").asc(),
        "name_asc": func.coalesce(Supplier.company_name, "zzz").asc(),
    }
    primary_order = sort_map.get(sort, Supplier.created_at.desc())
    if rank_expr is not None:
        stmt = stmt.order_by(rank_expr.asc(), primary_order)
    else:
        stmt = stmt.order_by(primary_order)
    return stmt
