"""Scanner routes: bulk capture UI, OCR extraction with manual fallback, and atomic save."""

from __future__ import annotations

import json
import logging
from typing import Any

from flask import Blueprint, current_app, jsonify, render_template, request, url_for
from flask_login import login_required

from database.db import limiter
from services.bulk_service import (
    approve_bulk_item,
    enqueue_bulk_uploads,
    enqueue_reprocess_existing,
    get_job_status,
    list_jobs,
    retry_failed_items,
)
from services.contact_service import (
    ContactServiceError,
    find_duplicates,
    get_all_categories,
    get_all_materials,
    get_today_scan_count,
    resolve_category_ids,
    save_scanned_contact,
)
from services.image_service import ImageValidationError, validate_uploaded_image
from services.ocr_service import (
    OCRExtractionError,
    merge_front_back,
    parse_raw_text,
    run_ocr_on_card_side,
)

logger = logging.getLogger(__name__)

scanner_bp = Blueprint("scanner", __name__, url_prefix="/scanner")


@scanner_bp.get("/")
@login_required
def index():
    """Render the responsive visiting card scanner + bulk review workspace."""
    categories = get_all_categories()
    materials = get_all_materials()
    confidence_threshold = current_app.config.get("OCR_CONFIDENCE_THRESHOLD", 0.60)
    today_scans_count = get_today_scan_count()
    return render_template(
        "scanner.html",
        categories=categories,
        materials=materials,
        confidence_threshold=confidence_threshold,
        today_scans_count=today_scans_count,
    )


@scanner_bp.post("/extract")
@login_required
@limiter.limit("30 per minute")
def extract():
    """Run OCR on uploaded front (and optional back) card images; fall back to manual form on OCR error."""
    front_file = request.files.get("front_image")
    back_file = request.files.get("back_image")

    if not front_file or not front_file.filename:
        return jsonify({"error": "Front visiting card image is required."}), 400

    try:
        front_bytes = front_file.read()
        validate_uploaded_image(front_bytes, claimed_mime=front_file.mimetype)

        back_bytes: bytes | None = None
        if back_file and back_file.filename:
            back_bytes = back_file.read()
            validate_uploaded_image(back_bytes, claimed_mime=back_file.mimetype)
    except ImageValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        include_debug = bool(current_app.debug)
        front_result = run_ocr_on_card_side(front_bytes, side="front", include_debug=include_debug)
        back_result = (
            run_ocr_on_card_side(back_bytes, side="back", include_debug=include_debug)
            if back_bytes
            else None
        )
        merged = merge_front_back(front_result, back_result)
    except OCRExtractionError as exc:
        logger.warning("OCR returned no readable text; falling back to manual entry: %s", exc)
        return jsonify(
            {
                "ocr_failed": True,
                "extraction_status": "ocr_failed",
                "status_message": str(exc),
                "warning": str(exc),
                "fields": {},
                "suggested_materials": [],
                "category_ids": [],
                "raw_text": {"front": "", "back": ""},
                "avg_confidence": 0.0,
                "engine": "manual",
                "duplicates": [],
                "confidence_threshold": current_app.config.get("OCR_CONFIDENCE_THRESHOLD", 0.60),
            }
        )
    except Exception:
        logger.exception("OCR engine failure; falling back to manual entry form")
        return jsonify(
            {
                "ocr_failed": True,
                "extraction_status": "ocr_failed",
                "status_message": "OCR extraction failed. Please enter the supplier details manually below.",
                "warning": "OCR extraction failed. Please enter the supplier details manually below.",
                "fields": {},
                "suggested_materials": [],
                "category_ids": [],
                "raw_text": {"front": "", "back": ""},
                "avg_confidence": 0.0,
                "engine": "manual",
                "duplicates": [],
                "confidence_threshold": current_app.config.get("OCR_CONFIDENCE_THRESHOLD", 0.60),
            }
        )

    fields = merged["fields"]
    cat_slug = fields.get("business_category", {}).get("value")
    btype = (fields.get("business_type", {}).get("value") or "").lower()
    if (not cat_slug or cat_slug == "other") and "wholesale" in btype:
        cat_slug = "trading-wholesale"
    resolved_cats = resolve_category_ids([cat_slug] if cat_slug else [])

    populated_core = sum(
        1
        for k, v in fields.items()
        if k not in ("business_category", "equipment_supplied") and (v.get("value") or "").strip()
    )
    if populated_core >= 3:
        extraction_status = "success"
        status_message = "Card details extracted automatically. Please review and confirm before saving."
    else:
        extraction_status = "partial"
        status_message = (
            "Text was extracted from the card, but some fields could not be identified automatically. "
            "Please review and complete any missing fields."
        )

    duplicates = find_duplicates(
        primary_mobile=fields.get("primary_mobile", {}).get("value"),
        secondary_mobile=fields.get("secondary_mobile", {}).get("value"),
        email=fields.get("email", {}).get("value"),
        gst_number=fields.get("gst_number", {}).get("value"),
        company_name=fields.get("company_name", {}).get("value"),
    )

    response_payload: dict[str, Any] = {
        "ocr_failed": False,
        "extraction_status": extraction_status,
        "status_message": status_message,
        "structured": merged.get("structured", {}),
        "fields": fields,
        "conflicts": merged.get("conflicts", {}),
        "additional_phones": merged.get("additional_phones", []),
        "suggested_materials": merged.get("suggested_materials", []),
        "category_ids": [str(c.id) for c in resolved_cats],
        "raw_text": merged["raw_text"],
        "avg_confidence": merged["avg_confidence"],
        "engine": merged["engine"],
        "duplicates": duplicates,
        "confidence_threshold": current_app.config.get("OCR_CONFIDENCE_THRESHOLD", 0.60),
    }
    if current_app.debug:
        response_payload["debug"] = {
            "ocr_lines": merged.get("ocr_lines", {}),
            "pass_comparison": merged.get("pass_comparison", {}),
            "debug_images": merged.get("debug_images", {}),
            "fields": fields,
            "structured": merged.get("structured", {}),
        }
    return jsonify(response_payload)


@scanner_bp.post("/parse-text")
@login_required
def parse_text():
    """Parse raw OCR text into structured supplier fields (useful for re-parsing or testing)."""
    payload: dict[str, Any] = request.get_json(silent=True) or {}
    front_text = str(payload.get("raw_text_front") or "")
    back_text = str(payload.get("raw_text_back") or "")
    if not front_text.strip() and not back_text.strip():
        return jsonify({"error": "No OCR text provided."}), 400

    merged = parse_raw_text(front_text, back_text)
    fields = merged["fields"]
    cat_slug = fields.get("business_category", {}).get("value")
    btype = (fields.get("business_type", {}).get("value") or "").lower()
    if (not cat_slug or cat_slug == "other") and "wholesale" in btype:
        cat_slug = "trading-wholesale"
    resolved_cats = resolve_category_ids([cat_slug] if cat_slug else [])
    duplicates = find_duplicates(
        primary_mobile=fields.get("primary_mobile", {}).get("value"),
        secondary_mobile=fields.get("secondary_mobile", {}).get("value"),
        email=fields.get("email", {}).get("value"),
        gst_number=fields.get("gst_number", {}).get("value"),
        company_name=fields.get("company_name", {}).get("value"),
    )
    return jsonify(
        {
            "ocr_failed": False,
            "extraction_status": "success",
            "status_message": "Parsed structured fields from OCR text.",
            "fields": fields,
            "suggested_materials": merged.get("suggested_materials", []),
            "category_ids": [str(c.id) for c in resolved_cats],
            "raw_text": merged["raw_text"],
            "avg_confidence": merged["avg_confidence"],
            "engine": "parser",
            "duplicates": duplicates,
            "confidence_threshold": current_app.config.get("OCR_CONFIDENCE_THRESHOLD", 0.60),
        }
    )


@scanner_bp.post("/check-duplicates")
@login_required
def check_duplicates():
    """Re-check duplicates when the admin edits fields on the review screen."""
    payload: dict[str, Any] = request.get_json(silent=True) or {}
    duplicates = find_duplicates(
        primary_mobile=payload.get("primary_mobile"),
        secondary_mobile=payload.get("secondary_mobile"),
        email=payload.get("email"),
        gst_number=payload.get("gst_number"),
        company_name=payload.get("company_name"),
    )
    return jsonify({"duplicates": duplicates})


@scanner_bp.post("/confirm")
@login_required
@limiter.limit("60 per minute")
def confirm():
    """Persist reviewed supplier, categories, materials, images, and scan history atomically."""
    front_file = request.files.get("front_image")
    back_file = request.files.get("back_image")

    if not front_file or not front_file.filename:
        return jsonify({"error": "Front card image is required to save."}), 400

    try:
        front_validated = validate_uploaded_image(
            front_file.read(), claimed_mime=front_file.mimetype
        )
        back_validated = None
        if back_file and back_file.filename:
            back_validated = validate_uploaded_image(
                back_file.read(), claimed_mime=back_file.mimetype
            )
    except ImageValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    form_data = {
        "company_name": request.form.get("company_name", ""),
        "primary_contact_person": request.form.get("primary_contact_person", ""),
        "designation": request.form.get("designation", ""),
        "primary_mobile": request.form.get("primary_mobile", ""),
        "secondary_contact_person": request.form.get("secondary_contact_person", ""),
        "secondary_mobile": request.form.get("secondary_mobile", ""),
        "landline": request.form.get("landline", ""),
        "gst_number": request.form.get("gst_number", ""),
        "email": request.form.get("email", ""),
        "website": request.form.get("website", ""),
        "full_address": request.form.get("full_address", ""),
        "city": request.form.get("city", ""),
        "district": request.form.get("district", ""),
        "state": request.form.get("state", ""),
        "pin_code": request.form.get("pin_code", ""),
        "equipment_supplied": request.form.get("equipment_supplied", ""),
        "notes": request.form.get("notes", ""),
    }

    if not any(
        form_data[k].strip()
        for k in ("company_name", "primary_contact_person", "primary_mobile", "email")
    ):
        return (
            jsonify(
                {
                    "error": "Please enter at least a company name, contact person, mobile, or email."
                }
            ),
            400,
        )

    category_inputs = request.form.getlist("category_ids")

    raw_materials = request.form.get("materials_json", "[]")
    try:
        parsed_mats = json.loads(raw_materials)
        material_names = [str(m).strip() for m in parsed_mats if str(m).strip()]
    except ValueError:
        material_names = [m.strip() for m in raw_materials.split(",") if m.strip()]

    duplicate_action = request.form.get("duplicate_action", "none")
    if duplicate_action not in ("none", "saved_anyway", "merged"):
        duplicate_action = "none"
    merge_contact_id = request.form.get("merge_contact_id") or None

    extracted_raw = request.form.get("extracted_json")
    try:
        extracted_json = json.loads(extracted_raw) if extracted_raw else None
    except ValueError:
        extracted_json = None

    try:
        avg_conf = float(request.form.get("avg_confidence") or 0.0)
    except ValueError:
        avg_conf = None

    scan_meta = {
        "ocr_engine": request.form.get("ocr_engine", "easyocr"),
        "raw_text_front": request.form.get("raw_text_front", ""),
        "raw_text_back": request.form.get("raw_text_back", ""),
        "extracted_json": extracted_json,
        "avg_confidence": avg_conf,
    }

    try:
        contact = save_scanned_contact(
            form_data=form_data,
            category_inputs=category_inputs,
            material_names=material_names,
            front_image=front_validated,
            back_image=back_validated,
            scan_meta=scan_meta,
            duplicate_action=duplicate_action,
            merge_contact_id=merge_contact_id,
        )
    except ContactServiceError as exc:
        return jsonify({"error": str(exc)}), 400

    return (
        jsonify(
            {
                "status": "ok",
                "contact_id": str(contact.id),
                "today_scans_count": get_today_scan_count(),
                "redirect_url": url_for("contacts.detail", contact_id=str(contact.id)),
            }
        ),
        201,
    )


@scanner_bp.get("/bulk")
@login_required
def bulk_dashboard():
    """Render the bulk OCR queue & reprocessing review dashboard."""
    jobs = list_jobs(limit=25)
    return render_template("bulk_scanner.html", jobs=jobs)


@scanner_bp.post("/bulk/enqueue")
@login_required
def bulk_enqueue():
    """Enqueue multiple visiting card images for background OCR without blocking."""
    uploaded_files = request.files.getlist("card_images")
    if not uploaded_files:
        return jsonify({"error": "Please select one or more visiting card images."}), 400

    payload = [
        (f.filename or f"card_{idx + 1}.jpg", f.read(), f.mimetype)
        for idx, f in enumerate(uploaded_files)
        if f and f.filename
    ]
    if not payload:
        return jsonify({"error": "No valid image files provided."}), 400

    app_obj = current_app._get_current_object()
    result = enqueue_bulk_uploads(app_obj, payload)
    return jsonify(result), 202


@scanner_bp.post("/bulk/reprocess")
@login_required
def bulk_reprocess():
    """Enqueue stored original card images for non-destructive bulk OCR reprocessing."""
    app_obj = current_app._get_current_object()
    result = enqueue_reprocess_existing(app_obj)
    return jsonify(result), 202


@scanner_bp.get("/bulk/status/<job_id>")
@login_required
def bulk_status(job_id: str):
    """Return progress and extracted items for a bulk OCR job."""
    status = get_job_status(job_id)
    if status is None:
        return jsonify({"error": "Bulk job not found."}), 404
    return jsonify(status)


@scanner_bp.post("/bulk/retry/<job_id>")
@login_required
def bulk_retry(job_id: str):
    """Retry only failed items inside a bulk OCR job."""
    app_obj = current_app._get_current_object()
    result = retry_failed_items(app_obj, job_id)
    if "error" in result:
        return jsonify(result), 404
    return jsonify(result), 202


@scanner_bp.post("/bulk/approve/<item_id>")
@login_required
def bulk_approve(item_id: str):
    """Explicitly approve and save a reviewed bulk OCR item."""
    overrides: dict[str, Any] = request.get_json(silent=True) or {}
    try:
        result = approve_bulk_item(item_id, overrides=overrides)
        return jsonify(result), 200
    except (ValueError, ContactServiceError) as exc:
        return jsonify({"error": str(exc)}), 400
