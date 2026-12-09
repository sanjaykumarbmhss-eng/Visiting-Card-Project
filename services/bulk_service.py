"""Background bulk OCR processing queue and reprocessing service for 500-1,000+ cards."""

from __future__ import annotations

import logging
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from flask import Flask, current_app, has_app_context
from sqlalchemy import func

from database.db import db
from database.models import BulkJob, BulkJobItem, Supplier
from services.contact_service import find_duplicates, resolve_category_ids, save_scanned_contact
from services.image_service import ImageValidationError, validate_uploaded_image
from services.ocr_service import OCRExtractionError, merge_front_back, run_ocr_on_card_side
from services.storage_service import StorageService

logger = logging.getLogger(__name__)

_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="smartbiz-bulk")
_ACTIVE_JOB_LOCK = threading.Lock()
_ACTIVE_JOB_IDS: set[str] = set()


def ensure_bulk_tables() -> None:
    """Create bulk_jobs and bulk_job_items tables if they do not yet exist."""
    BulkJob.__table__.create(bind=db.engine, checkfirst=True)
    BulkJobItem.__table__.create(bind=db.engine, checkfirst=True)


def _bulk_storage_dir(job_id: str) -> Path:
    base = Path(current_app.instance_path) / "bulk_queue" / job_id
    base.mkdir(parents=True, exist_ok=True)
    return base


def _load_image_bytes(item: BulkJobItem) -> bytes:
    """Load bytes from local bulk queue path or StorageService."""
    if item.image_path and os.path.isfile(item.image_path):
        with open(item.image_path, "rb") as fh:
            return fh.read()
    sup_id = item.supplier_id or item.contact_id
    if sup_id:
        sup = db.session.get(Supplier, sup_id)
        if sup and sup.front_image_path:
            rel = (
                sup.front_image_path[len("local://") :]
                if sup.front_image_path.startswith("local://")
                else sup.front_image_path
            )
            local_path = os.path.join(current_app.instance_path, "uploads", rel)
            if os.path.isfile(local_path):
                with open(local_path, "rb") as fh:
                    return fh.read()
    raise FileNotFoundError(f"Card image file not found for bulk item {item.id}.")


def _process_job_worker(app: Flask, job_id_str: str) -> None:
    """Process all pending items in a BulkJob sequentially inside app context."""
    ctx = nullcontext() if has_app_context() else app.app_context()
    try:
        with ctx:
            ensure_bulk_tables()
            job_uuid = uuid.UUID(job_id_str)
            job = db.session.get(BulkJob, job_uuid)
            if job is None:
                return
            job.status = "running"
            db.session.commit()

            while True:
                item = (
                    db.session.query(BulkJobItem)
                    .filter(BulkJobItem.job_id == job_uuid, BulkJobItem.status == "pending")
                    .order_by(BulkJobItem.created_at.asc())
                    .first()
                )
                if item is None:
                    break

                item.status = "processing"
                item.attempts += 1
                item.error_message = None
                db.session.commit()

                try:
                    img_bytes = _load_image_bytes(item)
                    front_res = run_ocr_on_card_side(img_bytes, side="front")
                    merged = merge_front_back(front_res, None)
                    fields = merged.get("fields", {})
                    duplicates = find_duplicates(
                        primary_mobile=fields.get("primary_mobile", {}).get("value"),
                        secondary_mobile=fields.get("secondary_mobile", {}).get("value"),
                        email=fields.get("email", {}).get("value"),
                        gst_number=fields.get("gst_number", {}).get("value"),
                        company_name=fields.get("company_name", {}).get("value"),
                        exclude_supplier_id=item.supplier_id or item.contact_id,
                    )
                    item.extracted_json = merged
                    item.duplicates_json = duplicates
                    item.status = "needs_review"
                except (OCRExtractionError, ImageValidationError, FileNotFoundError) as exc:
                    db.session.rollback()
                    item = db.session.get(BulkJobItem, item.id)
                    if item:
                        item.status = "failed"
                        item.error_message = str(exc)
                except Exception as exc:
                    db.session.rollback()
                    logger.exception("Bulk OCR item %s failed", item.id)
                    item = db.session.get(BulkJobItem, item.id)
                    if item:
                        item.status = "failed"
                        item.error_message = f"OCR error: {exc}"

                _refresh_job_counts(job_uuid)
                db.session.commit()

            _refresh_job_counts(job_uuid)
            job = db.session.get(BulkJob, job_uuid)
            if job:
                job.status = "completed_with_errors" if job.failed_items > 0 else "completed"
                db.session.commit()
    finally:
        with _ACTIVE_JOB_LOCK:
            _ACTIVE_JOB_IDS.discard(job_id_str)


def _refresh_job_counts(job_uuid: uuid.UUID) -> None:
    job = db.session.get(BulkJob, job_uuid)
    if job is None:
        return
    counts = dict(
        db.session.query(BulkJobItem.status, func.count(BulkJobItem.id))
        .filter(BulkJobItem.job_id == job_uuid)
        .group_by(BulkJobItem.status)
        .all()
    )
    job.completed_items = counts.get("needs_review", 0) + counts.get("approved", 0)
    job.failed_items = counts.get("failed", 0)


def _submit_job_if_idle(app: Flask, job_id_str: str) -> bool:
    """Prevent duplicate concurrent execution of the same bulk job."""
    with _ACTIVE_JOB_LOCK:
        if job_id_str in _ACTIVE_JOB_IDS:
            return False
        _ACTIVE_JOB_IDS.add(job_id_str)
    _EXECUTOR.submit(_process_job_worker, app, job_id_str)
    return True


def enqueue_bulk_uploads(
    app: Flask, files_with_names: list[tuple[str, bytes, str | None]]
) -> dict[str, Any]:
    """Validate & persist uploaded card images to disk and enqueue a background BulkJob."""
    ensure_bulk_tables()
    job = BulkJob(job_type="upload", status="pending", total_items=0)
    db.session.add(job)
    db.session.flush()

    job_dir = _bulk_storage_dir(str(job.id))
    rejected: list[dict[str, str]] = []
    created_count = 0

    for idx, (filename, raw_bytes, mime_type) in enumerate(files_with_names):
        try:
            validated = validate_uploaded_image(raw_bytes, claimed_mime=mime_type)
        except ImageValidationError as exc:
            rejected.append({"filename": filename or f"card_{idx + 1}", "error": str(exc)})
            continue

        item_id = uuid.uuid4()
        dest_path = job_dir / f"{item_id}.{validated.extension}"
        dest_path.write_bytes(validated.raw_bytes)
        db.session.add(
            BulkJobItem(
                id=item_id,
                job_id=job.id,
                filename=filename or f"card_{idx + 1}.{validated.extension}",
                image_path=str(dest_path),
                status="pending",
            )
        )
        created_count += 1

    job.total_items = created_count
    if created_count == 0:
        job.status = "completed_with_errors" if rejected else "completed"
    db.session.commit()

    if created_count > 0:
        _submit_job_if_idle(app, str(job.id))

    return {"job_id": str(job.id), "enqueued": created_count, "rejected": rejected}


def enqueue_reprocess_existing(app: Flask) -> dict[str, Any]:
    """Enqueue stored front CardImages for non-destructive bulk OCR reprocessing."""
    ensure_bulk_tables()
    suppliers = (
        db.session.query(Supplier)
        .filter(Supplier.front_image_path.isnot(None), Supplier.deleted_at.is_(None))
        .all()
    )
    job = BulkJob(job_type="reprocess", status="pending", total_items=len(suppliers))
    db.session.add(job)
    db.session.flush()

    for sup in suppliers:
        raw_path = sup.front_image_path or ""
        rel = raw_path[len("local://") :] if raw_path.startswith("local://") else raw_path
        local_path = os.path.join(current_app.instance_path, "uploads", rel)
        db.session.add(
            BulkJobItem(
                job_id=job.id,
                supplier_id=sup.id,
                contact_id=sup.id,
                filename=sup.company_name or f"Supplier {str(sup.id)[:8]}",
                image_path=local_path if os.path.isfile(local_path) else None,
                status="pending",
            )
        )

    if not suppliers:
        job.status = "completed"
    db.session.commit()

    if suppliers:
        _submit_job_if_idle(app, str(job.id))

    return {"job_id": str(job.id), "enqueued": len(suppliers)}


def retry_failed_items(app: Flask, job_id_str: str) -> dict[str, Any]:
    """Reset failed items in a BulkJob to pending and resume processing without duplicates."""
    ensure_bulk_tables()
    job_uuid = uuid.UUID(job_id_str)
    job = db.session.get(BulkJob, job_uuid)
    if job is None:
        return {"error": "Bulk job not found."}

    failed_items = (
        db.session.query(BulkJobItem)
        .filter(BulkJobItem.job_id == job_uuid, BulkJobItem.status == "failed")
        .all()
    )
    for item in failed_items:
        item.status = "pending"
        item.error_message = None

    if failed_items:
        job.status = "pending"
        _refresh_job_counts(job_uuid)
        db.session.commit()
        started = _submit_job_if_idle(app, job_id_str)
    else:
        started = False

    return {"job_id": job_id_str, "retried": len(failed_items), "started": started}


def list_jobs(limit: int = 20) -> list[dict[str, Any]]:
    """Return recent BulkJob summaries."""
    ensure_bulk_tables()
    jobs = (
        db.session.query(BulkJob)
        .order_by(BulkJob.created_at.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id": str(j.id),
            "job_type": j.job_type,
            "status": j.status,
            "total_items": j.total_items,
            "completed_items": j.completed_items,
            "failed_items": j.failed_items,
            "created_at": j.created_at.isoformat() if j.created_at else "",
        }
        for j in jobs
    ]


def get_job_status(job_id_str: str) -> dict[str, Any] | None:
    """Return detailed progress and items for a BulkJob."""
    ensure_bulk_tables()
    try:
        job_uuid = uuid.UUID(job_id_str)
    except ValueError:
        return None
    job = db.session.get(BulkJob, job_uuid)
    if job is None:
        return None

    items = (
        db.session.query(BulkJobItem)
        .filter(BulkJobItem.job_id == job_uuid)
        .order_by(BulkJobItem.created_at.asc())
        .all()
    )
    return {
        "id": str(job.id),
        "job_type": job.job_type,
        "status": job.status,
        "total_items": job.total_items,
        "completed_items": job.completed_items,
        "failed_items": job.failed_items,
        "items": [
            {
                "id": str(it.id),
                "contact_id": str(it.contact_id) if it.contact_id else None,
                "filename": it.filename,
                "status": it.status,
                "attempts": it.attempts,
                "error_message": it.error_message,
                "structured": (it.extracted_json or {}).get("structured", {}),
                "fields": (it.extracted_json or {}).get("fields", {}),
                "avg_confidence": (it.extracted_json or {}).get("avg_confidence", 0.0),
                "duplicates": it.duplicates_json or [],
            }
            for it in items
        ],
    }


def approve_bulk_item(item_id_str: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Explicitly confirm and save a reviewed BulkJobItem into Contact."""
    ensure_bulk_tables()
    item_uuid = uuid.UUID(item_id_str)
    item = db.session.get(BulkJobItem, item_uuid)
    if item is None:
        raise ValueError("Bulk item not found.")

    extracted = item.extracted_json or {}
    fields = extracted.get("fields", {})
    ov = overrides or {}

    def _val(key: str) -> str:
        if key in ov:
            return str(ov[key] or "").strip()
        return str((fields.get(key) or {}).get("value") or "").strip()

    form_data = {
        "company_name": _val("company_name"),
        "primary_contact_person": _val("primary_contact_person"),
        "designation": _val("designation"),
        "primary_mobile": _val("primary_mobile"),
        "secondary_contact_person": _val("secondary_contact_person"),
        "secondary_mobile": _val("secondary_mobile"),
        "landline": _val("landline"),
        "gst_number": _val("gst_number"),
        "email": _val("email"),
        "website": _val("website"),
        "full_address": _val("full_address"),
        "city": _val("city"),
        "district": _val("district"),
        "state": _val("state"),
        "pin_code": _val("pin_code"),
        "equipment_supplied": _val("equipment_supplied"),
        "notes": _val("notes"),
    }

    cat_slug = (fields.get("business_category") or {}).get("value")
    cat_ids = [str(c.id) for c in resolve_category_ids([cat_slug] if cat_slug else [])]
    materials = extracted.get("suggested_materials", [])

    front_validated = None
    target_sup_id = item.supplier_id or item.contact_id
    if target_sup_id is None:
        raw_bytes = _load_image_bytes(item)
        front_validated = validate_uploaded_image(raw_bytes)

    dup_action = "merged" if target_sup_id else str(ov.get("duplicate_action", "none"))
    merge_id = str(target_sup_id) if target_sup_id else (ov.get("merge_contact_id") or None)

    contact = save_scanned_contact(
        form_data=form_data,
        category_inputs=cat_ids,
        material_names=materials,
        front_image=front_validated,
        back_image=None,
        scan_meta={
            "ocr_engine": extracted.get("engine", "rapidocr"),
            "raw_text_front": (extracted.get("raw_text") or {}).get("front", ""),
            "raw_text_back": "",
            "extracted_json": fields,
            "avg_confidence": extracted.get("avg_confidence"),
        },
        duplicate_action=dup_action,
        merge_contact_id=merge_id,
    )

    try:
        item.status = "approved"
        item.supplier_id = contact.id
        item.contact_id = contact.id
        _refresh_job_counts(item.job_id)
        db.session.commit()
    except Exception:
        db.session.rollback()
        logger.exception("Failed marking bulk item %s approved", item.id)
        raise
    return {"status": "approved", "contact_id": str(contact.id), "item_id": str(item.id)}
