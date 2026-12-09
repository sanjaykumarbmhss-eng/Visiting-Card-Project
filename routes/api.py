"""JSON REST API routes for suppliers and OCR scans."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from flask import Blueprint, current_app, jsonify, request
from flask_login import login_required

from database.db import db
from database.models import OCRScan
from services.contact_service import (
    ContactServiceError,
    DuplicateSupplierError,
    SupplierNotFoundError,
    SupplierValidationError,
    build_filtered_contacts_query,
    create_supplier_from_payload,
    delete_supplier,
    find_duplicates,
    get_supplier_by_id,
    update_supplier_from_payload,
)

logger = logging.getLogger(__name__)

api_bp = Blueprint("api", __name__, url_prefix="/api")


def _api_ok(data: Any, status: int = 200):
    return (
        jsonify(
            {
                "success": True,
                "data": data,
                "error": {"code": "", "message": "", "fields": {}},
            }
        ),
        status,
    )


def _api_err(
    code: str,
    message: str,
    status: int,
    fields: dict[str, str] | None = None,
    data: Any = None,
):
    return (
        jsonify(
            {
                "success": False,
                "data": data,
                "error": {
                    "code": code,
                    "message": message,
                    "fields": fields or {},
                },
            }
        ),
        status,
    )


def _scan_to_dict(scan: OCRScan) -> dict[str, Any]:
    return {
        "id": str(scan.id),
        "supplier_id": str(scan.supplier_id) if scan.supplier_id else None,
        "ocr_engine": scan.ocr_engine,
        "raw_text_front": scan.raw_text_front or "",
        "raw_text_back": scan.raw_text_back or "",
        "extraction_json": scan.extraction_json,
        "field_confidence": scan.field_confidence or {},
        "avg_confidence": scan.avg_confidence,
        "duplicate_action": scan.duplicate_action,
        "scanned_at": scan.scanned_at.isoformat() if scan.scanned_at else None,
    }


@api_bp.get("/suppliers")
@login_required
def list_suppliers():
    """Search, filter, sort, and paginate suppliers using the normalized schema."""
    page = max(1, request.args.get("page", 1, type=int))
    per_page = max(
        1,
        min(
            request.args.get(
                "per_page", current_app.config.get("CONTACTS_PER_PAGE", 25), type=int
            ),
            current_app.config.get("MAX_CONTACTS_PER_PAGE", 100),
        ),
    )
    stmt = build_filtered_contacts_query(
        q=request.args.get("q", "").strip(),
        category_id=(request.args.get("category") or request.args.get("category_id") or "").strip(),
        material_id=(request.args.get("material") or request.args.get("material_id") or "").strip(),
        city=request.args.get("city", "").strip(),
        state=request.args.get("state", "").strip(),
        date_from=request.args.get("date_from", "").strip(),
        date_to=request.args.get("date_to", "").strip(),
        sort=(request.args.get("sort", "newest") or "newest").strip(),
    )
    pagination = db.paginate(stmt, page=page, per_page=per_page, error_out=False)
    return _api_ok(
        {
            "items": [s.to_api_dict() for s in pagination.items],
            "total": pagination.total,
            "page": page,
            "per_page": per_page,
            "pages": pagination.pages,
        }
    )


@api_bp.post("/suppliers")
@login_required
def create_supplier():
    """Validate, check duplicates (409 unless force_create), and atomically save a supplier."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _api_err(
            code="INVALID_JSON",
            message="Request body must be valid JSON.",
            status=400,
        )

    try:
        supplier = create_supplier_from_payload(payload)
        return _api_ok({"supplier": supplier.to_api_dict()}, status=201)
    except SupplierValidationError as exc:
        return _api_err(
            code="VALIDATION_ERROR",
            message=exc.message,
            status=400,
            fields=exc.fields,
        )
    except DuplicateSupplierError as exc:
        return _api_err(
            code="DUPLICATE_SUPPLIER",
            message="Matching supplier(s) already exist. Confirm to save as new anyway.",
            status=409,
            data={"duplicates": exc.duplicates},
        )
    except ContactServiceError as exc:
        logger.exception("Save supplier failed in POST /api/suppliers")
        return _api_err(
            code="SAVE_FAILED",
            message=str(exc),
            status=500,
        )
    except Exception as exc:
        logger.exception("Unhandled error in POST /api/suppliers")
        return _api_err(
            code="INTERNAL_ERROR",
            message=f"Failed to save supplier: {exc}",
            status=500,
        )


@api_bp.get("/suppliers/<uuid:supplier_id>")
@login_required
def get_supplier(supplier_id: uuid.UUID):
    """Fetch a single supplier with all normalized child records and scan history."""
    supplier = get_supplier_by_id(supplier_id)
    if supplier is None:
        return _api_err(code="NOT_FOUND", message="Supplier not found.", status=404)
    return _api_ok({"supplier": supplier.to_api_dict()})


@api_bp.put("/suppliers/<uuid:supplier_id>")
@login_required
def update_supplier(supplier_id: uuid.UUID):
    """Update a supplier and replace all child rows inside one atomic transaction."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _api_err(
            code="INVALID_JSON",
            message="Request body must be valid JSON.",
            status=400,
        )

    try:
        supplier = update_supplier_from_payload(supplier_id, payload)
        return _api_ok({"supplier": supplier.to_api_dict()}, status=200)
    except SupplierNotFoundError:
        return _api_err(code="NOT_FOUND", message="Supplier not found.", status=404)
    except SupplierValidationError as exc:
        return _api_err(
            code="VALIDATION_ERROR",
            message=exc.message,
            status=400,
            fields=exc.fields,
        )
    except ContactServiceError as exc:
        logger.exception("Update supplier failed in PUT /api/suppliers/%s", supplier_id)
        return _api_err(code="UPDATE_FAILED", message=str(exc), status=500)
    except Exception as exc:
        logger.exception("Unhandled error in PUT /api/suppliers/%s", supplier_id)
        return _api_err(
            code="INTERNAL_ERROR",
            message=f"Failed to update supplier: {exc}",
            status=500,
        )


@api_bp.delete("/suppliers/<uuid:supplier_id>")
@login_required
def remove_supplier(supplier_id: uuid.UUID):
    """Delete a supplier (cascading child rows) and clean up unreferenced images."""
    try:
        deleted = delete_supplier(supplier_id)
        if not deleted:
            return _api_err(code="NOT_FOUND", message="Supplier not found.", status=404)
        return _api_ok({"deleted": True, "id": str(supplier_id)}, status=200)
    except Exception as exc:
        logger.exception("Unhandled error in DELETE /api/suppliers/%s", supplier_id)
        return _api_err(
            code="DELETE_FAILED",
            message=f"Failed to delete supplier: {exc}",
            status=500,
        )


@api_bp.post("/suppliers/check-duplicates")
@login_required
def api_check_duplicates():
    """Check for duplicate suppliers given either nested contract or flat fields."""
    payload = request.get_json(silent=True) or {}
    company = payload.get("company") if isinstance(payload.get("company"), dict) else {}
    phones = payload.get("phones") if isinstance(payload.get("phones"), list) else []
    emails = payload.get("emails") if isinstance(payload.get("emails"), list) else []

    phone_vals = [str(p.get("raw") or "") for p in phones if isinstance(p, dict)]
    if payload.get("primary_mobile"):
        phone_vals.append(str(payload["primary_mobile"]))
    if payload.get("secondary_mobile"):
        phone_vals.append(str(payload["secondary_mobile"]))

    email_vals = [str(e.get("email") or "") for e in emails if isinstance(e, dict)]
    if payload.get("email"):
        email_vals.append(str(payload["email"]))

    dups = find_duplicates(
        gstin=company.get("gstin") or payload.get("gst_number"),
        phones=phone_vals,
        emails=email_vals,
        company_name=company.get("name") or payload.get("company_name"),
    )
    return _api_ok({"duplicates": dups})


@api_bp.get("/scans")
@login_required
def list_scans():
    """Return recent OCR scan records."""
    limit = max(1, min(100, request.args.get("limit", 25, type=int)))
    supplier_id_raw = (request.args.get("supplier_id") or "").strip()

    query = db.session.query(OCRScan).order_by(OCRScan.scanned_at.desc())
    if supplier_id_raw:
        try:
            sup_uuid = uuid.UUID(supplier_id_raw)
        except ValueError:
            return _api_err(code="INVALID_ID", message="Invalid supplier_id.", status=400)
        query = query.filter(OCRScan.supplier_id == sup_uuid)

    scans = query.limit(limit).all()
    return _api_ok({"items": [_scan_to_dict(s) for s in scans]})


@api_bp.get("/scans/<uuid:scan_id>")
@login_required
def get_scan(scan_id: uuid.UUID):
    """Fetch a single OCR scan record."""
    scan = db.session.get(OCRScan, scan_id)
    if scan is None:
        return _api_err(code="NOT_FOUND", message="OCR scan not found.", status=404)
    return _api_ok({"scan": _scan_to_dict(scan)})
