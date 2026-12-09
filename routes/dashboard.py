"""Dashboard routes: KPIs, global search, category chart, recent scans, and materials quick search."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import uuid
from typing import Any

from flask import Blueprint, jsonify, redirect, render_template, request, url_for
from flask_login import login_required
from sqlalchemy import func
from sqlalchemy.orm import selectinload

from database.db import db
from database.models import (
    Category,
    Material,
    OCRScan,
    Supplier,
    SupplierMaterial,
    supplier_categories,
)
from services.contact_service import (
    compute_supplier_donut_counts,
    get_all_categories,
    get_all_materials,
    get_today_scan_count,
)

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.get("/")
@login_required
def landing():
    """Redirect authenticated admin directly to dashboard."""
    return redirect(url_for("dashboard.index"))


@dashboard_bp.get("/dashboard")
@login_required
def index():
    """Render supplier KPIs, global search, category chart, recent scans, and materials quick search."""
    base_contacts = db.session.query(Supplier).filter(Supplier.deleted_at.is_(None))

    total_contacts = base_contacts.count()
    total_companies = (
        db.session.query(func.count(func.distinct(func.lower(Supplier.company_name))))
        .filter(
            Supplier.deleted_at.is_(None),
            Supplier.company_name.isnot(None),
            Supplier.company_name != "",
        )
        .scalar()
        or 0
    )
    total_scans = db.session.query(func.count(OCRScan.id)).scalar() or 0
    total_categories = db.session.query(func.count(Category.id)).scalar() or 0

    recent_contacts = (
        base_contacts.options(
            selectinload(Supplier.contacts),
            selectinload(Supplier.phones),
            selectinload(Supplier.emails),
            selectinload(Supplier.categories),
            selectinload(Supplier.materials),
        )
        .order_by(Supplier.created_at.desc())
        .limit(8)
        .all()
    )

    cat_rows = (
        db.session.query(
            Category.name.label("cat_name"),
            func.count(supplier_categories.c.supplier_id).label("cat_count"),
        )
        .join(supplier_categories, Category.id == supplier_categories.c.category_id)
        .join(
            Supplier,
            (Supplier.id == supplier_categories.c.supplier_id) & (Supplier.deleted_at.is_(None)),
        )
        .group_by(Category.name)
        .order_by(func.count(supplier_categories.c.supplier_id).desc())
        .limit(10)
        .all()
    )

    chart_labels = [row.cat_name for row in cat_rows]
    chart_values = [int(row.cat_count) for row in cat_rows]

    kpis = {
        "total_cards_scanned": max(total_scans, total_contacts),
        "total_companies": int(total_companies),
        "total_contacts": total_contacts,
        "total_categories": int(total_categories),
    }

    all_active_contacts = (
        base_contacts.options(selectinload(Supplier.categories), selectinload(Supplier.materials))
        .all()
    )
    donut_data = compute_supplier_donut_counts(all_active_contacts)

    categories = get_all_categories()
    materials = get_all_materials()

    return render_template(
        "dashboard.html",
        kpis=kpis,
        recent_contacts=recent_contacts,
        chart_labels=chart_labels,
        chart_values=chart_values,
        donut_data=donut_data,
        categories=categories,
        materials=materials,
    )


def _resolve_date_range(
    range_name: str, raw_from: str | None, raw_to: str | None
) -> tuple[datetime | None, datetime | None, datetime | None, datetime | None]:
    """Parse range=day|week|month|year|all|custom into (start_dt, end_dt, prev_start, prev_end)."""
    now = datetime.now(timezone.utc)
    r = (range_name or "all").strip().lower()
    if r == "all":
        return None, None, None, None
    if r == "day":
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        end = now
        prev_start = start - timedelta(days=1)
        return start, end, prev_start, start
    if r == "week":
        start = now - timedelta(days=7)
        return start, now, start - timedelta(days=7), start
    if r == "month":
        start = now - timedelta(days=30)
        return start, now, start - timedelta(days=30), start
    if r == "year":
        start = now - timedelta(days=365)
        return start, now, start - timedelta(days=365), start
    if r == "custom" and raw_from and raw_to:
        try:
            start = datetime.strptime(raw_from.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
            end = datetime.strptime(raw_to.strip(), "%Y-%m-%d").replace(
                hour=23, minute=59, second=59, tzinfo=timezone.utc
            )
            span = max(timedelta(days=1), end - start)
            return start, end, start - span, start
        except ValueError:
            return None, None, None, None
    return None, None, None, None


@dashboard_bp.get("/api/analytics/summary")
@login_required
def api_analytics_summary():
    """Return DB-aggregated KPI summary with previous-period comparison and lastUpdated."""
    range_name = request.args.get("range", "all")
    start_dt, end_dt, prev_start, prev_end = _resolve_date_range(
        range_name, request.args.get("from"), request.args.get("to")
    )
    company_id_raw = (request.args.get("companyId") or "").strip()
    company_uuid = None
    if company_id_raw:
        try:
            company_uuid = uuid.UUID(company_id_raw)
        except ValueError:
            company_uuid = None

    contact_q = db.session.query(Supplier).filter(Supplier.deleted_at.is_(None))
    scan_q = db.session.query(OCRScan)
    if company_uuid:
        contact_q = contact_q.filter(Supplier.id == company_uuid)
        scan_q = scan_q.filter(OCRScan.supplier_id == company_uuid)
    if start_dt and end_dt:
        contact_q = contact_q.filter(Supplier.created_at >= start_dt, Supplier.created_at <= end_dt)
        scan_q = scan_q.filter(OCRScan.scanned_at >= start_dt, OCRScan.scanned_at <= end_dt)

    total_contacts = contact_q.count()
    total_scans = scan_q.count()

    comp_q = db.session.query(func.count(func.distinct(func.lower(Supplier.company_name)))).filter(
        Supplier.deleted_at.is_(None),
        Supplier.company_name.isnot(None),
        Supplier.company_name != "",
    )
    if company_uuid:
        comp_q = comp_q.filter(Supplier.id == company_uuid)
    if start_dt and end_dt:
        comp_q = comp_q.filter(Supplier.created_at >= start_dt, Supplier.created_at <= end_dt)
    total_companies = int(comp_q.scalar() or 0)

    total_categories = int(db.session.query(func.count(Category.id)).scalar() or 0)
    total_materials = int(db.session.query(func.count(Material.id)).scalar() or 0)

    prev_contacts = 0
    if prev_start and prev_end:
        prev_q = db.session.query(func.count(Supplier.id)).filter(
            Supplier.deleted_at.is_(None),
            Supplier.created_at >= prev_start,
            Supplier.created_at < prev_end,
        )
        prev_contacts = int(prev_q.scalar() or 0)

    return jsonify(
        {
            "range": range_name,
            "kpis": {
                "total_cards_scanned": max(total_scans, total_contacts),
                "total_companies": total_companies,
                "total_contacts": total_contacts,
                "total_categories": total_categories,
                "total_materials": total_materials,
                "today_scans": get_today_scan_count(),
            },
            "previous_period": {"total_contacts": prev_contacts},
            "lastUpdated": datetime.now(timezone.utc).isoformat(),
        }
    )


def _build_scan_activity_series(range_name: str, start_dt: datetime | None, end_dt: datetime | None) -> dict[str, Any]:
    """Build deduplicated Card Scanning Activity series (Daily/Weekly/Monthly/Yearly) from DB."""
    now = datetime.now(timezone.utc)
    r = (range_name or "month").strip().lower()

    scans = db.session.query(OCRScan).order_by(OCRScan.scanned_at.asc()).all()
    seen_supplier_ids = {s.supplier_id for s in scans if s.supplier_id}
    extra_contacts = (
        db.session.query(Supplier)
        .filter(
            Supplier.deleted_at.is_(None),
            ~Supplier.id.in_(seen_supplier_ids) if seen_supplier_ids else True,
        )
        .order_by(Supplier.created_at.asc())
        .all()
    )

    events: list[datetime] = []
    for s in scans:
        if s.scanned_at:
            dt = s.scanned_at if s.scanned_at.tzinfo else s.scanned_at.replace(tzinfo=timezone.utc)
            events.append(dt)
    for c in extra_contacts:
        if c.created_at:
            dt = c.created_at if c.created_at.tzinfo else c.created_at.replace(tzinfo=timezone.utc)
            events.append(dt)

    if start_dt and end_dt:
        filtered = [dt for dt in events if start_dt <= dt <= end_dt]
    elif r == "day":
        cutoff = now - timedelta(days=13)
        filtered = [dt for dt in events if dt >= cutoff.replace(hour=0, minute=0, second=0, microsecond=0)]
    elif r == "week":
        cutoff = now - timedelta(weeks=11)
        filtered = [dt for dt in events if dt >= cutoff]
    elif r == "month":
        cutoff = now - timedelta(days=365)
        filtered = [dt for dt in events if dt >= cutoff]
    else:
        filtered = events

    buckets: dict[str, int] = {}
    if r == "day":
        for i in range(13, -1, -1):
            d = (now - timedelta(days=i)).strftime("%d %b")
            buckets[d] = 0
        for dt in filtered:
            lbl = dt.strftime("%d %b")
            if lbl in buckets:
                buckets[lbl] += 1
    elif r == "week":
        for i in range(7, -1, -1):
            w_dt = now - timedelta(weeks=i)
            iso_y, iso_w, _ = w_dt.isocalendar()
            buckets[f"W{iso_w:02d} '{str(iso_y)[-2:]}"] = 0
        for dt in filtered:
            iso_y, iso_w, _ = dt.isocalendar()
            lbl = f"W{iso_w:02d} '{str(iso_y)[-2:]}"
            if lbl in buckets:
                buckets[lbl] += 1
    elif r == "month":
        for i in range(11, -1, -1):
            m_dt = (now.replace(day=1) - timedelta(days=i * 28)).replace(day=1)
            # Ensure exact month stepping
            total_m = (now.year * 12 + (now.month - 1)) - i
            yr, mo = divmod(total_m, 12)
            lbl = datetime(yr, mo + 1, 1).strftime("%b %y")
            buckets[lbl] = 0
        for dt in filtered:
            lbl = dt.strftime("%b %y")
            if lbl in buckets:
                buckets[lbl] += 1
    elif r == "year":
        for dt in filtered:
            lbl = dt.strftime("%Y")
            buckets[lbl] = buckets.get(lbl, 0) + 1
    else:
        for dt in filtered:
            lbl = dt.strftime("%d %b %y")
            buckets[lbl] = buckets.get(lbl, 0) + 1

    vals = list(buckets.values())
    return {
        "labels": list(buckets.keys()),
        "values": vals,
        "total_in_period": sum(vals),
        "range": r,
    }


@dashboard_bp.get("/api/analytics/charts")
@login_required
def api_analytics_charts():
    """Return real DB-aggregated chart datasets for SmartBiz supplier & card analytics."""
    range_name = request.args.get("range", "all")
    activity_range = request.args.get("activity_range", range_name if range_name != "all" else "month")
    start_dt, end_dt, _, _ = _resolve_date_range(
        range_name, request.args.get("from"), request.args.get("to")
    )

    contacts_q = (
        db.session.query(Supplier)
        .options(selectinload(Supplier.categories), selectinload(Supplier.materials))
        .filter(Supplier.deleted_at.is_(None))
    )
    if start_dt and end_dt:
        contacts_q = contacts_q.filter(Supplier.created_at >= start_dt, Supplier.created_at <= end_dt)
    contacts = contacts_q.order_by(Supplier.created_at.asc()).all()

    donut_6 = compute_supplier_donut_counts(contacts)
    act_start, act_end, _, _ = (start_dt, end_dt, None, None) if range_name == "custom" else (None, None, None, None)
    scans_activity = _build_scan_activity_series(activity_range, act_start, act_end)

    trend_counts: dict[str, int] = {}
    city_counts: dict[str, int] = {}
    for c in contacts:
        if c.created_at:
            day_key = c.created_at.strftime("%Y-%m-%d")
            trend_counts[day_key] = trend_counts.get(day_key, 0) + 1
        city = (c.city or "").strip()
        if city:
            city_counts[city] = city_counts.get(city, 0) + 1

    cat_rows = (
        db.session.query(
            Category.name.label("cat_name"),
            func.count(supplier_categories.c.supplier_id).label("cat_count"),
        )
        .join(supplier_categories, Category.id == supplier_categories.c.category_id)
        .join(
            Supplier,
            (Supplier.id == supplier_categories.c.supplier_id) & (Supplier.deleted_at.is_(None)),
        )
        .group_by(Category.name)
        .order_by(func.count(supplier_categories.c.supplier_id).desc())
        .limit(10)
        .all()
    )

    mat_rows = (
        db.session.query(
            Material.name.label("mat_name"),
            func.count(func.distinct(SupplierMaterial.supplier_id)).label("mat_count"),
        )
        .join(SupplierMaterial, Material.id == SupplierMaterial.material_id)
        .join(
            Supplier,
            (Supplier.id == SupplierMaterial.supplier_id) & (Supplier.deleted_at.is_(None)),
        )
        .group_by(Material.name)
        .order_by(func.count(func.distinct(SupplierMaterial.supplier_id)).desc())
        .limit(8)
        .all()
    )

    top_cities = sorted(city_counts.items(), key=lambda kv: kv[1], reverse=True)[:8]

    return jsonify(
        {
            "range": range_name,
            "supplier_categories_6": donut_6,
            "scans_activity": scans_activity,
            "scans_trend": {
                "labels": list(trend_counts.keys()),
                "values": list(trend_counts.values()),
            },
            "category_overview": {
                "labels": [r.cat_name for r in cat_rows],
                "values": [int(r.cat_count) for r in cat_rows],
            },
            "top_materials": {
                "labels": [r.mat_name for r in mat_rows],
                "values": [int(r.mat_count) for r in mat_rows],
            },
            "city_distribution": {
                "labels": [k for k, _ in top_cities],
                "values": [v for _, v in top_cities],
            },
            "lastUpdated": datetime.now(timezone.utc).isoformat(),
        }
    )


@dashboard_bp.get("/api/companies")
@login_required
def api_companies_list():
    """Return searchable, sortable, paginated supplier/company records from the DB."""
    q = (request.args.get("q") or "").strip().lower()
    sort = (request.args.get("sort") or "newest").strip()
    page = max(1, int(request.args.get("page", 1) or 1))
    per_page = min(100, max(1, int(request.args.get("per_page", 20) or 20)))

    query = (
        db.session.query(Supplier)
        .options(
            selectinload(Supplier.contacts),
            selectinload(Supplier.phones),
            selectinload(Supplier.emails),
            selectinload(Supplier.categories),
            selectinload(Supplier.materials),
        )
        .filter(Supplier.deleted_at.is_(None))
    )
    if q:
        like_pat = f"%{q}%"
        from database.models import SupplierContact

        query = query.filter(
            Supplier.company_name.ilike(like_pat)
            | Supplier.city.ilike(like_pat)
            | Supplier.gstin.ilike(like_pat)
            | Supplier.contacts.any(SupplierContact.name.ilike(like_pat))
        )

    if sort == "oldest":
        query = query.order_by(Supplier.created_at.asc())
    elif sort == "company_asc":
        query = query.order_by(func.lower(Supplier.company_name).asc())
    elif sort == "company_desc":
        query = query.order_by(func.lower(Supplier.company_name).desc())
    else:
        query = query.order_by(Supplier.created_at.desc())

    total = query.count()
    items = query.offset((page - 1) * per_page).limit(per_page).all()

    return jsonify(
        {
            "total": total,
            "page": page,
            "per_page": per_page,
            "items": [c.to_dict() for c in items],
            "lastUpdated": datetime.now(timezone.utc).isoformat(),
        }
    )


@dashboard_bp.get("/api/companies/<uuid:contact_id>")
@login_required
def api_company_detail(contact_id):
    """Return a single supplier/company profile with scan history and materials."""
    contact = (
        db.session.query(Supplier)
        .options(
            selectinload(Supplier.contacts),
            selectinload(Supplier.phones),
            selectinload(Supplier.emails),
            selectinload(Supplier.categories),
            selectinload(Supplier.materials),
            selectinload(Supplier.scans),
        )
        .filter(Supplier.id == contact_id, Supplier.deleted_at.is_(None))
        .first()
    )
    if contact is None:
        return jsonify({"error": "Company not found."}), 404

    payload: dict[str, Any] = contact.to_dict()
    payload["scan_history"] = [
        {
            "id": str(s.id),
            "ocr_engine": s.ocr_engine,
            "avg_confidence": s.avg_confidence,
            "duplicate_action": s.duplicate_action,
            "created_at": s.scanned_at.isoformat() if s.scanned_at else None,
        }
        for s in sorted(contact.scans, key=lambda x: x.scanned_at, reverse=True)
    ]
    payload["lastUpdated"] = datetime.now(timezone.utc).isoformat()
    return jsonify(payload)
