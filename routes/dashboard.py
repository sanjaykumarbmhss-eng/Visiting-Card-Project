"""Dashboard routes: KPIs, global search, category chart, recent scans, and materials quick search."""

from __future__ import annotations

from flask import Blueprint, redirect, render_template, url_for
from flask_login import login_required
from sqlalchemy import func
from sqlalchemy.orm import selectinload

from database.db import db
from database.models import Category, Contact, Material, ScanHistory, contact_categories
from services.contact_service import get_all_categories, get_all_materials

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
    base_contacts = db.session.query(Contact).filter(Contact.deleted_at.is_(None))

    total_contacts = base_contacts.count()
    total_companies = (
        db.session.query(func.count(func.distinct(func.lower(Contact.company_name))))
        .filter(
            Contact.deleted_at.is_(None),
            Contact.company_name.isnot(None),
            Contact.company_name != "",
        )
        .scalar()
        or 0
    )
    total_scans = db.session.query(func.count(ScanHistory.id)).scalar() or 0
    total_categories = db.session.query(func.count(Category.id)).scalar() or 0

    recent_contacts = (
        base_contacts.options(selectinload(Contact.categories), selectinload(Contact.materials))
        .order_by(Contact.created_at.desc())
        .limit(8)
        .all()
    )

    cat_rows = (
        db.session.query(
            Category.name.label("cat_name"),
            func.count(contact_categories.c.contact_id).label("cat_count"),
        )
        .join(contact_categories, Category.id == contact_categories.c.category_id)
        .join(Contact, (Contact.id == contact_categories.c.contact_id) & (Contact.deleted_at.is_(None)))
        .group_by(Category.name)
        .order_by(func.count(contact_categories.c.contact_id).desc())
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

    categories = get_all_categories()
    materials = get_all_materials()

    return render_template(
        "dashboard.html",
        kpis=kpis,
        recent_contacts=recent_contacts,
        chart_labels=chart_labels,
        chart_values=chart_values,
        categories=categories,
        materials=materials,
    )
