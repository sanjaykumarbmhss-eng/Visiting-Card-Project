"""Supplier directory, detail view, manual add/edit/delete, category & export routes."""

from __future__ import annotations

import logging
import uuid

from flask import (
    Blueprint,
    Response,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    stream_with_context,
    url_for,
)
from flask_login import login_required

from database.db import db, slugify_text
from database.models import Category, Supplier
from services.contact_service import (
    SUPPLIER_DONUT_BUCKETS,
    ContactServiceError,
    build_filtered_contacts_query,
    classify_supplier_bucket,
    create_manual_contact,
    get_all_categories,
    get_all_materials,
    get_contact_by_id,
    soft_delete_contact,
    update_contact,
)
from services.export_service import (
    build_export_filename,
    generate_contacts_xlsx,
    stream_contacts_csv,
)
from services.storage_service import StorageService

logger = logging.getLogger(__name__)

contacts_bp = Blueprint("contacts", __name__, url_prefix="/contacts")


def _parse_materials_input(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [m.strip() for m in raw.split(",") if m.strip()]


@contacts_bp.get("/")
@login_required
def index():
    """Render searchable, filterable, sortable, paginated supplier directory."""
    page = max(1, request.args.get("page", 1, type=int))
    per_page = max(
        5,
        min(
            request.args.get(
                "per_page", current_app.config.get("CONTACTS_PER_PAGE", 25), type=int
            ),
            current_app.config.get("MAX_CONTACTS_PER_PAGE", 100),
        ),
    )

    filters = {
        "q": request.args.get("q", "").strip(),
        "category_id": request.args.get("category_id", "").strip(),
        "material_id": request.args.get("material_id", "").strip(),
        "city": request.args.get("city", "").strip(),
        "state": request.args.get("state", "").strip(),
        "date_from": request.args.get("date_from", "").strip(),
        "date_to": request.args.get("date_to", "").strip(),
        "sort": request.args.get("sort", "newest").strip() or "newest",
    }

    bucket = request.args.get("bucket", "").strip()
    if bucket not in SUPPLIER_DONUT_BUCKETS:
        bucket = ""

    stmt = build_filtered_contacts_query(**filters)
    if bucket:
        matched_ids = [
            c.id
            for c in db.session.scalars(stmt).all()
            if classify_supplier_bucket(c) == bucket
        ]
        stmt = (
            build_filtered_contacts_query(**filters).where(Supplier.id.in_(matched_ids))
            if matched_ids
            else build_filtered_contacts_query(**filters).where(Supplier.id.is_(None))
        )
    pagination = db.paginate(stmt, page=page, per_page=per_page, error_out=False)
    filters["bucket"] = bucket

    categories = get_all_categories()
    materials = get_all_materials()

    distinct_cities = [
        row[0]
        for row in db.session.query(Supplier.city)
        .filter(
            Supplier.deleted_at.is_(None),
            Supplier.city.isnot(None),
            Supplier.city != "",
        )
        .distinct()
        .order_by(Supplier.city.asc())
        .limit(100)
        .all()
    ]
    distinct_states = [
        row[0]
        for row in db.session.query(Supplier.state)
        .filter(
            Supplier.deleted_at.is_(None),
            Supplier.state.isnot(None),
            Supplier.state != "",
        )
        .distinct()
        .order_by(Supplier.state.asc())
        .limit(50)
        .all()
    ]

    active_filter_count = sum(
        1
        for k in (
            "q",
            "category_id",
            "material_id",
            "city",
            "state",
            "date_from",
            "date_to",
            "bucket",
        )
        if filters.get(k)
    )

    return render_template(
        "contacts.html",
        pagination=pagination,
        contacts=pagination.items,
        categories=categories,
        materials=materials,
        distinct_cities=distinct_cities,
        distinct_states=distinct_states,
        filters=filters,
        per_page=per_page,
        active_filter_count=active_filter_count,
    )


@contacts_bp.post("/new")
@login_required
def create_manual():
    """Create a supplier manually without scanning a visiting card."""
    form_data = request.form.to_dict()
    if not any(
        (form_data.get(k) or "").strip()
        for k in ("company_name", "primary_contact_person", "primary_mobile", "email")
    ):
        flash("Please enter at least a company name, contact person, mobile, or email.", "warning")
        return redirect(request.referrer or url_for("contacts.index"))

    category_inputs = request.form.getlist("category_ids")
    material_names = _parse_materials_input(request.form.get("materials_csv"))

    try:
        contact = create_manual_contact(
            form_data,
            category_inputs=category_inputs,
            material_names=material_names,
        )
    except ContactServiceError as exc:
        flash(str(exc), "danger")
        return redirect(request.referrer or url_for("contacts.index"))
    flash("Supplier added successfully.", "success")
    return redirect(url_for("contacts.detail", contact_id=contact.id))


@contacts_bp.get("/<uuid:contact_id>")
@login_required
def detail(contact_id: uuid.UUID):
    """Render supplier detail page with short-lived signed URLs for card images."""
    contact = get_contact_by_id(contact_id)
    if contact is None:
        abort(404)

    signed_images: dict[str, str | None] = {
        "front": StorageService.get_signed_url(contact.front_image_path)
        if contact.front_image_path
        else None,
        "back": StorageService.get_signed_url(contact.back_image_path)
        if contact.back_image_path
        else None,
    }

    categories = get_all_categories()
    materials = get_all_materials()
    return render_template(
        "contact_details.html",
        contact=contact,
        signed_images=signed_images,
        categories=categories,
        materials=materials,
    )


@contacts_bp.post("/<uuid:contact_id>/edit")
@login_required
def edit(contact_id: uuid.UUID):
    """Update a supplier contact, categories, and materials."""
    category_inputs = request.form.getlist("category_ids")
    material_names = _parse_materials_input(request.form.get("materials_csv"))
    try:
        updated = update_contact(
            contact_id,
            request.form.to_dict(),
            category_inputs=category_inputs,
            material_names=material_names,
        )
    except ContactServiceError as exc:
        flash(str(exc), "danger")
        return redirect(url_for("contacts.detail", contact_id=contact_id))
    if updated is None:
        abort(404)
    flash("Supplier updated successfully.", "success")
    return redirect(url_for("contacts.detail", contact_id=contact_id))


@contacts_bp.post("/<uuid:contact_id>/delete")
@login_required
def delete(contact_id: uuid.UUID):
    """Soft-delete a supplier contact."""
    deleted = soft_delete_contact(contact_id)
    if not deleted:
        abort(404)
    flash("Supplier deleted.", "info")
    return redirect(url_for("contacts.index"))


@contacts_bp.post("/categories")
@login_required
def create_category():
    """Create a custom supplier category."""
    name = (request.form.get("name") or "").strip()
    if not name or len(name) > 80:
        flash("Please provide a valid category name (1-80 characters).", "warning")
        return redirect(request.referrer or url_for("contacts.index"))

    slug = slugify_text(name)
    exists = db.session.query(Category.id).filter(Category.slug == slug).first()
    if exists:
        flash("That category already exists.", "info")
        return redirect(request.referrer or url_for("contacts.index"))

    db.session.add(Category(name=name, slug=slug, is_default=False))
    db.session.commit()
    flash(f"Category '{name}' added.", "success")
    return redirect(request.referrer or url_for("contacts.index"))


@contacts_bp.post("/categories/<uuid:category_id>/delete")
@login_required
def delete_category(category_id: uuid.UUID):
    """Delete a non-default supplier category."""
    cat = (
        db.session.query(Category)
        .filter(Category.id == category_id, Category.is_default.is_(False))
        .first()
    )
    if cat is None:
        abort(404)
    db.session.delete(cat)
    db.session.commit()
    flash(f"Category '{cat.name}' removed.", "info")
    return redirect(request.referrer or url_for("contacts.index"))


@contacts_bp.get("/local-image/<path:rel_path>")
@login_required
def local_image(rel_path: str):
    """Serve locally stored visiting card images when Supabase Storage is not configured."""
    resolved = StorageService.resolve_local_path(rel_path)
    if resolved is None:
        abort(404)
    return send_file(resolved)


@contacts_bp.get("/export/<string:fmt>")
@login_required
def export(fmt: str):
    """Export all or filtered suppliers to CSV or XLSX."""
    fmt_lower = fmt.lower()
    if fmt_lower not in ("csv", "xlsx"):
        abort(400)

    filters = {
        "q": request.args.get("q", "").strip(),
        "category_id": request.args.get("category_id", "").strip(),
        "material_id": request.args.get("material_id", "").strip(),
        "city": request.args.get("city", "").strip(),
        "state": request.args.get("state", "").strip(),
        "date_from": request.args.get("date_from", "").strip(),
        "date_to": request.args.get("date_to", "").strip(),
        "sort": request.args.get("sort", "newest").strip() or "newest",
    }
    stmt = build_filtered_contacts_query(**filters)

    if fmt_lower == "csv":
        filename = build_export_filename("csv")
        return Response(
            stream_with_context(stream_contacts_csv(stmt)),
            mimetype="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    xlsx_bytes = generate_contacts_xlsx(stmt)
    filename = build_export_filename("xlsx")
    return Response(
        xlsx_bytes,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
