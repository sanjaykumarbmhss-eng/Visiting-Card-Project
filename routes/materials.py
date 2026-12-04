"""Materials & Equipment management routes: list, add, rename, merge duplicates, delete."""

from __future__ import annotations

import logging
import uuid

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for
from flask_login import login_required
from sqlalchemy import func, text

from database.db import db, slugify_text
from database.models import Contact, Material, contact_materials

logger = logging.getLogger(__name__)

materials_bp = Blueprint("materials", __name__, url_prefix="/materials")


@materials_bp.get("/")
@login_required
def index():
    """List all materials/equipment with active supplier counts."""
    q = (request.args.get("q") or "").strip()

    stmt = (
        db.session.query(
            Material,
            func.count(Contact.id).label("supplier_count"),
        )
        .outerjoin(contact_materials, Material.id == contact_materials.c.material_id)
        .outerjoin(
            Contact,
            (Contact.id == contact_materials.c.contact_id) & (Contact.deleted_at.is_(None)),
        )
        .group_by(Material.id)
        .order_by(func.count(Contact.id).desc(), Material.name.asc())
    )
    if q:
        stmt = stmt.filter(Material.name.ilike(f"%{q}%"))

    rows = stmt.all()
    all_materials = db.session.query(Material).order_by(Material.name.asc()).all()
    return render_template(
        "materials.html",
        material_rows=rows,
        all_materials=all_materials,
        q=q,
    )


@materials_bp.post("/")
@login_required
def create():
    """Add a new material/equipment entry."""
    name = (request.form.get("name") or "").strip()
    if not name or len(name) > 120:
        flash("Please enter a valid material name (1-120 characters).", "warning")
        return redirect(url_for("materials.index"))

    slug = slugify_text(name)
    exists = db.session.query(Material.id).filter(Material.slug == slug).first()
    if exists:
        flash(f"Material '{name}' already exists.", "info")
        return redirect(url_for("materials.index"))

    db.session.add(Material(name=name, slug=slug))
    db.session.commit()
    flash(f"Added material '{name}'.", "success")
    return redirect(url_for("materials.index"))


@materials_bp.post("/<uuid:material_id>/rename")
@login_required
def rename(material_id: uuid.UUID):
    """Rename an existing material."""
    mat = db.session.get(Material, material_id)
    if mat is None:
        abort(404)

    new_name = (request.form.get("name") or "").strip()
    if not new_name or len(new_name) > 120:
        flash("Please enter a valid material name.", "warning")
        return redirect(url_for("materials.index"))

    new_slug = slugify_text(new_name)
    conflict = (
        db.session.query(Material.id)
        .filter(Material.slug == new_slug, Material.id != mat.id)
        .first()
    )
    if conflict:
        flash("Another material with that name already exists. Use Merge instead.", "warning")
        return redirect(url_for("materials.index"))

    mat.name = new_name
    mat.slug = new_slug
    db.session.commit()
    flash(f"Renamed material to '{new_name}'.", "success")
    return redirect(url_for("materials.index"))


@materials_bp.post("/merge")
@login_required
def merge():
    """Merge duplicate source material into target material and reassign all suppliers."""
    source_raw = (request.form.get("source_id") or "").strip()
    target_raw = (request.form.get("target_id") or "").strip()
    try:
        source_id = uuid.UUID(source_raw)
        target_id = uuid.UUID(target_raw)
    except ValueError:
        flash("Please select both source and target materials.", "warning")
        return redirect(url_for("materials.index"))

    if source_id == target_id:
        flash("Source and target materials must be different.", "warning")
        return redirect(url_for("materials.index"))

    source_mat = db.session.get(Material, source_id)
    target_mat = db.session.get(Material, target_id)
    if source_mat is None or target_mat is None:
        abort(404)

    # Reassign suppliers without creating duplicate (contact_id, material_id) pairs
    existing_target_contacts = {
        row[0]
        for row in db.session.query(contact_materials.c.contact_id)
        .filter(contact_materials.c.material_id == target_id)
        .all()
    }
    source_contacts = [
        row[0]
        for row in db.session.query(contact_materials.c.contact_id)
        .filter(contact_materials.c.material_id == source_id)
        .all()
    ]
    for cid in source_contacts:
        if cid not in existing_target_contacts:
            db.session.execute(
                contact_materials.insert().values(contact_id=cid, material_id=target_id)
            )

    db.session.delete(source_mat)
    db.session.commit()
    flash(f"Merged '{source_mat.name}' into '{target_mat.name}'.", "success")
    return redirect(url_for("materials.index"))


@materials_bp.post("/<uuid:material_id>/delete")
@login_required
def delete(material_id: uuid.UUID):
    """Delete a material from the catalog."""
    mat = db.session.get(Material, material_id)
    if mat is None:
        abort(404)
    name = mat.name
    db.session.delete(mat)
    db.session.commit()
    flash(f"Deleted material '{name}'.", "info")
    return redirect(url_for("materials.index"))
