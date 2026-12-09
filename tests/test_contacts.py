"""Tests for supplier CRUD, materials management, singular/plural search, and 10k-row latency."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

import pytest

from app import create_app
from database.db import db, seed_default_categories, seed_default_materials
from database.models import Material, Supplier, SupplierMaterial, SupplierPhone
from services.contact_service import (
    build_filtered_contacts_query,
    create_manual_contact,
    soft_delete_contact,
    update_contact,
)


@pytest.fixture()
def app_ctx():
    app = create_app("testing")
    with app.app_context():
        db.create_all()
        seed_default_categories()
        seed_default_materials()
        yield app
        db.session.remove()
        db.drop_all()


def test_manual_crud_and_singular_plural_material_search(app_ctx) -> None:
    c = create_manual_contact(
        {
            "company_name": "ABC Engineering Works",
            "primary_contact_person": "Vikram Patel",
            "primary_mobile": "+91 98250 11223",
            "gst_number": "24AABCU9603R1ZM",
            "city": "Ahmedabad",
            "state": "Gujarat",
        },
        category_inputs=["motors-drives"],
        material_names=["Industrial Motors", "Gearboxes"],
    )
    assert c.id is not None
    assert len(c.materials) == 2

    # Singular "motor" finds "Industrial Motors"
    stmt_motor = build_filtered_contacts_query(q="motor")
    hits_motor = db.session.execute(stmt_motor).scalars().all()
    assert len(hits_motor) == 1
    assert hits_motor[0].company_name == "ABC Engineering Works"

    # Search by normalized phone digits without spaces/+91
    stmt_phone = build_filtered_contacts_query(q="9825011223")
    assert len(db.session.execute(stmt_phone).scalars().all()) == 1

    # Search by GSTIN
    stmt_gst = build_filtered_contacts_query(q="24AABCU9603R1ZM")
    assert len(db.session.execute(stmt_gst).scalars().all()) == 1

    # Update & Soft Delete
    updated = update_contact(c.id, {"city": "Surat"}, material_names=["Industrial Pumps"])
    assert updated.city == "Surat"
    assert [m.name for m in updated.materials] == ["Industrial Pumps"]

    assert soft_delete_contact(c.id) is True
    assert len(db.session.execute(build_filtered_contacts_query(q="ABC Engineering")).scalars().all()) == 0


def test_10000_seeded_suppliers_search_under_1_second(app_ctx) -> None:
    now = datetime.now(timezone.utc)
    motor_mat = db.session.query(Material).filter_by(slug="industrial-motors").first()
    assert motor_mat is not None

    # Bulk-insert 10,000 suppliers efficiently
    rows = []
    phone_rows = []
    target_id = uuid.uuid4()
    for i in range(9999):
        sup_id = uuid.uuid4()
        rows.append(
            {
                "id": sup_id,
                "company_name": f"Supplier Corp {i}",
                "city": "Mumbai" if i % 2 == 0 else "Pune",
                "state": "Maharashtra",
                "country": "India",
                "created_at": now,
                "updated_at": now,
            }
        )
        phone_rows.append(
            {
                "id": uuid.uuid4(),
                "supplier_id": sup_id,
                "raw_number": f"+91 98000 {i:05d}",
                "normalized_number": f"98000{i:05d}",
                "phone_type": "mobile",
                "source_side": "front",
            }
        )
    rows.append(
        {
            "id": target_id,
            "company_name": "Precision Motors & Drives India",
            "gstin": "33AAACP1234A1Z5",
            "city": "Chennai",
            "state": "Tamil Nadu",
            "country": "India",
            "created_at": now,
            "updated_at": now,
        }
    )
    phone_rows.append(
        {
            "id": uuid.uuid4(),
            "supplier_id": target_id,
            "raw_number": "+91 98400 77889",
            "normalized_number": "9840077889",
            "phone_type": "mobile",
            "source_side": "front",
        }
    )
    db.session.bulk_insert_mappings(Supplier, rows)
    db.session.bulk_insert_mappings(SupplierPhone, phone_rows)
    db.session.add(
        SupplierMaterial(
            supplier_id=target_id,
            material_id=motor_mat.id,
            name=motor_mat.name,
            item_type="material",
        )
    )
    db.session.commit()

    start = time.perf_counter()
    stmt = build_filtered_contacts_query(q="motor")
    page = db.paginate(stmt, page=1, per_page=25, error_out=False)
    elapsed = time.perf_counter() - start

    assert page.total >= 1
    assert any(c.id == target_id for c in page.items)
    assert elapsed < 1.0, f"10k search took {elapsed:.3f}s (expected < 1.0s)"
