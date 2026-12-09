"""Tests for exact and fuzzy supplier duplicate detection."""

from __future__ import annotations

import pytest

from app import create_app
from database.db import db
from database.models import Supplier, SupplierContact, SupplierEmail, SupplierPhone
from services.contact_service import find_duplicates


@pytest.fixture()
def app_ctx():
    app = create_app("testing")
    with app.app_context():
        db.create_all()
        yield app
        db.session.remove()
        db.drop_all()


def test_exact_and_fuzzy_duplicate_detection(app_ctx) -> None:
    c1 = Supplier(
        company_name="Apex Precision Engineering Pvt Ltd",
        gstin="27AAPFU0939F1ZV",
    )
    c1.contacts.append(SupplierContact(name="Rajesh Sharma", is_primary=True))
    c1.phones.append(
        SupplierPhone(
            raw_number="+91 98765 43210",
            normalized_number="9876543210",
            phone_type="mobile",
            source_side="front",
        )
    )
    c1.emails.append(
        SupplierEmail(email="rajesh@apexprecision.in", is_primary=True, source_side="front")
    )
    db.session.add(c1)
    db.session.commit()

    # Exact mobile match (different formatting)
    mobile_dupes = find_duplicates(primary_mobile="9876543210")
    assert len(mobile_dupes) == 1
    assert mobile_dupes[0]["contact"]["id"] == str(c1.id)
    assert mobile_dupes[0]["score"] == 1.0

    # Exact email match (case-insensitive)
    email_dupes = find_duplicates(email="RAJESH@APEXPRECISION.IN")
    assert len(email_dupes) == 1

    # Exact GSTIN match
    gst_dupes = find_duplicates(gst_number="27aapfu0939f1zv")
    assert len(gst_dupes) == 1

    # Fuzzy company match (> 0.8)
    fuzzy_dupes = find_duplicates(company_name="Apex Precision Engineerings Pvt Ltd")
    assert len(fuzzy_dupes) == 1
    assert fuzzy_dupes[0]["score"] > 0.8
