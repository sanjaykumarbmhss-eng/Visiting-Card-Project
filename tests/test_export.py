"""Tests for CSV and XLSX supplier export including comma-separated materials and filters."""

from __future__ import annotations

import io

import openpyxl
import pytest

from app import create_app
from database.db import db, seed_default_categories, seed_default_materials
from services.contact_service import build_filtered_contacts_query, create_manual_contact
from services.export_service import generate_contacts_xlsx, stream_contacts_csv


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


def test_csv_and_xlsx_export_with_materials_and_filters(app_ctx) -> None:
    create_manual_contact(
        {
            "company_name": "TechNova Drives Pvt Ltd",
            "primary_contact_person": "Ananya Rao",
            "primary_mobile": "+91 98450 12345",
            "city": "Bengaluru",
            "state": "Karnataka",
        },
        category_inputs=["motors-drives"],
        material_names=["Industrial Motors", "Bearings"],
    )
    create_manual_contact(
        {
            "company_name": "Western Pumps Co",
            "primary_contact_person": "Vikram Mehta",
            "primary_mobile": "+91 99999 00000",
            "city": "Mumbai",
            "state": "Maharashtra",
        },
        category_inputs=["pumps-valves"],
        material_names=["Industrial Pumps"],
    )

    stmt = build_filtered_contacts_query(city="Bengaluru")

    csv_text = "".join(stream_contacts_csv(stmt))
    assert "TechNova Drives Pvt Ltd" in csv_text
    assert "Bearings, Industrial Motors" in csv_text
    assert "Western Pumps Co" not in csv_text

    xlsx_bytes = generate_contacts_xlsx(stmt)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    ws = wb["Suppliers"]
    rows = list(ws.iter_rows(values_only=True))
    assert rows[0][0] == "Company Name"
    assert len(rows) == 2
    assert rows[1][0] == "TechNova Drives Pvt Ltd"
    mat_col = rows[0].index("Materials Supplied")
    assert "Industrial Motors" in rows[1][mat_col]
