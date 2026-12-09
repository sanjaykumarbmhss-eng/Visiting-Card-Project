"""Tests for real-data visiting card & supplier analytics and company API endpoints."""

from __future__ import annotations

import pytest
from werkzeug.security import generate_password_hash

from app import create_app
from database.db import db, seed_default_categories, seed_default_materials
from database.models import (
    AdminUser,
    Category,
    Material,
    Supplier,
    SupplierContact,
    SupplierMaterial,
    SupplierPhone,
)


@pytest.fixture()
def auth_client():
    app = create_app("testing")
    app.config["ADMIN_USERNAME"] = "admin"
    app.config["ADMIN_PASSWORD_HASH"] = generate_password_hash("admin123")
    app.config["WTF_CSRF_ENABLED"] = False

    with app.app_context():
        db.create_all()
        seed_default_categories()
        seed_default_materials()
        db.session.add(AdminUser(username="admin", password_hash=app.config["ADMIN_PASSWORD_HASH"]))
        cat = db.session.query(Category).first()
        mat = db.session.query(Material).first()
        c1 = Supplier(
            company_name="Alpha Pumps Pvt Ltd",
            city="Chennai",
        )
        c1.contacts.append(SupplierContact(name="Ravi Kumar", is_primary=True))
        c1.phones.append(
            SupplierPhone(
                raw_number="9876543210",
                normalized_number="9876543210",
                phone_type="mobile",
                source_side="front",
            )
        )
        if cat:
            c1.categories.append(cat)
        if mat:
            c1.materials.append(
                SupplierMaterial(material_id=mat.id, name=mat.name, item_type="material")
            )
        c2 = Supplier(
            company_name="Beta Motors Ltd",
            city="Coimbatore",
        )
        c2.contacts.append(SupplierContact(name="Sita Devi", is_primary=True))
        c2.phones.append(
            SupplierPhone(
                raw_number="9876543211",
                normalized_number="9876543211",
                phone_type="mobile",
                source_side="front",
            )
        )
        db.session.add_all([c1, c2])
        db.session.commit()

        with app.test_client() as client:
            # Unauthenticated check
            assert client.get("/api/analytics/summary").status_code == 302
            client.post("/login", data={"username": "admin", "password": "admin123"})
            yield client, str(c1.id)

        db.session.remove()
        db.drop_all()


def test_analytics_summary_and_charts_match_db(auth_client) -> None:
    client, _ = auth_client
    sum_resp = client.get("/api/analytics/summary?range=all")
    assert sum_resp.status_code == 200
    s_data = sum_resp.get_json()
    assert s_data["kpis"]["total_contacts"] == 2
    assert s_data["kpis"]["total_companies"] == 2
    assert s_data["kpis"]["total_cards_scanned"] == 2
    assert "lastUpdated" in s_data

    chart_resp = client.get("/api/analytics/charts?range=month")
    assert chart_resp.status_code == 200
    c_data = chart_resp.get_json()
    assert sum(c_data["scans_trend"]["values"]) == 2
    assert len(c_data["category_overview"]["values"]) >= 1
    assert len(c_data["top_materials"]["values"]) >= 1


def test_companies_list_search_and_detail(auth_client) -> None:
    client, c1_id = auth_client
    list_resp = client.get("/api/companies?q=Alpha&sort=company_asc")
    assert list_resp.status_code == 200
    l_data = list_resp.get_json()
    assert l_data["total"] == 1
    assert l_data["items"][0]["company_name"] == "Alpha Pumps Pvt Ltd"

    detail_resp = client.get(f"/api/companies/{c1_id}")
    assert detail_resp.status_code == 200
    d_data = detail_resp.get_json()
    assert d_data["company_name"] == "Alpha Pumps Pvt Ltd"
    assert "scan_history" in d_data


def test_supplier_categories_6_and_scans_activity_and_bucket_filter(auth_client) -> None:
    client, _ = auth_client
    expected_buckets = [
        "Automation",
        "Electrical",
        "Mechanical",
        "Motors & Pumps",
        "O-Ring",
        "Others",
    ]

    for period in ("day", "week", "month", "year"):
        resp = client.get(f"/api/analytics/charts?range=all&activity_range={period}")
        assert resp.status_code == 200
        payload = resp.get_json()

        donut = payload["supplier_categories_6"]
        assert donut["labels"] == expected_buckets
        assert donut["colors"] == [
            "#3B82F6",
            "#0D9488",
            "#8B5CF6",
            "#0891B2",
            "#10B981",
            "#64748B",
        ]
        assert len(donut["values"]) == 6
        assert donut["total"] == 2
        assert sum(donut["values"]) == donut["total"]
        assert [item["name"] for item in donut["items"]] == expected_buckets
        assert [item["color"] for item in donut["items"]] == donut["colors"]

        activity = payload["scans_activity"]
        assert activity["range"] == period
        assert activity["total_in_period"] == 2
        assert sum(activity["values"]) == 2

        # Top Materials Supplied must remain intact
        assert "top_materials" in payload
        assert len(payload["top_materials"]["values"]) >= 1

    # Clicking a bucket routes to /contacts/?bucket=...
    bucket_resp = client.get("/contacts/?bucket=Motors+%26+Pumps")
    assert bucket_resp.status_code == 200
    html = bucket_resp.get_data(as_text=True)
    assert "Alpha Pumps Pvt Ltd" in html
    assert "Beta Motors Ltd" not in html
    assert "Motors &amp; Pumps" in html or "Motors & Pumps" in html

    others_resp = client.get("/contacts/?bucket=Others")
    assert others_resp.status_code == 200
    others_html = others_resp.get_data(as_text=True)
    assert "Beta Motors Ltd" in others_html
    assert "Alpha Pumps Pvt Ltd" not in others_html

    empty_bucket_resp = client.get("/contacts/?bucket=O-Ring")
    assert empty_bucket_resp.status_code == 200
    empty_html = empty_bucket_resp.get_data(as_text=True)
    assert "Alpha Pumps Pvt Ltd" not in empty_html
