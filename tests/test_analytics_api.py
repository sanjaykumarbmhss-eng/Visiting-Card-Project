"""Tests for real-data visiting card & supplier analytics and company API endpoints."""

from __future__ import annotations

import pytest
from werkzeug.security import generate_password_hash

from app import create_app
from database.db import db, seed_default_categories, seed_default_materials
from database.models import AdminUser, Category, Contact, Material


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
        c1 = Contact(
            company_name="Alpha Pumps Pvt Ltd",
            primary_contact_person="Ravi Kumar",
            primary_mobile="9876543210",
            city="Chennai",
        )
        if cat:
            c1.categories.append(cat)
        if mat:
            c1.materials.append(mat)
        c2 = Contact(
            company_name="Beta Motors Ltd",
            primary_contact_person="Sita Devi",
            primary_mobile="9876543211",
            city="Coimbatore",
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
