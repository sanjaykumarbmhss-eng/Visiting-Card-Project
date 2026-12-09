"""Phase 5 end-to-end verification tests for SmartBiz scan -> review -> save pipeline."""

from __future__ import annotations

import io
from pathlib import Path

import openpyxl
import pytest
import sqlalchemy as sa
from PIL import Image, ImageDraw
from werkzeug.security import generate_password_hash

from app import create_app
from database.db import db, seed_default_categories, seed_default_materials
from database.models import (
    AdminUser,
    OCRScan,
    Supplier,
    SupplierContact,
    SupplierEmail,
    SupplierMaterial,
    SupplierPhone,
)
from services.ocr_service import BaseOCREngine, OCRLine
from services.storage_service import StorageService


def _make_auth_app(db_uri: str, monkeypatch, instance_path: str | None = None):
    from config import TestingConfig

    monkeypatch.setattr(TestingConfig, "SQLALCHEMY_DATABASE_URI", db_uri)
    app = create_app("testing")
    if instance_path:
        app.instance_path = instance_path
    app.config["ADMIN_USERNAME"] = "admin"
    app.config["ADMIN_PASSWORD_HASH"] = generate_password_hash("admin123")
    app.config["WTF_CSRF_ENABLED"] = False
    return app


def _seed_admin_and_defaults(app) -> None:
    with app.app_context():
        db.create_all()
        seed_default_categories()
        seed_default_materials()
        if not db.session.query(AdminUser).filter_by(username="admin").first():
            db.session.add(
                AdminUser(username="admin", password_hash=app.config["ADMIN_PASSWORD_HASH"])
            )
            db.session.commit()


def _sample_save_payload(front_path: str = "", back_path: str = "", scan_id: str | None = None) -> dict:
    return {
        "company": {
            "name": "Apex Precision Engineering Pvt Ltd",
            "type": "Manufacturer",
            "website": "apexprecision.in",
            "gstin": "27AAPFU0939F1ZV",
        },
        "address": {
            "line": "Plot 42, MIDC Andheri East",
            "city": "Mumbai",
            "state": "Maharashtra",
            "pincode": "400093",
            "country": "India",
        },
        "contacts": [
            {"name": "Rajesh Sharma", "designation": "Managing Director", "is_primary": True},
            {"name": "Meera Iyer", "designation": "Sales Manager", "is_primary": False},
        ],
        "phones": [
            {"raw": "+91 98765 43210", "normalized": "9876543210", "type": "mobile", "contact_index": 0, "source": "front"},
            {"raw": "9820012345", "normalized": "9820012345", "type": "mobile", "contact_index": 1, "source": "front"},
            {"raw": "022-24567890", "normalized": "2224567890", "type": "landline", "contact_index": None, "source": "back"},
        ],
        "emails": [
            {"email": "rajesh@apexprecision.in", "is_primary": True, "source": "front"},
            {"email": "sales@apexprecision.in", "is_primary": False, "source": "back"},
        ],
        "materials": [
            {"name": "Industrial Motors", "item_type": "equipment", "category": "Motors & Pumps", "subcategory": "Industrial Motors"},
            {"name": "Viton O-Ring Seals", "item_type": "material", "category": "O-Ring", "subcategory": "Seals & O-Rings"},
        ],
        "images": {"front_path": front_path, "back_path": back_path},
        "ocr": {
            "scan_id": scan_id,
            "raw_text_front": "Apex Precision Engineering Pvt Ltd\nRajesh Sharma\n+91 98765 43210",
            "raw_text_back": "022-24567890\nsales@apexprecision.in\nViton O-Ring Seals",
            "confidence": {"company.name": 0.94, "company.gstin": 0.96},
        },
        "force_create": False,
    }


def test_phase5_save_restart_duplicate_rollback_search_and_export(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "phase5_persist.db"
    instance_dir = str(tmp_path / "instance")
    db_uri = f"sqlite:///{db_file}"

    # 1. Start app instance #1, scan (without saving supplier), then POST /api/suppliers
    app1 = _make_auth_app(db_uri, monkeypatch, instance_path=instance_dir)
    _seed_admin_and_defaults(app1)

    class _StubOCR(BaseOCREngine):
        engine_name = "stub-ocr"

        def extract_lines(self, image) -> list[OCRLine]:
            return [
                OCRLine("Apex Precision Engineering Pvt Ltd", 0.95, [[0, 10], [300, 10], [300, 44], [0, 44]], 34.0, 10.0, 10.0),
                OCRLine("Rajesh Sharma", 0.91, [[0, 60], [200, 60], [200, 82], [0, 82]], 22.0, 60.0, 10.0),
                OCRLine("Managing Director", 0.89, [[0, 88], [200, 88], [200, 106], [0, 106]], 18.0, 88.0, 10.0),
                OCRLine("+91 98765 43210", 0.92, [[0, 120], [200, 120], [200, 138], [0, 138]], 18.0, 120.0, 10.0),
                OCRLine("GSTIN: 27AAPFU0939F1ZV", 0.94, [[0, 150], [250, 150], [250, 168], [0, 168]], 18.0, 150.0, 10.0),
            ]

    monkeypatch.setattr("routes.scanner.run_ocr_on_card_side", lambda b, side="front", **kw: __import__("services.ocr_service", fromlist=["run_ocr_on_card_side"]).run_ocr_on_card_side(b, side=side, engine=_StubOCR()))

    with app1.app_context():
        with app1.test_client() as client:
            client.post("/login", data={"username": "admin", "password": "admin123"})

            # Scan endpoint creates ocr_scans row, NOT a supplier
            img_buf = io.BytesIO()
            Image.new("RGB", (400, 220), color="white").save(img_buf, format="JPEG")
            img_buf.seek(0)
            scan_resp = client.post(
                "/scanner/extract",
                data={"front_image": (img_buf, "card.jpg")},
                content_type="multipart/form-data",
            )
            assert scan_resp.status_code == 200
            scan_json = scan_resp.get_json()
            assert scan_json["success"] is True
            scan_id = scan_json["data"]["scan_id"]
            assert scan_id
            assert db.session.query(Supplier).count() == 0
            assert db.session.query(OCRScan).count() == 1

            # Validation 400 check (bad GSTIN + bad email + bad phone)
            bad_payload = _sample_save_payload()
            bad_payload["company"]["gstin"] = "INVALID"
            bad_payload["emails"][0]["email"] = "not-an-email"
            bad_payload["phones"][0]["raw"] = "123"
            bad_resp = client.post("/api/suppliers", json=bad_payload)
            assert bad_resp.status_code == 400
            bad_json = bad_resp.get_json()
            assert bad_json["success"] is False
            assert "company.gstin" in bad_json["error"]["fields"]
            assert "emails.0.email" in bad_json["error"]["fields"]
            assert "phones.0.raw" in bad_json["error"]["fields"]

            # Test 1: POST save payload and verify every table in DB directly
            payload = _sample_save_payload(
                front_path=scan_json["data"]["fields"]["images"]["front_path"],
                scan_id=scan_id,
            )
            save_resp = client.post("/api/suppliers", json=payload)
            assert save_resp.status_code == 201
            save_json = save_resp.get_json()
            assert save_json["success"] is True
            supplier_id = save_json["data"]["supplier"]["id"]

            assert db.session.execute(sa.text("SELECT COUNT(*) FROM suppliers")).scalar() == 1
            assert db.session.execute(sa.text("SELECT COUNT(*) FROM supplier_contacts")).scalar() == 2
            assert db.session.execute(sa.text("SELECT COUNT(*) FROM supplier_phones")).scalar() == 3
            assert db.session.execute(sa.text("SELECT COUNT(*) FROM supplier_emails")).scalar() == 2
            assert db.session.execute(sa.text("SELECT COUNT(*) FROM supplier_materials")).scalar() == 2
            assert db.session.execute(sa.text("SELECT COUNT(*) FROM ocr_scans WHERE supplier_id IS NOT NULL")).scalar() == 1

            # Test 3: Save same GSTIN or phone again -> must return 409 and create no new row
            dup_gst_resp = client.post("/api/suppliers", json=_sample_save_payload())
            assert dup_gst_resp.status_code == 409
            assert dup_gst_resp.get_json()["success"] is False
            assert db.session.query(Supplier).count() == 1

            dup_phone_payload = _sample_save_payload()
            dup_phone_payload["company"]["gstin"] = ""
            dup_phone_payload["company"]["name"] = "Completely Different Co"
            dup_phone_payload["emails"] = [{"email": "other@example.com", "is_primary": True, "source": "front"}]
            dup_phone_resp = client.post("/api/suppliers", json=dup_phone_payload)
            assert dup_phone_resp.status_code == 409
            assert db.session.query(Supplier).count() == 1

            # Test 5: Search by company, contact, phone, GSTIN, email, city, state, material, category
            for q_term in (
                "Apex Precision",
                "Rajesh Sharma",
                "9876543210",
                "27AAPFU0939F1ZV",
                "sales@apexprecision.in",
                "Mumbai",
                "Maharashtra",
                "Viton O-Ring",
                "Motors & Pumps",
            ):
                sr = client.get(f"/api/suppliers?q={q_term}")
                assert sr.status_code == 200
                s_items = sr.get_json()["data"]["items"]
                assert len(s_items) == 1, f"Search failed for q={q_term}"
                assert s_items[0]["id"] == supplier_id

            cat_sr = client.get("/api/suppliers?category=O-Ring")
            assert len(cat_sr.get_json()["data"]["items"]) == 1

            # Test 6: CSV & XLSX export contain saved record with ALL phones & ALL materials
            csv_resp = client.get("/contacts/export/csv")
            assert csv_resp.status_code == 200
            csv_text = csv_resp.get_data(as_text=True)
            assert "Apex Precision Engineering Pvt Ltd" in csv_text
            assert "+91 98765 43210" in csv_text
            assert "9820012345" in csv_text
            assert "022-24567890" in csv_text
            assert "Industrial Motors" in csv_text
            assert "Viton O-Ring Seals" in csv_text

            xlsx_resp = client.get("/contacts/export/xlsx")
            assert xlsx_resp.status_code == 200
            wb = openpyxl.load_workbook(io.BytesIO(xlsx_resp.data))
            ws = wb["Suppliers"]
            flat_xlsx = " | ".join(str(cell) for row in ws.iter_rows(values_only=True) for cell in row if cell)
            assert "Apex Precision Engineering Pvt Ltd" in flat_xlsx
            assert "+91 98765 43210" in flat_xlsx
            assert "022-24567890" in flat_xlsx
            assert "Viton O-Ring Seals" in flat_xlsx

    # Test 2: Restart app (brand-new Flask instance) and GET supplier again
    app2 = _make_auth_app(db_uri, monkeypatch, instance_path=instance_dir)
    with app2.app_context():
        with app2.test_client() as client2:
            client2.post("/login", data={"username": "admin", "password": "admin123"})
            get_resp = client2.get(f"/api/suppliers/{supplier_id}")
            assert get_resp.status_code == 200
            got = get_resp.get_json()["data"]["supplier"]
            assert got["company"]["name"] == "Apex Precision Engineering Pvt Ltd"
            assert len(got["contacts"]) == 2
            assert len(got["phones"]) == 3
            assert len(got["emails"]) == 2
            assert len(got["materials"]) == 2
            assert len(got["scans"]) == 1

            # Also verify PUT /api/suppliers/<id> replaces children cleanly in 1 transaction
            put_payload = _sample_save_payload()
            put_payload["company"]["name"] = "Apex Precision Updated Pvt Ltd"
            put_payload["phones"] = [
                {"raw": "+91 99999 88888", "normalized": "9999988888", "type": "mobile", "contact_index": 0, "source": "manual"}
            ]
            put_resp = client2.put(f"/api/suppliers/{supplier_id}", json=put_payload)
            assert put_resp.status_code == 200
            assert put_resp.get_json()["data"]["supplier"]["company"]["name"] == "Apex Precision Updated Pvt Ltd"
            assert len(put_resp.get_json()["data"]["supplier"]["phones"]) == 1

            # Verify GET /api/scans
            scans_resp = client2.get("/api/scans")
            assert scans_resp.status_code == 200
            assert len(scans_resp.get_json()["data"]["items"]) == 1


def test_phase5_forced_db_error_mid_save_no_partial_rows_or_orphaned_images(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "phase5_rollback.db"
    instance_dir = str(tmp_path / "instance")
    app = _make_auth_app(f"sqlite:///{db_file}", monkeypatch, instance_path=instance_dir)
    _seed_admin_and_defaults(app)

    with app.app_context():
        staged_path = StorageService.upload_scan_image(
            scan_id="test-scan-err",
            file_bytes=b"\xff\xd8\xff\xe0" + b"\x00" * 100,
            extension="jpg",
            mime_type="image/jpeg",
            side="front",
        )
        rel = staged_path[len("local://") :]
        assert StorageService.resolve_local_path(rel) is not None

        with app.test_client() as client:
            client.post("/login", data={"username": "admin", "password": "admin123"})

            def _boom():
                raise RuntimeError("Simulated DB crash mid-save")

            monkeypatch.setattr(db.session, "commit", _boom)

            payload = _sample_save_payload(front_path=staged_path)
            resp = client.post("/api/suppliers", json=payload)
            assert resp.status_code == 500
            body = resp.get_json()
            assert body["success"] is False

        monkeypatch.undo()
        assert db.session.query(Supplier).count() == 0
        assert db.session.query(SupplierContact).count() == 0
        assert db.session.query(SupplierPhone).count() == 0
        assert db.session.query(SupplierEmail).count() == 0
        assert db.session.query(SupplierMaterial).count() == 0
        # Staged unreferenced image must have been deleted
        assert StorageService.resolve_local_path(rel) is None
