"""Tests for Hybrid OCR + Custom ML, VerifiedCorrection persistence, blurred/low-light preprocessing, and 500+ card batch processing."""

from __future__ import annotations

import io
import uuid
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from app import create_app
from database.db import db
from database.models import BulkJob, BulkJobItem, VerifiedCorrection
from scripts.train_ml_model import build_training_samples
from services.bulk_service import _process_job_worker, ensure_bulk_tables, get_job_status, retry_failed_items
from services.contact_service import save_scanned_contact
from services.image_service import preprocess_for_ocr_passes, validate_uploaded_image
from services.ml_classifier import FieldClassifier, evaluate_field_classifier, train_field_classifier
from services.ocr_service import BaseOCREngine, OCRLine, extract_fields_from_lines, run_ocr_on_card_side


@pytest.fixture()
def app_ctx(tmp_path: Path):
    app = create_app("testing")
    app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{tmp_path / 'hybrid_test.db'}"
    with app.app_context():
        db.create_all()
        ensure_bulk_tables()
        yield app
        db.session.remove()
        db.drop_all()


def test_ml_classifier_grouped_train_and_eval(tmp_path: Path) -> None:
    samples = build_training_samples(include_db_corrections=False)
    model_file = tmp_path / "test_clf.joblib"
    train_metrics = train_field_classifier(samples, model_path=model_file)
    assert train_metrics["test_accuracy"] >= 0.85
    assert train_metrics["test_f1_weighted"] >= 0.85

    eval_metrics = evaluate_field_classifier(samples, model_path=model_file)
    assert eval_metrics["accuracy"] >= 0.85


def test_hybrid_ocr_ml_exposes_separate_confidences() -> None:
    lines = [
        OCRLine(text="Apex Precision Engineering Pvt Ltd", confidence=0.93, bbox=[[0, 10], [300, 10], [300, 44], [0, 44]], height=34.0, top=10.0, left=10.0, reading_order=0, source="front"),
        OCRLine(text="Rajesh Sharma", confidence=0.88, bbox=[[0, 60], [200, 60], [200, 82], [0, 82]], height=22.0, top=60.0, left=10.0, reading_order=1, source="front"),
        OCRLine(text="Managing Director", confidence=0.85, bbox=[[0, 88], [200, 88], [200, 106], [0, 106]], height=18.0, top=88.0, left=10.0, reading_order=2, source="front"),
        OCRLine(text="+91 98765 43210", confidence=0.91, bbox=[[0, 120], [200, 120], [200, 138], [0, 138]], height=18.0, top=120.0, left=10.0, reading_order=3, source="front"),
    ]
    res = extract_fields_from_lines(lines, side="front")
    comp = res["fields"]["company_name"]
    assert comp["value"] == "Apex Precision Engineering Pvt Ltd"
    assert comp["ocr_confidence"] == 0.93
    assert "ml_confidence" in comp
    assert "extraction_confidence" in comp
    assert comp["validation_status"] == "valid"


def test_blurred_and_low_light_image_preprocessing_and_ocr() -> None:
    img = Image.new("RGB", (600, 340), color=(45, 45, 50))
    draw = ImageDraw.Draw(img)
    draw.text((30, 40), "Kaveri Traders Pvt Ltd", fill=(140, 140, 145))
    draw.text((30, 110), "+91 98401 11223", fill=(140, 140, 145))
    blurred = img.filter(ImageFilter.GaussianBlur(radius=1.2))
    buf = io.BytesIO()
    blurred.save(buf, format="JPEG", quality=85)

    passes = preprocess_for_ocr_passes(buf.getvalue())
    assert passes["original_rgb"].shape[0] >= 1000
    assert passes["enhanced_rgb"].mean() > passes["original_rgb"].mean()

    class _StubEngine(BaseOCREngine):
        engine_name = "rapidocr"

        def extract_lines(self, image: np.ndarray) -> list[OCRLine]:
            return [
                OCRLine(text="Kaveri Traders Pvt Ltd", confidence=0.78, bbox=[[10, 20], [300, 20], [300, 50], [10, 50]], height=30.0, top=20.0, left=10.0),
                OCRLine(text="+91 98401 11223", confidence=0.81, bbox=[[10, 70], [250, 70], [250, 90], [10, 90]], height=20.0, top=70.0, left=10.0),
            ]

    out = run_ocr_on_card_side(buf.getvalue(), side="front", engine=_StubEngine())
    assert out["fields"]["company_name"]["value"] == "Kaveri Traders Pvt Ltd"
    assert out["fields"]["primary_mobile"]["value"] == "+91 98401 11223"


def test_verified_correction_stored_only_on_confirm(app_ctx) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (300, 180), color="white").save(buf, format="JPEG")
    validated = validate_uploaded_image(buf.getvalue(), claimed_mime="image/jpeg")

    contact = save_scanned_contact(
        form_data={
            "company_name": "L.M.S. FARM FRESH",
            "primary_mobile": "+91 98426 67055",
            "email": "lms@example.com",
        },
        category_inputs=[],
        material_names=["Vegetables and Fruits"],
        front_image=validated,
        scan_meta={
            "ocr_engine": "rapidocr",
            "raw_text_front": "L.M.S.\nFARM FRESH\n+91 98426 67055",
            "extracted_json": {
                "company_name": {"value": "L.M.S.", "ocr_confidence": 0.85, "ml_confidence": 0.78},
                "primary_mobile": {"value": "+91 98426 67055", "ocr_confidence": 0.90, "ml_confidence": 0.92},
            },
            "avg_confidence": 0.87,
        },
    )
    assert contact.company_name == "L.M.S. FARM FRESH"

    rows = db.session.query(VerifiedCorrection).filter_by(supplier_id=contact.id).all()
    by_field = {r.field_name: r for r in rows}
    assert by_field["company_name"].was_modified is True
    assert by_field["company_name"].extracted_value == "L.M.S."
    assert by_field["company_name"].corrected_value == "L.M.S. FARM FRESH"
    assert by_field["primary_mobile"].was_modified is False


def test_500_plus_card_batch_queue_with_retry(app_ctx, tmp_path: Path, monkeypatch) -> None:
    # Create one reusable valid JPEG file on disk and enqueue 520 BulkJobItems
    card_path = tmp_path / "sample_card.jpg"
    buf = io.BytesIO()
    Image.new("RGB", (300, 180), color="white").save(buf, format="JPEG")
    card_path.write_bytes(buf.getvalue())

    job = BulkJob(job_type="upload", status="pending", total_items=520)
    db.session.add(job)
    db.session.flush()

    items = [
        BulkJobItem(
            job_id=job.id,
            filename=f"card_{i:04d}.jpg",
            image_path=str(card_path),
            status="pending",
        )
        for i in range(520)
    ]
    db.session.bulk_save_objects(items)
    db.session.commit()

    call_counter = {"n": 0}

    def _fast_mock_ocr(img_bytes: bytes, side: str = "front", **kwargs):
        idx = call_counter["n"]
        call_counter["n"] += 1
        if idx == 10:
            raise RuntimeError("Simulated transient OCR failure")
        return {
            "fields": {
                "company_name": {"value": f"Supplier {idx} Pvt Ltd", "confidence": 0.92, "ocr_confidence": 0.92, "ml_confidence": 0.95, "validation_status": "valid", "source": "front"},
                "primary_mobile": {"value": f"98765{idx:05d}"[:10], "confidence": 0.90, "ocr_confidence": 0.90, "ml_confidence": 0.94, "validation_status": "valid", "source": "front"},
            },
            "suggested_materials": [],
            "raw_text": f"Supplier {idx} Pvt Ltd",
            "engine": "rapidocr",
        }

    monkeypatch.setattr("services.bulk_service.run_ocr_on_card_side", _fast_mock_ocr)

    _process_job_worker(app_ctx, str(job.id))
    status = get_job_status(str(job.id))
    assert status is not None
    assert status["total_items"] == 520
    assert status["completed_items"] == 519
    assert status["failed_items"] == 1
    assert status["status"] == "completed_with_errors"

    # Retry only the 1 failed item
    failed_row = db.session.query(BulkJobItem).filter_by(job_id=job.id, status="failed").first()
    assert failed_row is not None
    failed_row.status = "pending"
    db.session.commit()

    _process_job_worker(app_ctx, str(job.id))
    status_after = get_job_status(str(job.id))
    assert status_after["completed_items"] == 520
    assert status_after["failed_items"] == 0
    assert status_after["status"] == "completed"


def test_bizcardx_style_hyphen_phone_www_space_and_inline_designation() -> None:
    from services.ocr_service import parse_raw_text

    res = parse_raw_text(
        "Selvam CEO & Founder\n"
        "+123-456-7890\n"
        "www example.com\n"
        "selvam@example.com\n"
        "123 ABC St, Chennai, TamilNadu 600113\n"
        "Selva Digitals"
    )
    fields = res["fields"]
    assert fields["primary_contact_person"]["value"] == "Selvam"
    assert fields["designation"]["value"] == "CEO & Founder"
    assert fields["primary_mobile"]["value"] == "+123-456-7890"
    assert fields["website"]["value"] == "example.com"
    assert fields["email"]["value"] == "selvam@example.com"
    assert fields["pin_code"]["value"] == "600113"

