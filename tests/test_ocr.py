"""Unit tests for image validation, Indian supplier card OCR parsing, materials suggestion, and merge."""

from __future__ import annotations

import io

import pytest
from PIL import Image, ImageDraw

from services.image_service import ImageValidationError, validate_uploaded_image
from services.ocr_service import (
    BaseOCREngine,
    OCRLine,
    extract_fields_from_lines,
    merge_front_back,
    parse_raw_text,
    run_ocr_on_card_side,
    suggest_materials,
    validate_gstin_checksum,
)


def _make_line(text: str, conf: float = 0.9, top: float = 10.0, height: float = 20.0) -> OCRLine:
    return OCRLine(
        text=text,
        confidence=conf,
        bbox=[[0.0, top], [100.0, top], [100.0, top + height], [0.0, top + height]],
        height=height,
        top=top,
        left=10.0,
    )


def test_gstin_checksum_valid_and_invalid() -> None:
    assert validate_gstin_checksum("27AAPFU0939F1ZV") is True
    assert validate_gstin_checksum("27AAPFU0939F1Z0") is False
    assert validate_gstin_checksum("INVALIDGST123") is False


def test_extract_indian_supplier_card_fields_and_materials() -> None:
    lines = [
        _make_line("Apex Precision Engineering Pvt Ltd", conf=0.95, top=10, height=36),
        _make_line("Rajesh Sharma", conf=0.91, top=60, height=22),
        _make_line("Managing Director", conf=0.89, top=88, height=18),
        _make_line("M: +91 98765 43210 / 9820012345", conf=0.92, top=120, height=16),
        _make_line("Tel: 022-24567890", conf=0.86, top=145, height=16),
        _make_line("Email: rajesh@apexprecision.in", conf=0.94, top=170, height=16),
        _make_line("Web: www.apexprecision.in", conf=0.90, top=195, height=16),
        _make_line("Plot 42, MIDC Andheri East, Mumbai, Maharashtra - 400093", conf=0.88, top=225, height=16),
        _make_line("GSTIN: 27AAPFU0939F1ZV", conf=0.93, top=255, height=16),
        _make_line("Dealers in Industrial Motors, Pumps & SKF Bearings", conf=0.87, top=285, height=16),
    ]

    result = extract_fields_from_lines(lines, side="front")
    fields = result["fields"]

    assert fields["company_name"]["value"] == "Apex Precision Engineering Pvt Ltd"
    assert fields["primary_contact_person"]["value"] == "Rajesh Sharma"
    assert fields["designation"]["value"] == "Managing Director"
    assert fields["primary_mobile"]["value"] == "+91 98765 43210"
    assert fields["secondary_mobile"]["value"] == "9820012345"
    assert fields["landline"]["value"] == "022-24567890"
    assert fields["email"]["value"] == "rajesh@apexprecision.in"
    assert fields["website"]["value"] == "apexprecision.in"
    assert fields["city"]["value"] == "Mumbai"
    assert fields["state"]["value"] == "Maharashtra"
    assert fields["pin_code"]["value"] == "400093"
    assert fields["gst_number"]["value"] == "27AAPFU0939F1ZV"
    assert "Industrial Motors" in result["suggested_materials"]
    assert "Industrial Pumps" in result["suggested_materials"]
    assert "Bearings" in result["suggested_materials"]


def test_suggest_materials_singular_plural_and_custom() -> None:
    mats = suggest_materials(
        "We supply AC motor, gearbox, welding machine and custom valve",
        db_material_names=["Valves"],
    )
    assert "Industrial Motors" in mats
    assert "Gearboxes" in mats
    assert "Welding Machines" in mats
    assert "Valves" in mats


def test_merge_front_and_back_combines_materials_and_extra_mobile() -> None:
    front = extract_fields_from_lines(
        [
            _make_line("Kaveri Traders", conf=0.72, top=10, height=32),
            _make_line("Suresh Kumar", conf=0.85, top=50, height=20),
            _make_line("Proprietor", conf=0.85, top=75, height=16),
            _make_line("+91 98401 11223", conf=0.90, top=100, height=16),
        ],
        side="front",
    )
    back = extract_fields_from_lines(
        [
            _make_line("Kaveri Traders", conf=0.94, top=10, height=32),
            _make_line("94440 99887", conf=0.88, top=45, height=16),
            _make_line("Chennai, Tamil Nadu 600001", conf=0.91, top=75, height=16),
            _make_line("Hydraulic Equipment & Pneumatic Cylinders", conf=0.89, top=105, height=16),
        ],
        side="back",
    )

    merged = merge_front_back(front, back)
    mf = merged["fields"]

    assert mf["company_name"]["source"] == "back"
    assert mf["primary_mobile"]["value"] == "+91 98401 11223"
    assert mf["secondary_mobile"]["value"] == "94440 99887"
    assert mf["city"]["value"] == "Chennai"
    assert mf["state"]["value"] == "Tamil Nadu"
    assert mf["pin_code"]["value"] == "600001"
    assert "Hydraulic Equipment" in merged["suggested_materials"]
    assert "Pneumatic Equipment" in merged["suggested_materials"]


def test_image_validation_magic_bytes_and_size() -> None:
    buf = io.BytesIO()
    Image.new("RGB", (200, 120), color="white").save(buf, format="JPEG")
    valid_bytes = buf.getvalue()

    validated = validate_uploaded_image(valid_bytes, claimed_mime="image/jpeg", max_bytes=1024 * 1024)
    assert validated.extension == "jpg"
    assert validated.mime_type == "image/jpeg"

    with pytest.raises(ImageValidationError):
        validate_uploaded_image(b"not-an-image-at-all", claimed_mime="image/jpeg", max_bytes=1024 * 1024)

    with pytest.raises(ImageValidationError):
        validate_uploaded_image(valid_bytes, claimed_mime="image/jpeg", max_bytes=10)


class _FakeOCREngine(BaseOCREngine):
    engine_name = "fake-ocr"

    def extract_lines(self, image) -> list[OCRLine]:
        # Return richer lines on grayscale/binary pass to verify dual-pass selection
        is_binary = len(image.shape) == 2
        if not is_binary:
            return [_make_line("BHARAT", conf=0.40, top=10, height=30)]
        return [
            _make_line("BHARAT MOTORS PVT LTD", conf=0.94, top=10, height=34),
            _make_line("Anil Verma", conf=0.90, top=55, height=20),
            _make_line("Director", conf=0.88, top=80, height=16),
            _make_line("+91 98111 22334", conf=0.92, top=110, height=16),
            _make_line("sales@bharatmotors.in", conf=0.93, top=140, height=16),
            _make_line("Industrial Motors & Gearboxes, Pune 411001", conf=0.89, top=170, height=16),
        ]


def test_full_ocr_pipeline_on_sample_card_image() -> None:
    img = Image.new("RGB", (600, 320), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((30, 30), "BHARAT MOTORS PVT LTD", fill="black")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    res = run_ocr_on_card_side(buf.getvalue(), side="front", engine=_FakeOCREngine())
    assert res["engine"] == "fake-ocr"
    assert res["fields"]["company_name"]["value"] == "BHARAT MOTORS PVT LTD"
    assert res["fields"]["primary_contact_person"]["value"] == "Anil Verma"
    assert res["fields"]["city"]["value"] == "Pune"
    assert "Industrial Motors" in res["suggested_materials"]
    assert "Gearboxes" in res["suggested_materials"]


def test_lastech_engineering_solutions_actual_ocr_text() -> None:
    raw = """Company: LASTECH ENGINEERING SOLUTIONS
Address: No. 224, Mettu Street, Athur Village, Cheyyur Post, Arakkonam, Ranipet (Dt)
GSTIN/UIN: 33ASPPL3072N1ZA
State: Tamil Nadu
Email: lastechenggsolutions@gmail.com"""

    merged = parse_raw_text(raw)
    f = merged["fields"]

    assert f["company_name"]["value"] == "LASTECH ENGINEERING SOLUTIONS"
    assert f["gst_number"]["value"] == "33ASPPL3072N1ZA"
    assert f["state"]["value"] == "Tamil Nadu"
    assert f["district"]["value"] == "Ranipet"
    assert f["city"]["value"] == "Arakkonam"
    assert f["email"]["value"] == "lastechenggsolutions@gmail.com"
    assert "No. 224, Mettu Street" in f["full_address"]["value"]
    assert f["primary_mobile"]["value"] == ""
    assert f["secondary_mobile"]["value"] == ""


def test_lms_farm_fresh_card_with_thank_you_slogan() -> None:
    lines = [
        _make_line("L.M.S. FARM FRESH", conf=0.95, top=15, height=40),
        _make_line("Wholesale & Retail", conf=0.90, top=60, height=22),
        _make_line("Vegetables and Fruits", conf=0.91, top=90, height=22),
        _make_line("+91 98426 67055 / +91 97914 38886", conf=0.92, top=130, height=18),
        _make_line("80 Feet Road, Ramanathapuram,", conf=0.88, top=170, height=16),
        _make_line("Coimbatore - 641045", conf=0.90, top=195, height=16),
        _make_line("Thank You..", conf=0.96, top=260, height=42),
    ]

    res = extract_fields_from_lines(lines, side="front")
    merged = merge_front_back(res)
    s = merged["structured"]

    assert s["company_name"] == "L.M.S. FARM FRESH"
    assert s["contact_number"] == "+91 98426 67055"
    assert s["secondary_contact_number"] == "+91 97914 38886"
    assert s["email"] == ""
    assert s["gst_number"] == ""
    assert "80 Feet Road" in s["address"]
    assert "Ramanathapuram" in s["address"]
    assert merged["fields"]["city"]["value"] == "Coimbatore"
    assert merged["fields"]["pin_code"]["value"] == "641045"
    assert "Vegetables and Fruits" in s["material_supplier_type"]
    assert s["business_type"] == "Wholesale & Retail"
    assert merged["fields"]["city"]["value"] == "Coimbatore"
    assert merged["fields"]["pin_code"]["value"] == "641045"


def test_lms_farm_fresh_real_photo_layout_ignores_fresh_vegetables_slogan() -> None:
    lines = [
        _make_line("Fresh Vegetables..", conf=0.84, top=10, height=20),
        _make_line("Healthy Life..", conf=0.82, top=32, height=18),
        _make_line("L.M.S.", conf=0.92, top=60, height=34),
        _make_line("FARM FRESH", conf=0.94, top=98, height=40),
        _make_line("VEGETABLES AND FRUITS", conf=0.90, top=142, height=22),
        _make_line("Wholesale & Retail", conf=0.88, top=170, height=18),
        _make_line("+91 98426 67055", conf=0.91, top=20, height=16),
        _make_line("+91 97914 38886", conf=0.90, top=38, height=16),
        _make_line("80 Feet Road, Ramanathapuram,", conf=0.89, top=220, height=16),
        _make_line("Coimbatore - 641045", conf=0.91, top=240, height=16),
        _make_line("Thank You..!", conf=0.93, top=280, height=24),
    ]

    merged = merge_front_back(extract_fields_from_lines(lines, side="front"))
    s = merged["structured"]

    assert s["company_name"] == "L.M.S. FARM FRESH"
    assert s["contact_number"] == "+91 98426 67055"
    assert s["secondary_contact_number"] == "+91 97914 38886"
    assert "Vegetables and Fruits" in s["material_supplier_type"]


def test_strict_missing_fields_abc_enterprises() -> None:
    raw = """ABC Enterprises
9876543210
Chennai"""
    merged = parse_raw_text(raw)
    s = merged["structured"]

    assert s["company_name"] == "ABC Enterprises"
    assert s["contact_number"] == "9876543210"
    assert s["secondary_contact_number"] == ""
    assert s["email"] == ""
    assert s["gst_number"] == ""
    assert s["address"] == "Chennai"
    assert s["material_supplier_type"] == ""
    assert merged["suggested_materials"] == []
    assert merged["fields"]["business_category"]["value"] == ""


def test_multiline_company_name_with_interleaved_corner_phone() -> None:
    lines = [
        _make_line("L.M.S.", conf=0.95, top=50, height=44),
        _make_line("+91 98426 67055", conf=0.90, top=52, height=16),
        _make_line("FARM FRESH", conf=0.93, top=98, height=38),
        _make_line("VEGETABLES AND FRUITS", conf=0.90, top=145, height=20),
    ]
    merged = merge_front_back(extract_fields_from_lines(lines, side="front"))
    assert merged["structured"]["company_name"] == "L.M.S. FARM FRESH"


def test_standalone_labels_and_spaceless_designation_stay_separated() -> None:
    lines = [
        _make_line("JaganathanT", conf=0.90, top=40, height=28),
        _make_line("ManagingDirector", conf=0.88, top=75, height=20),
        _make_line("Phone", conf=0.91, top=120, height=15),
        _make_line("+123-456-7890", conf=0.85, top=138, height=15),
        _make_line("Email", conf=0.92, top=165, height=15),
        _make_line("jagan@realboxtech.com", conf=0.94, top=183, height=15),
        _make_line("Location", conf=0.91, top=210, height=15),
        _make_line("123,ZndfloorwestzeeSt", conf=0.84, top=228, height=15),
        _make_line("Mumbai-765432", conf=0.93, top=246, height=15),
    ]
    merged = merge_front_back(extract_fields_from_lines(lines, side="front"))
    f = merged["fields"]

    assert f["primary_contact_person"]["value"] == "Jaganathan T"
    assert f["designation"]["value"] == "Managing Director"
    assert f["email"]["value"] == "jagan@realboxtech.com"
    assert "123,ZndfloorwestzeeSt" in f["full_address"]["value"]
    assert "Location" not in f["full_address"]["value"]
    assert f["city"]["value"] == "Mumbai"
    assert f["pin_code"]["value"] == "765432"
    assert f["company_name"]["value"] == ""
