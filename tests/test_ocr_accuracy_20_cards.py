"""Comprehensive 22-card OCR accuracy, validation, front/back merge, and bulk queue tests."""

from __future__ import annotations

import pytest

from services.ocr_service import (
    OCRLine,
    extract_fields_from_lines,
    merge_front_back,
    parse_raw_text,
    validate_email,
    validate_gstin_detailed,
    validate_website,
)


def _lines_from_text(text: str, conf: float = 0.90) -> list[OCRLine]:
    return [
        OCRLine(
            text=ln.strip(),
            confidence=conf,
            bbox=[[10.0, idx * 28.0], [300.0, idx * 28.0], [300.0, idx * 28.0 + 20.0], [10.0, idx * 28.0 + 20.0]],
            height=20.0,
            top=idx * 28.0,
            left=10.0,
            reading_order=idx,
            source="front",
        )
        for idx, ln in enumerate(text.splitlines())
        if ln.strip()
    ]


CARD_FIXTURES: list[tuple[str, str, dict[str, str]]] = [
    (
        "01_apex_pvt_ltd",
        """Apex Precision Engineering Pvt Ltd
Rajesh Sharma
Managing Director
M: +91 98765 43210 / 9820012345
Tel: 022-24567890
Email: RAJESH@ApexPrecision.in
Web: www.apexprecision.in/
Plot 42, MIDC Andheri East
Mumbai, Maharashtra - 400093
GSTIN: 27AAPFU0939F1ZV""",
        {
            "company_name": "Apex Precision Engineering Pvt Ltd",
            "primary_contact_person": "Rajesh Sharma",
            "designation": "Managing Director",
            "primary_mobile": "+91 98765 43210",
            "secondary_mobile": "9820012345",
            "landline": "022-24567890",
            "email": "rajesh@apexprecision.in",
            "website": "apexprecision.in",
            "city": "Mumbai",
            "state": "Maharashtra",
            "pin_code": "400093",
            "gst_number": "27AAPFU0939F1ZV",
        },
    ),
    (
        "02_all_caps_person_and_initials",
        """SREE BALAJI ELECTRICALS
M. KARTHIK
Proprietor
+91 98422 11223
info@sreebalaji.co.in
No. 15, Cross Cut Road
Gandhipuram
Coimbatore, Tamil Nadu - 641012""",
        {
            "company_name": "SREE BALAJI ELECTRICALS",
            "primary_contact_person": "M. KARTHIK",
            "designation": "Proprietor",
            "primary_mobile": "+91 98422 11223",
            "email": "info@sreebalaji.co.in",
            "city": "Coimbatore",
            "state": "Tamil Nadu",
            "pin_code": "641012",
        },
    ),
    (
        "03_inline_name_designation_pipe",
        """Bharat Industrial Hardware & Tools
Suresh Nair | Sales Manager
9845098450
sales@bharathardware.com
Peenya Industrial Area, Bengaluru 560058""",
        {
            "company_name": "Bharat Industrial Hardware & Tools",
            "primary_contact_person": "Suresh Nair",
            "designation": "Sales Manager",
            "primary_mobile": "9845098450",
            "email": "sales@bharathardware.com",
            "city": "Bengaluru",
            "pin_code": "560058",
        },
    ),
    (
        "04_international_dubai_number",
        """Al Noor Automation Systems LLC
Tariq Al Mansoor
Director
+971 50 456 7890
tariq@alnoorauto.com
www.alnoorauto.com""",
        {
            "company_name": "Al Noor Automation Systems LLC",
            "primary_contact_person": "Tariq Al Mansoor",
            "designation": "Director",
            "primary_mobile": "+971 50 456 7890",
            "email": "tariq@alnoorauto.com",
            "website": "alnoorauto.com",
        },
    ),
    (
        "05_international_us_number",
        """Delta Robotics Inc
John Miller
VP Operations
+1 415 555 0199
john@deltarobotics.io
https://www.deltarobotics.io""",
        {
            "company_name": "Delta Robotics Inc",
            "primary_contact_person": "John Miller",
            "designation": "VP Operations",
            "primary_mobile": "+1 415 555 0199",
            "email": "john@deltarobotics.io",
            "website": "deltarobotics.io",
        },
    ),
    (
        "06_std_landline_parentheses",
        """Metro Cables & Wires Pvt Ltd
Anita Desai
Partner
(044) 2456 7890
98400 55667
anita@metrocables.in
Guindy Industrial Estate, Chennai - 600032""",
        {
            "company_name": "Metro Cables & Wires Pvt Ltd",
            "primary_contact_person": "Anita Desai",
            "designation": "Partner",
            "primary_mobile": "98400 55667",
            "landline": "(044) 2456 7890",
            "city": "Chennai",
            "pin_code": "600032",
        },
    ),
    (
        "07_multiline_address_bridging",
        """Kaveri Hydraulics Pvt Ltd
Ramesh Babu
General Manager
94431 22334
No. 88, 2nd Floor, Sai Complex
RS Puram
Coimbatore - 641002""",
        {
            "company_name": "Kaveri Hydraulics Pvt Ltd",
            "primary_contact_person": "Ramesh Babu",
            "designation": "General Manager",
            "primary_mobile": "94431 22334",
            "city": "Coimbatore",
            "pin_code": "641002",
        },
    ),
    (
        "08_three_phone_numbers_preserved",
        """National Bearing Suppliers
Vikram Patel
98250 11111
98250 22222
98250 33333
Ahmedabad, Gujarat - 380015""",
        {
            "company_name": "National Bearing Suppliers",
            "primary_contact_person": "Vikram Patel",
            "primary_mobile": "98250 11111",
            "secondary_mobile": "98250 22222",
            "city": "Ahmedabad",
            "state": "Gujarat",
            "pin_code": "380015",
        },
    ),
    (
        "09_explicit_company_and_address_labels",
        """Company Name: Prime Packaging Solutions
Address: Plot 14, Sector 18, Gurugram, Haryana - 122015
Phone: 98111 22334
Email: contact@primepack.in""",
        {
            "company_name": "Prime Packaging Solutions",
            "primary_mobile": "98111 22334",
            "email": "contact@primepack.in",
            "city": "Gurugram",
            "state": "Haryana",
            "pin_code": "122015",
        },
    ),
    (
        "10_slogan_ignored_not_company",
        """Quality Is Our Motto!
Thank You..
Vardhman Steels Pvt Ltd
98100 44556
Delhi - 110006""",
        {
            "company_name": "Vardhman Steels Pvt Ltd",
            "primary_mobile": "98100 44556",
            "city": "Delhi",
            "pin_code": "110006",
        },
    ),
    (
        "11_honorific_contact_person",
        """Omega Automation Controls
Er. Praveen Kumar
Chief Executive
98801 77889
praveen@omegaauto.in""",
        {
            "company_name": "Omega Automation Controls",
            "primary_contact_person": "Er. Praveen Kumar",
            "designation": "Chief Executive",
            "primary_mobile": "98801 77889",
            "email": "praveen@omegaauto.in",
        },
    ),
    (
        "12_website_with_ocr_spaces",
        """Zenith Polymers & Plastics
98980 65432
Web: www. zenithpolymers .com
Surat, Gujarat - 395003""",
        {
            "company_name": "Zenith Polymers & Plastics",
            "primary_mobile": "98980 65432",
            "website": "zenithpolymers.com",
            "city": "Surat",
            "state": "Gujarat",
            "pin_code": "395003",
        },
    ),
    (
        "13_email_domain_not_used_as_company",
        """9876543210
hello@randomdomain.in""",
        {
            "primary_mobile": "9876543210",
            "email": "hello@randomdomain.in",
        },
    ),
    (
        "14_pumps_and_motors_category",
        """Shakti Pumps & Motors India
98260 12345
Indore, Madhya Pradesh - 452001""",
        {
            "company_name": "Shakti Pumps & Motors India",
            "primary_mobile": "98260 12345",
            "city": "Indore",
            "state": "Madhya Pradesh",
            "pin_code": "452001",
        },
    ),
    (
        "15_welding_fabrication_supplier",
        """Arjun Welding & Fabrication Works
Arjun Singh
98330 98765
Thane, Maharashtra - 400601""",
        {
            "company_name": "Arjun Welding & Fabrication Works",
            "primary_contact_person": "Arjun Singh",
            "primary_mobile": "98330 98765",
            "city": "Thane",
            "state": "Maharashtra",
            "pin_code": "400601",
        },
    ),
    (
        "16_safety_ppe_supplier",
        """SafeGuard Industrial PPE Agencies
98490 54321
Hyderabad, Telangana - 500001""",
        {
            "company_name": "SafeGuard Industrial PPE Agencies",
            "primary_mobile": "98490 54321",
            "city": "Hyderabad",
            "state": "Telangana",
            "pin_code": "500001",
        },
    ),
    (
        "17_zero_prefix_mobile",
        """Kiran Traders
09840123456
Madurai - 625001""",
        {
            "company_name": "Kiran Traders",
            "primary_mobile": "09840123456",
            "city": "Madurai",
            "pin_code": "625001",
        },
    ),
    (
        "18_pincode_not_confused_with_phone",
        """Sunrise Agro Exports
98140 22334
Ludhiana, Punjab - 141001""",
        {
            "company_name": "Sunrise Agro Exports",
            "primary_mobile": "98140 22334",
            "city": "Ludhiana",
            "state": "Punjab",
            "pin_code": "141001",
        },
    ),
    (
        "19_district_extraction",
        """Cauvery Machinery Mart
94421 33445
Hosur, Krishnagiri Dist - 635109""",
        {
            "company_name": "Cauvery Machinery Mart",
            "primary_mobile": "94421 33445",
            "city": "Hosur",
            "district": "Krishnagiri",
            "pin_code": "635109",
        },
    ),
    (
        "20_missing_fields_stay_empty",
        """ABC Enterprises
9876543210
Chennai""",
        {
            "company_name": "ABC Enterprises",
            "primary_mobile": "9876543210",
            "city": "Chennai",
        },
    ),
    (
        "21_invalid_gstin_preserved_for_review",
        """Star Metals Industries
98220 77665
GSTIN: 27AAPFU0939F1Z0""",
        {
            "company_name": "Star Metals Industries",
            "primary_mobile": "98220 77665",
            "gst_number": "27AAPFU0939F1Z0",
        },
    ),
    (
        "22_uk_international_number",
        """Thames Engineering Services Ltd
Oliver Grant
Director
+44 20 7946 0958
oliver@thameseng.co.uk""",
        {
            "company_name": "Thames Engineering Services Ltd",
            "primary_contact_person": "Oliver Grant",
            "designation": "Director",
            "primary_mobile": "+44 20 7946 0958",
            "email": "oliver@thameseng.co.uk",
        },
    ),
]


@pytest.mark.parametrize("case_id,raw_text,expected", CARD_FIXTURES, ids=[c[0] for c in CARD_FIXTURES])
def test_22_visiting_card_fixtures(case_id: str, raw_text: str, expected: dict[str, str]) -> None:
    lines = _lines_from_text(raw_text)
    res = extract_fields_from_lines(lines, side="front")
    fields = res["fields"]
    for key, val in expected.items():
        assert fields.get(key, {}).get("value") == val, f"[{case_id}] field={key}"


def test_multiline_address_bridging_includes_middle_locality() -> None:
    res = parse_raw_text(
        "Kaveri Hydraulics Pvt Ltd\nNo. 88, 2nd Floor, Sai Complex\nRS Puram\nCoimbatore - 641002"
    )
    addr = res["fields"]["full_address"]["value"]
    assert "No. 88, 2nd Floor, Sai Complex" in addr
    assert "RS Puram" in addr
    assert res["fields"]["city"]["value"] == "Coimbatore"
    assert res["fields"]["pin_code"]["value"] == "641002"


def test_three_phones_preserve_additional_numbers() -> None:
    res = parse_raw_text("National Bearing Suppliers\n98250 11111\n98250 22222\n98250 33333")
    assert res["fields"]["primary_mobile"]["value"] == "98250 11111"
    assert res["fields"]["secondary_mobile"]["value"] == "98250 22222"
    assert "98250 33333" in res["additional_phones"]


def test_email_domain_not_invented_as_company_name() -> None:
    res = parse_raw_text("9876543210\nhello@randomdomain.in")
    assert res["fields"]["company_name"]["value"] == ""
    assert res["fields"]["company_name"]["validation_status"] == "not_detected"


def test_gstin_detailed_validation_states_and_invalid_preserved() -> None:
    valid_check = validate_gstin_detailed("27AAPFU0939F1ZV")
    assert valid_check["is_valid"] is True
    assert valid_check["status"] == "valid"

    bad_state = validate_gstin_detailed("90AAPFU0939F1ZV")
    assert bad_state["is_valid"] is False
    assert bad_state["valid_state_code"] is False

    bad_checksum = validate_gstin_detailed("27AAPFU0939F1Z0")
    assert bad_checksum["is_valid"] is False
    assert bad_checksum["valid_checksum"] is False

    parsed = parse_raw_text("Star Metals Industries\nGSTIN: 27AAPFU0939F1Z0")
    assert parsed["fields"]["gst_number"]["value"] == "27AAPFU0939F1Z0"
    assert parsed["fields"]["gst_number"]["validation_status"] == "invalid"


def test_email_and_website_validators() -> None:
    assert validate_email("user@company.in")[0] is True
    assert validate_email("bad..email@company.in")[0] is False
    assert validate_website("www.example.com/")[0] is True
    assert validate_website("bad")[0] is False


def test_front_back_merge_prefers_valid_and_records_conflicts() -> None:
    front = extract_fields_from_lines(
        _lines_from_text("Alpha Traders\nGSTIN: 27AAPFU0939F1Z0\n98100 11111", conf=0.95),
        side="front",
    )
    back = extract_fields_from_lines(
        _lines_from_text("Alpha Traders Pvt Ltd\nGSTIN: 27AAPFU0939F1ZV\n98100 22222", conf=0.80),
        side="back",
    )
    merged = merge_front_back(front, back)
    assert merged["fields"]["gst_number"]["value"] == "27AAPFU0939F1ZV"
    assert merged["fields"]["gst_number"]["validation_status"] == "valid"
    assert merged["fields"]["gst_number"]["source"] == "back"
    assert "company_name" in merged["conflicts"]
    assert "gst_number" in merged["conflicts"]


def test_blurry_low_confidence_card_preserves_ocr_confidence() -> None:
    lines = _lines_from_text("Apex Engineering Pvt Ltd\n9876543210", conf=0.42)
    res = extract_fields_from_lines(lines, side="front")
    assert res["fields"]["company_name"]["ocr_confidence"] == 0.42
    assert res["fields"]["company_name"]["confidence"] == 0.42
