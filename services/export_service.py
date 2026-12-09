"""Streaming CSV and chunked Pandas/OpenPyXL XLSX export service."""

from __future__ import annotations

import csv
import io
import logging
from collections.abc import Iterator
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import Select

from database.db import db
from database.models import Supplier

logger = logging.getLogger(__name__)

EXPORT_COLUMNS: list[tuple[str, str]] = [
    ("company_name", "Company Name"),
    ("company_type", "Company Type"),
    ("primary_contact_person", "Primary Contact Person"),
    ("designation", "Designation"),
    ("primary_mobile", "Primary Mobile"),
    ("secondary_contact_person", "Secondary Contact Person"),
    ("secondary_mobile", "Secondary Mobile"),
    ("landline", "Landline"),
    ("all_phones", "All Phones"),
    ("gst_number", "GST Number"),
    ("email", "Email"),
    ("all_emails", "All Emails"),
    ("website", "Website"),
    ("full_address", "Full Address"),
    ("city", "City"),
    ("district", "District"),
    ("state", "State"),
    ("pin_code", "PIN Code"),
    ("main_category", "Main Category"),
    ("categories", "Business Categories"),
    ("materials", "Materials Supplied"),
    ("equipment_supplied", "Equipment Supplied"),
    ("notes", "Notes"),
    ("created_at", "Scanned On"),
]


def _sanitize_cell(value: str) -> str:
    """Guard against spreadsheet formula injection without altering +91 phone numbers."""
    if not value:
        return ""
    if value.startswith(("=", "@", "\t", "\r")):
        return f"'{value}"
    return value


def _contact_to_export_row(contact: Supplier) -> list[str]:
    data = contact.to_dict()
    row: list[str] = []
    for key, _ in EXPORT_COLUMNS:
        val = data.get(key)
        if isinstance(val, list):
            val_str = ", ".join(str(x) for x in val)
        else:
            val_str = str(val or "")
        row.append(_sanitize_cell(val_str))
    return row


def stream_contacts_csv(stmt: Select[tuple[Supplier]]) -> Iterator[str]:
    """Stream filtered suppliers as UTF-8 CSV in 500-row database chunks."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)

    yield "\ufeff"
    writer.writerow([label for _, label in EXPORT_COLUMNS])
    yield buffer.getvalue()
    buffer.seek(0)
    buffer.truncate(0)

    result = db.session.execute(stmt).scalars().yield_per(500)
    for contact in result:
        writer.writerow(_contact_to_export_row(contact))
        yield buffer.getvalue()
        buffer.seek(0)
        buffer.truncate(0)


def generate_contacts_xlsx(stmt: Select[tuple[Supplier]]) -> bytes:
    """Generate an XLSX workbook using Pandas and OpenPyXL in 500-row chunks."""
    rows: list[list[str]] = []
    headers = [label for _, label in EXPORT_COLUMNS]

    result = db.session.execute(stmt).scalars().yield_per(500)
    for contact in result:
        rows.append(_contact_to_export_row(contact))

    df = pd.DataFrame(rows, columns=headers)
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Suppliers")
        worksheet = writer.sheets["Suppliers"]
        for col_idx, header in enumerate(headers, start=1):
            max_len = max(
                [len(header)] + [len(str(row[col_idx - 1])) for row in rows[:200]]
            )
            worksheet.column_dimensions[
                worksheet.cell(row=1, column=col_idx).column_letter
            ].width = min(max_len + 4, 45)

    output.seek(0)
    return output.getvalue()


def build_export_filename(ext: str) -> str:
    """Generate a timestamped export filename."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"smartbiz_suppliers_{stamp}.{ext}"
