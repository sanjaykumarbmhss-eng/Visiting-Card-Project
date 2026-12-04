"""Train the custom scikit-learn visiting-card field classifier from CSV dataset or seed cards."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.ml_classifier import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    FieldClassifier,
    _build_feature_matrix,
    train_field_classifier,
)

# Realistic labeled visiting card lines grouped by card_id (never leaked across splits)
LABELED_CARDS: list[tuple[str, list[tuple[str, str, float]]]] = [
    ("card_01", [
        ("Apex Precision Engineering Pvt Ltd", "company_name", 1.0),
        ("Rajesh Sharma", "contact_person", 0.65),
        ("Managing Director", "other", 0.50),
        ("+91 98765 43210", "phone", 0.45),
        ("9820012345", "secondary_phone", 0.45),
        ("rajesh@apexprecision.in", "email", 0.45),
        ("Plot 42, MIDC Andheri East, Mumbai - 400093", "address", 0.45),
        ("GSTIN: 27AAPFU0939F1ZV", "gst", 0.45),
        ("Dealers in Industrial Motors & Bearings", "supplier_type", 0.45),
    ]),
    ("card_02", [
        ("SREE BALAJI ELECTRICALS", "company_name", 1.0),
        ("M. KARTHIK", "contact_person", 0.62),
        ("Proprietor", "other", 0.48),
        ("+91 98422 11223", "phone", 0.45),
        ("info@sreebalaji.co.in", "email", 0.45),
        ("No. 15, Cross Cut Road, Coimbatore - 641012", "address", 0.45),
        ("Electrical Components, Cables and Wires", "supplier_type", 0.45),
    ]),
    ("card_03", [
        ("Bharat Industrial Hardware & Tools", "company_name", 1.0),
        ("Suresh Nair", "contact_person", 0.60),
        ("9845098450", "phone", 0.45),
        ("sales@bharathardware.com", "email", 0.45),
        ("Peenya Industrial Area, Bengaluru 560058", "address", 0.45),
        ("Industrial Tools & Fasteners", "supplier_type", 0.45),
    ]),
    ("card_04", [
        ("Al Noor Automation Systems LLC", "company_name", 1.0),
        ("Tariq Al Mansoor", "contact_person", 0.62),
        ("Director", "other", 0.48),
        ("+971 50 456 7890", "phone", 0.45),
        ("tariq@alnoorauto.com", "email", 0.45),
        ("Automation Components & PLC Panels", "supplier_type", 0.45),
    ]),
    ("card_05", [
        ("Metro Cables & Wires Pvt Ltd", "company_name", 1.0),
        ("Anita Desai", "contact_person", 0.62),
        ("Partner", "other", 0.48),
        ("98400 55667", "phone", 0.45),
        ("(044) 2456 7890", "secondary_phone", 0.45),
        ("anita@metrocables.in", "email", 0.45),
        ("Guindy Industrial Estate, Chennai - 600032", "address", 0.45),
    ]),
    ("card_06", [
        ("Kaveri Hydraulics Pvt Ltd", "company_name", 1.0),
        ("Ramesh Babu", "contact_person", 0.60),
        ("General Manager", "other", 0.48),
        ("94431 22334", "phone", 0.45),
        ("No. 88, 2nd Floor, Sai Complex, Coimbatore - 641002", "address", 0.45),
        ("Hydraulic Equipment & Pneumatic Cylinders", "supplier_type", 0.45),
    ]),
    ("card_07", [
        ("National Bearing Suppliers", "company_name", 1.0),
        ("Vikram Patel", "contact_person", 0.62),
        ("98250 11111", "phone", 0.45),
        ("98250 22222", "secondary_phone", 0.45),
        ("Ahmedabad, Gujarat - 380015", "address", 0.45),
        ("SKF & FAG Ball Bearings", "supplier_type", 0.45),
    ]),
    ("card_08", [
        ("Prime Packaging Solutions", "company_name", 1.0),
        ("Neha Verma", "contact_person", 0.60),
        ("98111 22334", "phone", 0.45),
        ("contact@primepack.in", "email", 0.45),
        ("Plot 14, Sector 18, Gurugram - 122015", "address", 0.45),
        ("Corrugated Boxes & Packaging Materials", "supplier_type", 0.45),
    ]),
    ("card_09", [
        ("Vardhman Steels Pvt Ltd", "company_name", 1.0),
        ("Thank You..", "other", 0.42),
        ("Quality Is Our Motto!", "other", 0.42),
        ("98100 44556", "phone", 0.45),
        ("Chawri Bazar, Delhi - 110006", "address", 0.45),
        ("GSTIN: 07AAACV1234F1Z5", "gst", 0.45),
    ]),
    ("card_10", [
        ("Omega Automation Controls", "company_name", 1.0),
        ("Er. Praveen Kumar", "contact_person", 0.62),
        ("Chief Executive", "other", 0.48),
        ("98801 77889", "phone", 0.45),
        ("praveen@omegaauto.in", "email", 0.45),
        ("Industrial Sensors, PLC & VFD Drives", "supplier_type", 0.45),
    ]),
    ("card_11", [
        ("Zenith Polymers & Plastics", "company_name", 1.0),
        ("98980 65432", "phone", 0.45),
        ("98980 65433", "secondary_phone", 0.45),
        ("Surat, Gujarat - 395003", "address", 0.45),
        ("GSTIN: 24AABFZ9876K1Z2", "gst", 0.45),
    ]),
    ("card_12", [
        ("Shakti Pumps & Motors India", "company_name", 1.0),
        ("Manoj Tiwari", "contact_person", 0.60),
        ("98260 12345", "phone", 0.45),
        ("Indore, Madhya Pradesh - 452001", "address", 0.45),
        ("Submersible Pumps & AC Induction Motors", "supplier_type", 0.45),
    ]),
    ("card_13", [
        ("Arjun Welding & Fabrication Works", "company_name", 1.0),
        ("Arjun Singh", "contact_person", 0.60),
        ("98330 98765", "phone", 0.45),
        ("Thane, Maharashtra - 400601", "address", 0.45),
        ("MIG & TIG Welding Machines", "supplier_type", 0.45),
    ]),
    ("card_14", [
        ("SafeGuard Industrial PPE Agencies", "company_name", 1.0),
        ("Deepak Rao", "contact_person", 0.60),
        ("98490 54321", "phone", 0.45),
        ("Hyderabad, Telangana - 500001", "address", 0.45),
        ("Safety Equipment, Helmets & Gloves", "supplier_type", 0.45),
    ]),
    ("card_15", [
        ("L.M.S. FARM FRESH", "company_name", 1.0),
        ("Fresh Vegetables.. Healthy Life..", "other", 0.40),
        ("+91 98426 67055", "phone", 0.45),
        ("+91 97914 38886", "secondary_phone", 0.45),
        ("80 Feet Road, Ramanathapuram, Coimbatore - 641045", "address", 0.45),
        ("Vegetables and Fruits", "supplier_type", 0.45),
        ("Thank You..!", "other", 0.40),
    ]),
    ("card_16", [
        ("Delta Robotics Inc", "company_name", 1.0),
        ("John Miller", "contact_person", 0.62),
        ("VP Operations", "other", 0.48),
        ("+1 415 555 0199", "phone", 0.45),
        ("john@deltarobotics.io", "email", 0.45),
        ("www.deltarobotics.io", "other", 0.45),
    ]),
    ("card_17", [
        ("Cauvery Machinery Mart", "company_name", 1.0),
        ("K. Subramanian", "contact_person", 0.60),
        ("94421 33445", "phone", 0.45),
        ("Hosur, Krishnagiri Dist - 635109", "address", 0.45),
        ("Gearboxes & Mechanical Spare Parts", "supplier_type", 0.45),
    ]),
    ("card_18", [
        ("Lastech Engineering Solutions", "company_name", 1.0),
        ("S. Venkatesh", "contact_person", 0.62),
        ("Managing Partner", "other", 0.48),
        ("98401 44556", "phone", 0.45),
        ("sales@lastech.in", "email", 0.45),
        ("Ambattur Industrial Estate, Chennai - 600058", "address", 0.45),
        ("GSTIN: 33AABCL1234M1Z8", "gst", 0.45),
    ]),
]


def load_csv_split_samples(csv_path: Path) -> list[dict[str, Any]]:
    """Load line-level annotations from a SmartBiz CSV split and compute card-grouped context."""
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip()
            card_id = (row.get("card_id") or "").strip()
            side = (row.get("side") or "front").strip()
            if not text or not label or not card_id:
                continue
            grouped[(card_id, side)].append(
                {
                    "card_id": card_id,
                    "side": side,
                    "text": text,
                    "label": label,
                    "source": (row.get("source") or "unknown").strip(),
                }
            )

    samples: list[dict[str, Any]] = []
    for (card_id, _side), rows in grouped.items():
        total = len(rows)
        for idx, item in enumerate(rows):
            lbl = item["label"]
            rel_h = 1.0 if lbl == "company_name" else (0.65 if lbl == "contact_person" else 0.45)
            samples.append(
                {
                    "card_id": card_id,
                    "text": item["text"],
                    "label": lbl,
                    "rel_top": idx / float(max(1, total - 1)),
                    "rel_height": rel_h,
                    "line_idx": idx,
                    "total_lines": total,
                    "prev_text": rows[idx - 1]["text"] if idx > 0 else "",
                    "next_text": rows[idx + 1]["text"] if idx + 1 < total else "",
                }
            )
    return samples


def train_on_pre_split_csvs(
    dataset_dir: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train on train.csv, tune C on validation.csv, refit on train+val, and evaluate on test.csv."""
    train_samples = load_csv_split_samples(dataset_dir / "train.csv")
    val_samples = load_csv_split_samples(dataset_dir / "validation.csv")
    test_samples = load_csv_split_samples(dataset_dir / "test.csv")

    x_train, y_train, vec, scaler = _build_feature_matrix(train_samples, fit=True)
    x_val, y_val, _, _ = _build_feature_matrix(val_samples, vec, scaler, fit=False)

    best_c = 2.0
    best_val_acc = -1.0
    for c_val in (0.5, 1.0, 2.0, 4.0):
        cand = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=c_val,
            random_state=random_state,
        )
        cand.fit(x_train, y_train)
        val_acc = float(accuracy_score(y_val, cand.predict(x_val)))
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_c = c_val

    train_val = train_samples + val_samples
    x_tv, y_tv, vec_final, scaler_final = _build_feature_matrix(train_val, fit=True)
    x_test, y_test, _, _ = _build_feature_matrix(test_samples, vec_final, scaler_final, fit=False)

    clf_final = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        C=best_c,
        random_state=random_state,
    )
    clf_final.fit(x_tv, y_tv)
    y_pred = clf_final.predict(x_test)

    test_acc = float(accuracy_score(y_test, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "vectorizer": vec_final,
        "scaler": scaler_final,
        "classifier": clf_final,
        "best_c": best_c,
        "val_accuracy": round(best_val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_f1_weighted": round(float(f1), 4),
    }
    joblib.dump(bundle, model_path)
    FieldClassifier.reset_cache()

    return {
        "dataset_dir": str(dataset_dir),
        "model_path": str(model_path),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "test_samples": len(test_samples),
        "train_cards": len({s["card_id"] for s in train_samples}),
        "val_cards": len({s["card_id"] for s in val_samples}),
        "test_cards": len({s["card_id"] for s in test_samples}),
        "best_c": best_c,
        "val_accuracy": round(best_val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_precision_weighted": round(float(prec), 4),
        "test_recall_weighted": round(float(rec), 4),
        "test_f1_weighted": round(float(f1), 4),
        "per_class": report,
    }


def build_training_samples(include_db_corrections: bool = True) -> list[dict[str, Any]]:
    """Convert grouped card fixtures and verified DB corrections into line samples."""
    samples: list[dict[str, Any]] = []
    for card_id, lines in LABELED_CARDS:
        total = len(lines)
        for idx, (text, label, rel_h) in enumerate(lines):
            samples.append(
                {
                    "card_id": card_id,
                    "text": text,
                    "label": label,
                    "rel_top": idx / float(max(1, total - 1)),
                    "rel_height": rel_h,
                    "line_idx": idx,
                    "total_lines": total,
                    "prev_text": lines[idx - 1][0] if idx > 0 else "",
                    "next_text": lines[idx + 1][0] if idx + 1 < total else "",
                }
            )

    if include_db_corrections:
        try:
            from app import create_app
            from database.db import db
            from database.models import VerifiedCorrection

            app = create_app()
            with app.app_context():
                rows = db.session.query(VerifiedCorrection).all()
                field_map = {
                    "company_name": "company_name",
                    "primary_contact_person": "contact_person",
                    "primary_mobile": "phone",
                    "secondary_mobile": "secondary_phone",
                    "email": "email",
                    "gst_number": "gst",
                    "full_address": "address",
                    "equipment_supplied": "supplier_type",
                }
                for row in rows:
                    label = field_map.get(row.field_name)
                    if label and row.corrected_value:
                        samples.append(
                            {
                                "card_id": f"verified_{row.contact_id or row.id}",
                                "text": row.corrected_value,
                                "label": label,
                                "rel_top": 0.5,
                                "rel_height": 0.6,
                                "line_idx": 0,
                                "total_lines": 5,
                                "prev_text": "",
                                "next_text": "",
                            }
                        )
        except Exception as exc:
            print(f"[train_ml_model] Skipping DB corrections ({exc})")

    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SmartBiz ML field classifier.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional directory containing train.csv, validation.csv, and test.csv.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Output path for trained joblib model.",
    )
    args = parser.parse_args()

    if args.dataset_dir:
        metrics = train_on_pre_split_csvs(args.dataset_dir, model_path=args.model_path)
    else:
        samples = build_training_samples(include_db_corrections=True)
        metrics = train_field_classifier(samples, model_path=args.model_path)

    print(json.dumps({k: v for k, v in metrics.items() if k != "per_class"}, indent=2))
    if "per_class" in metrics:
        print("=== Per-Class Test Metrics ===")
        for cls_name, vals in metrics["per_class"].items():
            if isinstance(vals, dict) and cls_name not in ("macro avg", "weighted avg"):
                print(
                    f"  {cls_name:18s} | P={vals['precision']:.4f} R={vals['recall']:.4f} F1={vals['f1-score']:.4f} (n={int(vals['support'])})"
                )


if __name__ == "__main__":
    main()
