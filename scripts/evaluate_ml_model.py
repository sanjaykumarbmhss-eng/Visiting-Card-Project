"""Evaluate the custom ML field classifier and end-to-end SmartBiz card field extraction."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_ml_model import build_training_samples, load_csv_split_samples  # noqa: E402
from services.ml_classifier import DEFAULT_MODEL_PATH, evaluate_field_classifier  # noqa: E402
from services.ocr_service import OCRLine, extract_fields_from_lines  # noqa: E402
from tests.test_ocr_accuracy_20_cards import CARD_FIXTURES  # noqa: E402


def evaluate_end_to_end_cards() -> dict[str, float]:
    total_expected = 0
    exact_matches = 0
    predicted_non_empty = 0
    true_positives = 0

    for _, raw_text, expected in CARD_FIXTURES:
        lines = [
            OCRLine(
                text=ln.strip(),
                confidence=0.90,
                bbox=[[10.0, i * 28.0], [300.0, i * 28.0], [300.0, i * 28.0 + 20.0], [10.0, i * 28.0 + 20.0]],
                height=20.0,
                top=i * 28.0,
                left=10.0,
                reading_order=i,
                source="front",
            )
            for i, ln in enumerate(raw_text.splitlines())
            if ln.strip()
        ]
        res = extract_fields_from_lines(lines, side="front")
        fields = res["fields"]

        for key, exp_val in expected.items():
            total_expected += 1
            pred_val = (fields.get(key) or {}).get("value", "")
            if pred_val:
                predicted_non_empty += 1
            if pred_val == exp_val:
                exact_matches += 1
                true_positives += 1

    precision = true_positives / float(max(1, predicted_non_empty))
    recall = true_positives / float(max(1, total_expected))
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "cards_evaluated": len(CARD_FIXTURES),
        "total_expected_fields": total_expected,
        "exact_matches": exact_matches,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "exact_match_accuracy": round(exact_matches / float(max(1, total_expected)), 4),
    }


def evaluate_csv_dataset_cards(dataset_dir: Path) -> dict[str, object]:
    """Evaluate end-to-end extraction on test_cards.csv using lines from test.csv."""
    lines_by_card: dict[str, list[str]] = defaultdict(list)
    with open(dataset_dir / "test.csv", "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            cid = (row.get("card_id") or "").strip()
            txt = (row.get("text") or "").strip()
            if cid and txt:
                lines_by_card[cid].append(txt)

    field_map = {
        "company_name": "company_name",
        "contact_person": "primary_contact_person",
        "designation": "designation",
        "phone": "primary_mobile",
        "secondary_phone": "secondary_mobile",
        "email": "email",
        "gst": "gst_number",
        "address": "full_address",
        "website": "website",
    }

    per_field = {k: {"expected": 0, "exact": 0} for k in field_map}
    total_cards = 0
    total_expected = 0
    total_exact = 0

    with open(dataset_dir / "test_cards.csv", "r", encoding="utf-8", newline="") as fh:
        for card in csv.DictReader(fh):
            cid = (card.get("card_id") or "").strip()
            raw_lines = lines_by_card.get(cid, [])
            if not raw_lines:
                continue
            total_cards += 1
            ocr_lines = [
                OCRLine(
                    text=ln,
                    confidence=0.90,
                    bbox=[[10.0, i * 28.0], [300.0, i * 28.0], [300.0, i * 28.0 + 20.0], [10.0, i * 28.0 + 20.0]],
                    height=30.0 if i == 0 else 18.0,
                    top=i * 28.0,
                    left=10.0,
                    reading_order=i,
                    source="front",
                )
                for i, ln in enumerate(raw_lines)
            ]
            fields = extract_fields_from_lines(ocr_lines, side="front")["fields"]
            for csv_col, ext_key in field_map.items():
                exp_val = (card.get(csv_col) or "").strip()
                if not exp_val:
                    continue
                per_field[csv_col]["expected"] += 1
                total_expected += 1
                pred_val = (fields.get(ext_key) or {}).get("value", "").strip()
                if csv_col == "website":
                    exp_norm = exp_val.lower().removeprefix("www.")
                    if pred_val.lower() == exp_norm:
                        per_field[csv_col]["exact"] += 1
                        total_exact += 1
                elif pred_val == exp_val:
                    per_field[csv_col]["exact"] += 1
                    total_exact += 1

    return {
        "cards_evaluated": total_cards,
        "total_expected_fields": total_expected,
        "exact_matches": total_exact,
        "overall_exact_match_accuracy": round(total_exact / float(max(1, total_expected)), 4),
        "per_field_accuracy": {
            k: {
                "expected": v["expected"],
                "exact": v["exact"],
                "accuracy": round(v["exact"] / float(max(1, v["expected"])), 4),
            }
            for k, v in per_field.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SmartBiz ML & extraction accuracy.")
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    if args.dataset_dir:
        test_samples = load_csv_split_samples(args.dataset_dir / "test.csv")
        ml_metrics = evaluate_field_classifier(test_samples, model_path=args.model_path)
        print("=== Custom ML Line Classifier (test.csv) ===")
        print(json.dumps({k: v for k, v in ml_metrics.items() if k != "per_class"}, indent=2))
        print("=== End-to-End Card Extraction (test_cards.csv) ===")
        print(json.dumps(evaluate_csv_dataset_cards(args.dataset_dir), indent=2))
    else:
        samples = build_training_samples(include_db_corrections=False)
        ml_metrics = evaluate_field_classifier(samples, model_path=args.model_path)
        e2e_metrics = evaluate_end_to_end_cards()
        print("=== Custom ML Line Classifier Metrics ===")
        print(json.dumps({k: v for k, v in ml_metrics.items() if k != "per_class"}, indent=2))
        print("=== End-to-End 22-Card Extraction Metrics ===")
        print(json.dumps(e2e_metrics, indent=2))


if __name__ == "__main__":
    main()
