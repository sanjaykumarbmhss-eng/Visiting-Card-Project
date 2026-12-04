"""Download 60 train / 20 valid / 20 test cards from business-cards.ndjson, crop, and run RapidOCR."""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.ocr_service import OCRExtractionError, RapidOCREngine, run_ocr_on_card_side  # noqa: E402


def _download_and_crop(item: dict[str, Any], out_path: Path) -> bytes | None:
    if out_path.is_file():
        return out_path.read_bytes()
    url = item["url"]
    req = urllib.request.Request(url, headers={"User-Agent": "SmartBiz-DatasetLoader/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read()
        with Image.open(io.BytesIO(raw)) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
            w, h = pil_img.size
            boxes = (item.get("annotations") or {}).get("boxes") or []
            if boxes:
                _, cx, cy, bw, bh = boxes[0]
                pad = 0.03
                x1 = max(0, int((cx - bw / 2 - pad) * w))
                y1 = max(0, int((cy - bh / 2 - pad) * h))
                x2 = min(w, int((cx + bw / 2 + pad) * w))
                y2 = min(h, int((cy + bh / 2 + pad) * h))
                if x2 - x1 > 80 and y2 - y1 > 50:
                    pil_img = pil_img.crop((x1, y1, x2, y2))
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=92)
            cropped_bytes = buf.getvalue()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(cropped_bytes)
        return cropped_bytes
    except Exception as exc:
        print(f"[download_failed] {item.get('file')}: {exc}")
        return None


def _map_line_to_label(line_text: str, fields: dict[str, dict[str, Any]]) -> str:
    txt = line_text.strip()
    if not txt:
        return "other"
    lower = txt.lower()
    checks = [
        ("email", "email"),
        ("website", "website"),
        ("gst_number", "gst"),
        ("primary_mobile", "phone"),
        ("secondary_mobile", "secondary_phone"),
        ("designation", "designation"),
        ("primary_contact_person", "contact_person"),
        ("company_name", "company_name"),
        ("equipment_supplied", "supplier_type"),
    ]
    for f_key, label in checks:
        val = (fields.get(f_key) or {}).get("value", "").strip()
        if val and (val.lower() in lower or lower in val.lower()):
            return label
    addr = (fields.get("full_address") or {}).get("value", "").strip().lower()
    if addr and len(txt) >= 4 and lower in addr:
        return "address"
    return "other"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ndjson", type=Path, required=True)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "business_cards_100",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.ndjson.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][1:]

    train_pool = [r for r in rows if r.get("split") == "train"]
    val_pool = [r for r in rows if r.get("split") == "val"]

    rng = random.Random(args.seed)
    rng.shuffle(train_pool)
    rng.shuffle(val_pool)

    splits: dict[str, list[dict[str, Any]]] = {
        "train": train_pool[:60],
        "validation": val_pool[:20],
        "test": val_pool[20:40],
    }

    engine = RapidOCREngine()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict[str, int]] = {}
    for split_name, items in splits.items():
        img_dir = args.out_dir / "images" / split_name
        downloaded: dict[int, bytes] = {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = {
                pool.submit(_download_and_crop, it, img_dir / f"{split_name}_{idx:03d}.jpg"): idx
                for idx, it in enumerate(items)
            }
            for fut in as_completed(futs):
                idx = futs[fut]
                data = fut.result()
                if data:
                    downloaded[idx] = data

        line_rows: list[list[Any]] = []
        card_rows: list[list[Any]] = []
        ocr_ok = 0

        for idx, it in enumerate(items):
            card_id = f"bc_{split_name}_{idx:03d}"
            img_bytes = downloaded.get(idx)
            if not img_bytes:
                continue
            try:
                res = run_ocr_on_card_side(img_bytes, side="front", engine=engine)
                ocr_ok += 1
            except OCRExtractionError:
                continue

            fields = res["fields"]
            for ln in res.get("ocr_lines", []):
                lbl = _map_line_to_label(ln["text"], fields)
                line_rows.append(
                    [
                        card_id,
                        "front",
                        ln["text"],
                        lbl,
                        ln["confidence"],
                        "ultralytics_ndjson",
                        "False",
                        split_name,
                    ]
                )

            card_rows.append(
                [
                    card_id,
                    it.get("file", ""),
                    (fields.get("company_name") or {}).get("value", ""),
                    (fields.get("primary_contact_person") or {}).get("value", ""),
                    (fields.get("designation") or {}).get("value", ""),
                    (fields.get("primary_mobile") or {}).get("value", ""),
                    (fields.get("secondary_mobile") or {}).get("value", ""),
                    (fields.get("email") or {}).get("value", ""),
                    (fields.get("website") or {}).get("value", ""),
                    (fields.get("gst_number") or {}).get("value", ""),
                    (fields.get("full_address") or {}).get("value", ""),
                    (fields.get("equipment_supplied") or {}).get("value", ""),
                    res.get("winning_pass", ""),
                    res.get("raw_text", "").replace("\n", " | "),
                ]
            )

        with open(args.out_dir / f"{split_name}.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["card_id", "side", "text", "label", "ocr_confidence", "source", "verified", "split"])
            w.writerows(line_rows)

        with open(args.out_dir / f"{split_name}_cards.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow([
                "card_id", "file", "company_name", "contact_person", "designation",
                "phone", "secondary_phone", "email", "website", "gst", "address",
                "supplier_type", "winning_pass", "raw_text",
            ])
            w.writerows(card_rows)

        summary[split_name] = {
            "requested": len(items),
            "downloaded": len(downloaded),
            "ocr_ok": ocr_ok,
            "lines": len(line_rows),
        }

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
