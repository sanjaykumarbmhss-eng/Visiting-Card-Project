"""Standalone CLI script to verify the SmartBiz OCR pipeline on local card images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from services.image_service import validate_uploaded_image
from services.ocr_service import merge_front_back, run_ocr_on_card_side


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run SmartBiz preprocessing + EasyOCR + Indian field extraction on a card image."
    )
    parser.add_argument("front", help="Path to front visiting card image")
    parser.add_argument("--back", help="Optional path to back visiting card image", default=None)
    args = parser.parse_args()

    front_path = Path(args.front)
    if not front_path.exists():
        print(f"Error: Front image not found: {front_path}", file=sys.stderr)
        return 1

    front_bytes = front_path.read_bytes()
    validate_uploaded_image(front_bytes, max_bytes=10 * 1024 * 1024)
    front_res = run_ocr_on_card_side(front_bytes, side="front")

    back_res = None
    if args.back:
        back_path = Path(args.back)
        if not back_path.exists():
            print(f"Error: Back image not found: {back_path}", file=sys.stderr)
            return 1
        back_bytes = back_path.read_bytes()
        validate_uploaded_image(back_bytes, max_bytes=10 * 1024 * 1024)
        back_res = run_ocr_on_card_side(back_bytes, side="back")

    merged = merge_front_back(front_res, back_res)
    print(json.dumps(merged, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
