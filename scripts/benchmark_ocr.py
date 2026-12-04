"""Optional OCR engine benchmark (RapidOCR vs EasyOCR vs PaddleOCR if installed)."""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.ocr_service import EasyOCREngine, PaddleOCREngine, RapidOCREngine, run_ocr_on_card_side  # noqa: E402


def _render_sample_card() -> bytes:
    img = Image.new("RGB", (900, 500), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    lines = [
        "Apex Precision Engineering Pvt Ltd",
        "Rajesh Sharma - Managing Director",
        "Mob: +91 98765 43210",
        "Email: rajesh@apexprecision.in",
        "Plot 42, MIDC Andheri East, Mumbai - 400093",
        "GSTIN: 27AAPFU0939F1ZV",
    ]
    for i, txt in enumerate(lines):
        draw.text((40, 40 + i * 65), txt, fill=(15, 15, 15))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def main() -> None:
    sample_bytes = _render_sample_card()
    engines = [("rapidocr", RapidOCREngine)]
    if PaddleOCREngine.is_available():
        engines.append(("paddleocr", PaddleOCREngine))
    else:
        print("paddleocr: not installed (optional)")
    engines.append(("easyocr", EasyOCREngine))

    for name, cls in engines:
        t0 = time.perf_counter()
        try:
            res = run_ocr_on_card_side(sample_bytes, side="front", engine=cls())
            elapsed = round(time.perf_counter() - t0, 3)
            print(f"{name}: {elapsed}s | lines={len(res.get('ocr_lines', []))} | company={res['fields'].get('company_name', {}).get('value')!r}")
        except Exception as exc:
            print(f"{name}: failed ({exc})")


if __name__ == "__main__":
    main()
