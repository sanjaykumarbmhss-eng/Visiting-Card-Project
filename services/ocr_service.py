"""Swappable OCR provider interface, preprocessing pipeline, and 9-step Indian card parser."""

from __future__ import annotations

import json
import logging
import re
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import current_app, has_app_context

from database.db import normalize_phone
from services.image_service import (
    build_enhanced_gray,
    encode_image_data_url,
    preprocess_for_ocr_passes,
    rotate_image_90,
)
from services.ml_classifier import FieldClassifier

logger = logging.getLogger(__name__)

_CATEGORY_CONFIG_PATH = Path(__file__).resolve().parent / "material_categories.json"
_CATEGORY_CONFIG_CACHE: dict[str, Any] | None = None


def load_material_category_config() -> dict[str, Any]:
    """Load material category keyword dictionary from services/material_categories.json."""
    global _CATEGORY_CONFIG_CACHE
    if _CATEGORY_CONFIG_CACHE is not None:
        return _CATEGORY_CONFIG_CACHE
    with open(_CATEGORY_CONFIG_PATH, "r", encoding="utf-8") as fh:
        _CATEGORY_CONFIG_CACHE = json.load(fh)
    return _CATEGORY_CONFIG_CACHE


class OCRExtractionError(Exception):
    """Raised when OCR cannot extract readable text from an image."""


@dataclass
class OCRLine:
    """Single detected text line with bounding box geometry, confidence, reading order, and side."""

    text: str
    confidence: float
    bbox: list[list[float]]
    height: float
    top: float
    left: float
    reading_order: int = 0
    source: str = "front"

    def to_dict(self) -> dict[str, Any]:
        """Serialize OCR line as {text, confidence, bbox, side} plus geometry."""
        return {
            "text": self.text,
            "confidence": round(float(self.confidence), 4),
            "bbox": self.bbox,
            "side": self.source,
            "height": round(float(self.height), 1),
            "top": round(float(self.top), 1),
            "left": round(float(self.left), 1),
            "reading_order": self.reading_order,
            "source": self.source,
        }


Line = OCRLine


def _normalize_reading_order(lines: list[OCRLine], source: str = "front") -> list[OCRLine]:
    """Order OCR lines top-to-bottom, left-to-right using row clustering and assign reading_order."""
    if not lines:
        return []
    sorted_by_top = sorted(lines, key=lambda ln: (ln.top, ln.left))
    rows: list[list[OCRLine]] = []
    for ln in sorted_by_top:
        placed = False
        ln_mid = ln.top + ln.height * 0.5
        for row in rows:
            ref = row[0]
            ref_mid = ref.top + ref.height * 0.5
            tol = max(10.0, min(ref.height, ln.height) * 0.55)
            if abs(ln_mid - ref_mid) <= tol:
                row.append(ln)
                placed = True
                break
        if not placed:
            rows.append([ln])

    ordered: list[OCRLine] = []
    idx = 0
    for row in rows:
        row.sort(key=lambda ln: ln.left)
        for ln in row:
            ln.reading_order = idx
            ln.source = source
            ordered.append(ln)
            idx += 1
    return ordered


class OCRProvider(ABC):
    """Abstract OCR provider interface: OCRProvider.read(image) -> list[OCRLine]."""

    engine_name: str = "base"

    @classmethod
    def warmup(cls) -> None:
        """Optionally preload model/reader at app startup."""

    def read(self, image: np.ndarray, side: str = "front") -> list[OCRLine]:
        """Run OCR on an image array and return OCRLine objects with side attached."""
        lines = self.extract_lines(image)
        for ln in lines:
            ln.source = side
        return lines

    @abstractmethod
    def extract_lines(self, image: np.ndarray) -> list[OCRLine]:
        """Run OCR on an image array and return structured OCRLine items."""


BaseOCREngine = OCRProvider


class PaddleOCREngine(OCRProvider):
    """CPU-only singleton PaddleOCR reader."""

    engine_name: str = "paddleocr"
    _reader: Any = None
    _lock = threading.Lock()

    @classmethod
    def is_available(cls) -> bool:
        try:
            import paddleocr  # noqa: F401
            return True
        except ImportError:
            return False

    @classmethod
    def warmup(cls) -> None:
        if cls.is_available():
            cls._get_reader()

    @classmethod
    def _get_reader(cls) -> Any:
        if cls._reader is not None:
            return cls._reader

        with cls._lock:
            if cls._reader is not None:
                return cls._reader

            from paddleocr import PaddleOCR

            logger.info("Loading PaddleOCR reader (lang=en, use_gpu=False)...")
            cls._reader = PaddleOCR(
                use_angle_cls=True,
                lang="en",
                use_gpu=False,
                show_log=False,
            )
            logger.info("PaddleOCR reader loaded successfully.")
            return cls._reader

    def extract_lines(self, image: np.ndarray) -> list[OCRLine]:
        reader = self._get_reader()
        img_input = (
            cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            if len(image.shape) == 2
            else cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        )
        raw_results = reader.ocr(img_input, cls=True)
        lines: list[OCRLine] = []
        if not raw_results:
            return lines

        for block in raw_results:
            if not block:
                continue
            for item in block:
                bbox, (text, conf) = item[0], item[1]
                clean = str(text).strip()
                if not clean:
                    continue
                ys = [float(pt[1]) for pt in bbox]
                xs = [float(pt[0]) for pt in bbox]
                top = min(ys)
                height = max(1.0, max(ys) - top)
                left = min(xs)
                lines.append(
                    OCRLine(
                        text=clean,
                        confidence=round(float(conf), 4),
                        bbox=[[float(p[0]), float(p[1])] for p in bbox],
                        height=height,
                        top=top,
                        left=left,
                    )
                )
        lines.sort(key=lambda item: (round(item.top / 12.0), item.left))
        return lines


class RapidOCREngine(OCRProvider):
    """Offline CPU-only singleton RapidOCR engine (bundled PaddleOCR ONNX models)."""

    engine_name: str = "rapidocr"
    _reader: Any = None
    _lock = threading.Lock()

    @classmethod
    def is_available(cls) -> bool:
        try:
            import rapidocr_onnxruntime  # noqa: F401
            return True
        except ImportError:
            return False

    @classmethod
    def warmup(cls) -> None:
        if cls.is_available():
            cls._get_reader()

    @classmethod
    def _get_reader(cls) -> Any:
        if cls._reader is not None:
            return cls._reader

        with cls._lock:
            if cls._reader is not None:
                return cls._reader

            from rapidocr_onnxruntime import RapidOCR

            logger.info("Loading RapidOCR (bundled PaddleOCR ONNX) reader...")
            cls._reader = RapidOCR()
            logger.info("RapidOCR reader loaded successfully.")
            return cls._reader

    def extract_lines(self, image: np.ndarray) -> list[OCRLine]:
        reader = self._get_reader()
        img_input = (
            cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            if len(image.shape) == 2
            else cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        )
        raw_results, _ = reader(img_input)
        lines: list[OCRLine] = []
        if not raw_results:
            return lines

        for bbox, text, conf in raw_results:
            clean = str(text).strip()
            if not clean:
                continue
            ys = [float(pt[1]) for pt in bbox]
            xs = [float(pt[0]) for pt in bbox]
            top = min(ys)
            height = max(1.0, max(ys) - top)
            left = min(xs)
            lines.append(
                OCRLine(
                    text=clean,
                    confidence=round(float(conf), 4),
                    bbox=[[float(p[0]), float(p[1])] for p in bbox],
                    height=height,
                    top=top,
                    left=left,
                )
            )
        lines.sort(key=lambda item: (round(item.top / 12.0), item.left))
        return lines


class EasyOCREngine(OCRProvider):
    """CPU-only singleton EasyOCR reader initialized once and reused."""

    engine_name: str = "easyocr"
    _reader: Any = None
    _lock = threading.Lock()

    @classmethod
    def warmup(cls) -> None:
        cls._get_reader()

    @classmethod
    def _get_reader(cls) -> Any:
        if cls._reader is not None:
            return cls._reader

        with cls._lock:
            if cls._reader is not None:
                return cls._reader

            import easyocr

            if has_app_context():
                languages = current_app.config.get("OCR_LANGUAGES", ["en"])
                gpu = bool(current_app.config.get("OCR_GPU", False))
                model_dir = current_app.config.get("OCR_MODEL_DIR", ".ocr_models")
            else:
                languages = ["en"]
                gpu = False
                model_dir = ".ocr_models"

            logger.info("Loading EasyOCR reader (languages=%s, gpu=%s)...", languages, gpu)
            cls._reader = easyocr.Reader(
                languages,
                gpu=gpu,
                model_storage_directory=model_dir,
                verbose=False,
            )
            logger.info("EasyOCR reader loaded successfully.")
            return cls._reader

    def extract_lines(self, image: np.ndarray) -> list[OCRLine]:
        reader = self._get_reader()
        raw_results = reader.readtext(image, detail=1, paragraph=False)
        lines: list[OCRLine] = []
        for bbox, text, conf in raw_results:
            clean = str(text).strip()
            if not clean:
                continue
            ys = [float(pt[1]) for pt in bbox]
            xs = [float(pt[0]) for pt in bbox]
            top = min(ys)
            height = max(1.0, max(ys) - top)
            left = min(xs)
            lines.append(
                OCRLine(
                    text=clean,
                    confidence=round(float(conf), 4),
                    bbox=[[float(p[0]), float(p[1])] for p in bbox],
                    height=height,
                    top=top,
                    left=left,
                )
            )
        lines.sort(key=lambda item: (round(item.top / 12.0), item.left))
        return lines


def get_ocr_engine(engine_name: str | None = None) -> OCRProvider:
    """Factory returning PaddleOCR, RapidOCR (bundled PaddleOCR ONNX), or EasyOCR."""
    default_engine = (
        current_app.config.get("OCR_ENGINE", "auto") if has_app_context() else "auto"
    )
    selected = (engine_name or default_engine).lower()
    if selected in ("paddleocr", "auto"):
        if PaddleOCREngine.is_available():
            return PaddleOCREngine()
        if RapidOCREngine.is_available():
            return RapidOCREngine()
        logger.info("PaddleOCR/RapidOCR not installed; falling back to EasyOCR.")
        return EasyOCREngine()
    if selected == "rapidocr":
        return RapidOCREngine()
    if selected == "easyocr":
        return EasyOCREngine()
    raise ValueError(f"Unsupported OCR engine: {selected}")


# ---------------------------------------------------------------------------
# Indian Visiting Card Dictionaries & Regex Patterns
# ---------------------------------------------------------------------------

EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b")
WEBSITE_RE = re.compile(
    r"(?:https?://)?(?:www\.)?[a-zA-Z0-9\-]+(?:\.[a-zA-Z0-9\-]+)+\b(?:/[^\s,;]*)?",
    re.IGNORECASE,
)
GSTIN_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
GSTIN_SEARCH_RE = re.compile(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b")
GSTIN_CANDIDATE_RE = re.compile(r"\b([0-9OISBL]{2}[A-Z0158]{5}[0-9OISBL]{4}[A-Z0158][1-9A-Z][Z2][0-9A-Z])\b")
PIN_RE = re.compile(r"(?<!\d)([1-9][0-9]{5})(?!\d)")
INDIAN_MOBILE_RE = re.compile(
    r"(?<!\d)(?:\+?91[\s\-.]?|0)?([6-9]\d{4}[\s\-.]?\d{5})(?!\d)"
)
LANDLINE_RE = re.compile(
    r"(?<!\d)(?:\+?91[\s\-.]?)?(\(?0?\d{2,4}\)?[\s\-.]?\d{3,4}[\s\-.]?\d{4})(?!\d)"
)
INTL_PHONE_RE = re.compile(
    r"(?<!\w)(\+(?!91\b)\d{1,3}[\s\-.]?\(?\d{1,4}\)?(?:[\s\-.]?\d{2,5}){2,4})(?!\d)"
)
HYPHEN_PHONE_RE = re.compile(r"(?<!\d)(\+?\d{2,4}-\d{3,4}-\d{4})(?!\d)")
DISTRICT_RE = re.compile(
    r"(?:district\s*[:\-]?\s*([A-Za-z][A-Za-z\s]{1,30})|\b([A-Za-z]{3,25})\s*\(?(?:dt|dist\.?|district)\)?)",
    re.IGNORECASE,
)
LABEL_PREFIX_RE = re.compile(
    r"^(?:company(?:\s+name)?|address|addr|location|office|works|email|e-mail|mail|gstin(?:/uin)?|gst|uin|state|district|dist|city|pin(?:\s*code)?|pincode|mobile|mob|phone|ph|tel|cell|web|website|material\s*supplier|products?|business\s*type)\s*[:\-]\s*",
    re.IGNORECASE,
)
STANDALONE_FIELD_LABEL_RE = re.compile(
    r"^(?:company(?:\s+name)?|address|addr|location|office|works|email|e-mail|mail|gstin(?:/uin)?|gst|uin|state|district|dist|city|pin(?:\s*code)?|pincode|mobile|mob|phone|ph|tel|fax|cell|web|website|contact(?:\s+us)?)\s*[:\-]?$",
    re.IGNORECASE,
)
STANDALONE_ADDRESS_LABEL_RE = re.compile(
    r"^(?:address|addr|location|office|works)\s*[:\-]?$",
    re.IGNORECASE,
)
PHONE_LABEL_RE = re.compile(
    r"\b(?:mob(?:ile)?|phone|ph|tel|cell|call|contact|m|t|o)\s*[:.\-]?\s*([+\d\(\)][+\d\s\-().]{5,22}\d)",
    re.IGNORECASE,
)

SLOGAN_PHRASES: tuple[str, ...] = (
    "thank you", "thanks", "visit again", "welcome", "tagline", "slogan",
    "your trust", "best service", "best price", "fresh quality", "healthy life",
    "fresh vegetables", "fresh fruits", "we serve", "committed to", "delivering excellence",
    "fresh every day", "quality is our", "customer satisfaction", "all kinds of",
    "open all days", "home delivery", "follow us", "like us", "scan qr",
)

DEALERS_PREFIX_RE = re.compile(
    r"^(?:we\s+deal\s+in|deals\s+in|dealing\s+in|spl\.?\s+in|speciali[sz]ed\s+in|suppliers?\s+of|manufacturers?\s+of|dealers?\s+in|distributors?\s+of|products?\s*[:\-]|services?\s*[:\-])\s*[:\-]?\s*",
    re.IGNORECASE,
)

NON_PERSON_WORDS: set[str] = {
    "spl", "spec", "deals", "dealing", "regd", "branch", "office", "head",
    "unit", "department", "dept", "division", "laboratory", "lab", "research",
    "wholesale", "retail", "fax", "tel", "mob", "phone", "email", "web",
    "gst", "gstin", "uin", "pin", "india", "ltd", "pvt", "llc", "inc", "llp",
}

_GST_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
VALID_GST_STATE_CODES: set[str] = {f"{i:02d}" for i in range(1, 39)} | {"97", "99"}
PAN_STRUCTURE_RE = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")

INDIAN_STATES: dict[str, str] = {
    "andhra pradesh": "Andhra Pradesh",
    "arunachal pradesh": "Arunachal Pradesh",
    "assam": "Assam",
    "bihar": "Bihar",
    "chhattisgarh": "Chhattisgarh",
    "goa": "Goa",
    "gujarat": "Gujarat",
    "haryana": "Haryana",
    "himachal pradesh": "Himachal Pradesh",
    "jharkhand": "Jharkhand",
    "karnataka": "Karnataka",
    "kerala": "Kerala",
    "madhya pradesh": "Madhya Pradesh",
    "maharashtra": "Maharashtra",
    "manipur": "Manipur",
    "meghalaya": "Meghalaya",
    "mizoram": "Mizoram",
    "nagaland": "Nagaland",
    "odisha": "Odisha",
    "orissa": "Odisha",
    "punjab": "Punjab",
    "rajasthan": "Rajasthan",
    "sikkim": "Sikkim",
    "tamil nadu": "Tamil Nadu",
    "tamilnadu": "Tamil Nadu",
    "telangana": "Telangana",
    "tripura": "Tripura",
    "uttar pradesh": "Uttar Pradesh",
    "uttarakhand": "Uttarakhand",
    "west bengal": "West Bengal",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "ncr": "Delhi",
    "chandigarh": "Chandigarh",
    "puducherry": "Puducherry",
    "pondicherry": "Puducherry",
    "jammu and kashmir": "Jammu and Kashmir",
    "ladakh": "Ladakh",
    "andaman and nicobar": "Andaman and Nicobar Islands",
    "dadra and nagar haveli": "Dadra and Nagar Haveli and Daman and Diu",
    "daman and diu": "Dadra and Nagar Haveli and Daman and Diu",
    "lakshadweep": "Lakshadweep",
}

STATE_ABBREVIATIONS: dict[str, str] = {
    "TN": "Tamil Nadu",
    "KA": "Karnataka",
    "MH": "Maharashtra",
    "DL": "Delhi",
    "GJ": "Gujarat",
    "AP": "Andhra Pradesh",
    "TS": "Telangana",
    "WB": "West Bengal",
    "UP": "Uttar Pradesh",
    "RJ": "Rajasthan",
    "KL": "Kerala",
    "PB": "Punjab",
    "HR": "Haryana",
    "MP": "Madhya Pradesh",
    "GA": "Goa",
}

MAJOR_INDIAN_CITIES: set[str] = {
    "mumbai", "delhi", "new delhi", "bengaluru", "bangalore", "hyderabad", "chennai",
    "kolkata", "pune", "ahmedabad", "surat", "jaipur", "lucknow", "kanpur", "nagpur",
    "indore", "thane", "bhopal", "visakhapatnam", "patna", "vadodara", "ghaziabad",
    "ludhiana", "agra", "nashik", "faridabad", "meerut", "rajkot", "varanasi",
    "srinagar", "aurangabad", "dhanbad", "amritsar", "navi mumbai", "allahabad",
    "prayagraj", "ranchi", "howrah", "coimbatore", "jabalpur", "gwalior", "vijayawada",
    "jodhpur", "madurai", "raipur", "kota", "chandigarh", "guwahati", "solapur",
    "hubli", "dharwad", "tiruchirappalli", "trichy", "salem", "tiruppur", "erode",
    "vellore", "arakkonam", "ranipet", "hosur", "kochi", "cochin", "thiruvananthapuram",
    "kozhikode", "mysuru", "mysore", "mangaluru", "mangalore", "noida", "greater noida",
    "gurugram", "gurgaon", "bhubaneswar", "dehradun", "vapi", "ankleshwar", "bhiwandi",
    "sriperumbudur", "oragadam", "ambattur", "guindy", "tiruvallur", "kanchipuram",
    "chengalpattu", "kolhapur", "satara", "sangli", "jamshedpur", "durgapur", "haldia",
    "bhilai", "cuttack", "rourkela", "guntur", "tirupati", "warangal", "udaipur",
    "jalandhar", "mohali", "patiala", "panipat", "sonipat", "karnal", "rohtak",
    "hisar", "ambala", "baddi", "haridwar", "rudrapur", "aligarh", "bareilly",
    "moradabad", "gorakhpur", "thrissur", "kollam", "palakkad", "kannur",
    "bhavnagar", "jamnagar", "gandhinagar", "bharuch", "valsad", "navsari", "morbi",
}

DESIGNATION_KEYWORDS: tuple[str, ...] = (
    "managing director", "director", "chief executive", "ceo", "cto", "cfo", "coo",
    "founder", "co-founder", "proprietor", "partner", "president", "vice president",
    "vp", "general manager", "manager", "assistant manager", "head", "lead",
    "executive", "officer", "engineer", "architect", "consultant", "advocate",
    "chartered accountant", "doctor", "coordinator", "supervisor", "specialist",
    "representative", "sales executive", "sales manager", "sales",
)

COMPANY_SUFFIXES: tuple[str, ...] = (
    "pvt ltd", "pvt. ltd.", "private limited", "ltd", "limited", "llp", "inc", "llc",
    "enterprises", "enterprise", "traders", "trading", "industries", "industrial",
    "solutions", "technologies", "technology", "tech", "systems", "services",
    "associates", "corporation", "corp", "& co", "co.", "agency", "agencies",
    "exports", "imports", "impex", "pharma", "pharmaceuticals", "builders", "infra",
    "infrastructure", "group", "studio", "works", "india", "international", "logistics",
    "engineering", "engineers", "automation", "controls", "machinery", "equipments",
    "equipment", "suppliers", "distributors", "hardware", "electricals", "electronics",
    "hydraulics", "pneumatics", "bearings", "steels", "metals", "polymers",
    "plastics", "chemicals", "packaging", "components", "spares",
    "farm fresh", "farms", "foods", "agro", "mart", "emporium", "stores", "digitals",
)

ADDRESS_KEYWORDS: tuple[str, ...] = (
    "road", "rd", "street", "st", "salai", "marg", "nagar", "colony", "plot", "floor",
    "flr", "block", "sector", "phase", "cross", "main", "main road", "layout", "complex",
    "tower", "plaza", "building", "bldg", "chowk", "area", "estate", "industrial estate",
    "midc", "gidc", "opp", "near", "behind", "pin", "lane", "avenue", "arcade", "park",
    "village", "post", "taluk", "no.", "door", "door no", "feet", "industrial area",
    "circle", "square", "highway", "bypass",
)

BUSINESS_TYPE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("wholesale & retail", "Wholesale & Retail"),
    ("wholesale and retail", "Wholesale & Retail"),
    ("wholesale", "Wholesale"),
    ("retail", "Retail"),
    ("manufacturer", "Manufacturer"),
    ("manufacturing", "Manufacturer"),
    ("distributor", "Distributor"),
    ("exporter", "Exporter"),
    ("importer", "Importer"),
    ("dealer", "Dealer"),
    ("supplier", "Supplier"),
)

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "motors-drives": ("motor", "motors", "drive", "drives", "vfd", "servo", "induction"),
    "pumps-valves": ("pump", "pumps", "valve", "valves", "submersible", "centrifugal"),
    "bearings-transmission": ("bearing", "bearings", "gearbox", "gear box", "pulley", "belt", "chain"),
    "electrical-automation": ("electrical", "automation", "plc", "scada", "switchgear", "panel", "sensor", "relay"),
    "hydraulics-pneumatics": ("hydraulic", "hydraulics", "pneumatic", "pneumatics", "compressor", "cylinder"),
    "welding-fabrication": ("welding", "weld", "fabrication", "electrode", "mig", "tig"),
    "industrial-tools-hardware": ("tool", "tools", "hardware", "fastener", "bolts", "nuts"),
    "safety-ppe": ("safety", "ppe", "helmet", "gloves", "harness", "fire"),
    "cables-wires": ("cable", "cables", "wire", "wires", "armoured"),
    "manufacturing-engineering": ("manufacturing", "engineering", "industries", "machinery", "cnc", "works"),
    "trading-wholesale": ("traders", "trading", "wholesale", "distributors", "agencies", "suppliers", "dealers"),
}

MATERIAL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "Industrial Motors": ("industrial motor", "industrial motors", "ac motor", "dc motor", "induction motor", "geared motor", "motor", "motors"),
    "Electrical Motors": ("electrical motor", "electrical motors", "electric motor", "electric motors", "servo motor"),
    "Industrial Pumps": ("industrial pump", "industrial pumps", "centrifugal pump", "submersible pump", "vacuum pump", "pump", "pumps"),
    "Bearings": ("bearing", "bearings", "ball bearing", "roller bearing", "skf", "fag", "timken", "nsk"),
    "Industrial Fans": ("industrial fan", "industrial fans", "exhaust fan", "blower", "blowers", "cooling fan"),
    "Gearboxes": ("gearbox", "gearboxes", "gear box", "gear boxes", "worm gear", "helical gear"),
    "Electrical Components": ("electrical component", "electrical components", "switchgear", "mcb", "contactor", "relay", "transformer", "panel"),
    "Safety Equipment": ("safety equipment", "ppe", "safety shoes", "helmet", "gloves", "goggles", "fire extinguisher"),
    "Welding Machines": ("welding machine", "welding machines", "mig welding", "tig welding", "arc welding", "welder", "welding"),
    "Hydraulic Equipment": ("hydraulic", "hydraulics", "hydraulic pump", "hydraulic cylinder", "power pack", "hose"),
    "Pneumatic Equipment": ("pneumatic", "pneumatics", "air compressor", "solenoid valve", "frl", "air cylinder"),
    "Industrial Tools": ("industrial tool", "industrial tools", "hand tools", "power tools", "cutting tools", "drill", "wrench"),
    "Mechanical Spare Parts": ("spare parts", "spares", "mechanical spares", "gasket", "seal", "shaft", "coupling", "flange"),
    "Automation Components": ("automation", "plc", "hmi", "vfd", "scada", "controller", "drive"),
    "Cables and Wires": ("cable", "cables", "wire", "wires", "armoured cable", "control cable"),
    "Industrial Sensors": ("sensor", "sensors", "proximity sensor", "thermocouple", "rtd", "pressure transmitter"),
    "Vegetables and Fruits": ("vegetables and fruits", "fruits and vegetables", "fresh vegetables", "fresh fruits", "vegetables", "fruits", "produce"),
    "Grains and Pulses": ("grains", "pulses", "rice", "wheat", "cereals", "groceries"),
    "Packaging Materials": ("packaging", "corrugated", "boxes", "cartons", "stretch film", "strapping"),
}


def repair_gstin_ocr_confusions(raw: str) -> str:
    """Correct position-specific OCR confusions (O<->0, I<->1, S<->5, B<->8) in 15-char GSTIN."""
    code = re.sub(r"[\s\-]+", "", (raw or "").strip().upper())
    if len(code) != 15:
        return code

    to_digit = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "S": "5", "B": "8"}
    to_alpha = {"0": "O", "1": "I", "5": "S", "8": "B"}

    chars = list(code)
    for pos in (0, 1, 7, 8, 9, 10):
        chars[pos] = to_digit.get(chars[pos], chars[pos])
    for pos in (2, 3, 4, 5, 6, 11):
        chars[pos] = to_alpha.get(chars[pos], chars[pos])
    if chars[13] == "2":
        chars[13] = "Z"
    return "".join(chars)


def validate_gstin_detailed(gstin: str) -> dict[str, Any]:
    """Validate 15-char GSTIN: state code, PAN structure, entity/Z, and mod-36 checksum."""
    code = repair_gstin_ocr_confusions(gstin)
    if len(code) != 15:
        return {
            "code": code,
            "is_valid": False,
            "valid_state_code": False,
            "valid_pan": False,
            "valid_entity": False,
            "valid_checksum": False,
            "status": "invalid",
            "reason": f"Expected 15 characters, got {len(code)}.",
        }

    state_code = code[:2]
    pan_part = code[2:12]
    entity_code = code[12]
    default_z = code[13]

    valid_state = state_code in VALID_GST_STATE_CODES
    valid_pan = bool(PAN_STRUCTURE_RE.fullmatch(pan_part))
    valid_entity = bool(re.fullmatch(r"[1-9A-Z]", entity_code)) and default_z == "Z"

    valid_format = bool(GSTIN_RE.fullmatch(code))
    valid_checksum = False
    if valid_format:
        factor = 1
        total = 0
        for ch in code[:14]:
            val = _GST_CHARSET.index(ch)
            product = val * factor
            total += (product // 36) + (product % 36)
            factor = 2 if factor == 1 else 1
        remainder = total % 36
        check_val = (36 - remainder) % 36
        valid_checksum = _GST_CHARSET[check_val] == code[14]

    is_valid = valid_state and valid_pan and valid_entity and valid_checksum
    reasons: list[str] = []
    if not valid_state:
        reasons.append(f"invalid state code '{state_code}'")
    if not valid_pan:
        reasons.append("invalid PAN structure")
    if not valid_entity:
        reasons.append("invalid entity/Z code")
    if valid_format and not valid_checksum:
        reasons.append("checksum mismatch")

    return {
        "code": code,
        "is_valid": is_valid,
        "valid_state_code": valid_state,
        "valid_pan": valid_pan,
        "valid_entity": valid_entity,
        "valid_checksum": valid_checksum,
        "status": "valid" if is_valid else "invalid",
        "reason": "; ".join(reasons),
    }


def validate_gstin_checksum(gstin: str) -> bool:
    """Validate 15-character Indian GSTIN format, state, PAN structure, and mod-36 checksum."""
    return bool(validate_gstin_detailed(gstin)["is_valid"])


def validate_email(email: str) -> tuple[bool, str]:
    """Validate normalized email syntax."""
    clean = (email or "").strip().lower()
    if not clean:
        return False, "Empty email."
    if ".." in clean or clean.startswith(".") or clean.endswith("."):
        return False, "Invalid dot placement in email."
    if not EMAIL_RE.fullmatch(clean):
        return False, "Invalid email syntax."
    return True, ""


def _clean_website(raw: str) -> str:
    """Strip OCR spaces/punctuation and normalize website URL without http/www."""
    cleaned = raw.strip()
    cleaned = re.sub(r"\s*\.\s*", ".", cleaned)
    cleaned = cleaned.rstrip(".,;:/")
    cleaned = re.sub(r"^https?://", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^www\.", "", cleaned, flags=re.IGNORECASE)
    return cleaned.lower()


def validate_website(domain: str) -> tuple[bool, str]:
    """Validate cleaned website domain."""
    clean = _clean_website(domain)
    if not clean or "." not in clean or len(clean) < 4:
        return False, "Incomplete domain."
    host = clean.split("/")[0]
    parts = host.split(".")
    if any(not p for p in parts) or len(parts[-1]) < 2:
        return False, "Invalid domain extension."
    return True, ""


def _strip_label_prefix(text: str) -> str:
    """Strip common field label prefixes like 'Company:' or 'Address:'."""
    return LABEL_PREFIX_RE.sub("", text.strip()).strip()


def _split_camel_tokens(text: str) -> str:
    """Insert spaces at CamelCase boundaries for matching spaceless OCR tokens."""
    return re.sub(r"([a-z])([A-Z])", r"\1 \2", text)


def _classify_category(full_text: str) -> tuple[str, float]:
    """Classify business category slug using keyword matching; return empty if none matched."""
    lower = full_text.lower()
    best_slug = ""
    best_hits = 0
    for slug, keywords in CATEGORY_KEYWORDS.items():
        hits = sum(1 for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", lower))
        if hits > best_hits:
            best_hits = hits
            best_slug = slug
    if best_hits == 0:
        return "", 0.0
    confidence = min(0.92, 0.60 + 0.12 * best_hits)
    return best_slug, round(confidence, 2)


def map_item_to_category(item_text: str) -> tuple[str, str, str]:
    """Map a product/material phrase to (category, subcategory, evidence_keyword) from JSON config.

    Returns ("", "", "") when no keyword matches.
    """
    cfg = load_material_category_config()
    lower = item_text.lower()
    best_cat = ""
    best_sub = ""
    best_kw = ""
    best_kw_len = 0

    for cat_name, spec in cfg.get("categories", {}).items():
        for kw in spec.get("keywords", []):
            if re.search(rf"\b{re.escape(kw.lower())}\b", lower):
                if len(kw) > best_kw_len:
                    best_cat = cat_name
                    best_kw = kw
                    best_kw_len = len(kw)
                    best_sub = ""
                    for sub_name, sub_kws in spec.get("subcategories", {}).items():
                        if any(
                            re.search(rf"\b{re.escape(sk.lower())}\b", lower)
                            for sk in sub_kws
                        ):
                            best_sub = sub_name
                            break

    return best_cat, best_sub, best_kw


def _infer_item_type(item_text: str) -> str:
    """Classify item as product, material, equipment, or service."""
    lower = item_text.lower()
    if any(
        re.search(rf"\b{kw}\b", lower)
        for kw in (
            "service", "services", "repair", "repairs", "maintenance",
            "installation", "calibration", "fabrication", "machining",
            "consulting", "rewinding", "job work",
        )
    ):
        return "service"
    if any(
        re.search(rf"\b{kw}\b", lower)
        for kw in (
            "machine", "machines", "motor", "motors", "pump", "pumps",
            "valve", "valves", "compressor", "welder", "gearbox", "gearboxes",
            "panel", "panels", "transformer", "sensor", "sensors", "plc",
            "drive", "drives", "blower", "fan", "fans", "equipment", "equipments",
        )
    ):
        return "equipment"
    if any(
        re.search(rf"\b{kw}\b", lower)
        for kw in (
            "o-ring", "oring", "seal", "seals", "gasket", "gaskets",
            "cable", "cables", "wire", "wires", "steel", "metal", "oil",
            "grease", "lubricant", "chemical", "chemicals", "bearing", "bearings",
            "pipe", "pipes", "bolt", "bolts", "nut", "nuts", "material", "materials",
        )
    ):
        return "material"
    return "product"


def suggest_materials(
    full_text: str,
    db_material_names: list[str] | None = None,
) -> list[str]:
    """Match OCR text against built-in industrial synonyms and DB material names."""
    lower = full_text.lower()
    suggestions: list[str] = []
    seen_lower: set[str] = set()

    for canonical_name, synonyms in MATERIAL_SYNONYMS.items():
        compressed_lower = re.sub(r"[^a-z0-9]", "", lower)
        matched = any(re.search(rf"\b{re.escape(syn)}\b", lower) for syn in synonyms)
        if not matched:
            matched = any(
                len(re.sub(r"[^a-z0-9]", "", syn)) >= 8
                and re.sub(r"[^a-z0-9]", "", syn) in compressed_lower
                for syn in synonyms
            )
        if matched and canonical_name.lower() not in seen_lower:
            suggestions.append(canonical_name)
            seen_lower.add(canonical_name.lower())

    extra_names = list(db_material_names or [])
    if not extra_names and has_app_context():
        try:
            from database.db import db
            from database.models import Material

            extra_names = [row[0] for row in db.session.query(Material.name).all()]
        except Exception:
            logger.exception("Failed querying Material names during suggestion lookup")
            extra_names = []

    for mat_name in extra_names:
        mat_lower = mat_name.strip().lower()
        if not mat_lower or mat_lower in seen_lower:
            continue
        stem = mat_lower[:-1] if mat_lower.endswith("s") and len(mat_lower) > 4 else mat_lower
        if re.search(rf"\b{re.escape(mat_lower)}\b", lower) or re.search(
            rf"\b{re.escape(stem)}s?\b", lower
        ):
            suggestions.append(mat_name.strip())
            seen_lower.add(mat_lower)

    return suggestions


def _is_slogan_or_promo(txt: str) -> bool:
    """Detect slogans, greetings ('Thank You..'), or promotional lines that are not company names."""
    clean = txt.strip()
    lower = clean.lower()
    if not clean or len(clean) <= 2:
        return True
    if clean.endswith(("..", "...")):
        return True
    if clean.endswith("!") and not any(sfx in lower for sfx in COMPANY_SUFFIXES):
        return True
    return any(phrase in lower for phrase in SLOGAN_PHRASES)


HONORIFIC_RE = re.compile(r"^(?:mr|mrs|ms|miss|dr|er|shri|smt)\.?\s+", re.IGNORECASE)


def _strip_honorific(txt: str) -> str:
    return HONORIFIC_RE.sub("", txt.strip()).strip()


def _has_company_suffix(lower: str) -> bool:
    # A comma-separated product list like "Industrial Motors, Pumps & Bearings" is not a company name
    if "," in lower and not any(
        re.search(rf"\b{re.escape(sfx)}\b", lower)
        for sfx in ("pvt ltd", "pvt. ltd.", "private limited", "ltd", "limited", "llp", "inc", "llc", "co.")
    ):
        return False
    if any(re.search(rf"\b{re.escape(sfx)}\b", lower) for sfx in COMPANY_SUFFIXES):
        return True
    compact = re.sub(r"[^a-z]", "", lower)
    return any(
        sfx in compact
        for sfx in (
            "pvtltd", "privatelimited", "engineering", "solutions", "enterprises",
            "industries", "traders", "technologies", "automation", "hydraulics",
            "electricals", "electronics", "farmfresh", "corporation", "machinery",
            "equipments", "distributors", "logistics", "associates", "packaging",
        )
    )


def _has_product_keyword(lower: str) -> bool:
    spaced = _split_camel_tokens(lower).lower()
    if any(
        re.search(rf"\b{re.escape(syn)}\b", spaced)
        for syns in MATERIAL_SYNONYMS.values()
        for syn in syns
    ):
        return True
    cat, _, _ = map_item_to_category(spaced)
    if cat:
        return True
    compact = re.sub(r"[^a-z]", "", lower)
    return any(
        len(kw) >= 6 and kw in compact
        for kw in (
            "vegetables", "fruits", "motors", "pumps", "bearings",
            "gearbox", "hydraulics", "pneumatics", "welding", "sensors",
            "switchgear", "cables", "gaskets",
        )
    )


def _is_person_name_candidate(txt: str) -> bool:
    """Check if a line looks like a 2-4 word human name (initials allowed, no suffixes/products)."""
    clean = _strip_honorific(_strip_label_prefix(txt))
    spaced = _split_camel_tokens(clean)
    lower = spaced.lower()
    words = clean.split()
    spaced_words = spaced.split()
    if not (2 <= len(words) <= 4):
        return False
    if _is_slogan_or_promo(clean):
        return False
    if re.search(r"\d", clean) or EMAIL_RE.search(clean) or "@" in clean:
        return False
    if _has_company_suffix(lower):
        return False
    if any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in ADDRESS_KEYWORDS):
        return False
    if any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in DESIGNATION_KEYWORDS):
        return False
    if any(re.search(rf"\b{re.escape(st)}\b", lower) for st in INDIAN_STATES):
        return False
    if any(re.search(rf"\b{re.escape(c)}\b", lower) for c in MAJOR_INDIAN_CITIES):
        return False
    if any(w.strip(".,").lower() in NON_PERSON_WORDS for w in spaced_words):
        return False
    if _has_product_keyword(lower):
        return False
    # Reject lines with non-name punctuation like / or , or :
    if re.search(r"[/,:;|]", clean):
        return False
    alpha_words = [w for w in words if any(ch.isalpha() for ch in w)]
    if len(alpha_words) < 2:
        return False
    return all(w[0].isupper() for w in alpha_words if w[0].isalpha())


_VALIDATION_RANK: dict[str, int] = {
    "valid": 4,
    "needs_manual_review": 3,
    "uncertain": 2,
    "invalid": 1,
    "not_detected": 0,
}


def _strip_span(text: str, pattern: re.Pattern[str] | str) -> str:
    """Remove matched token and tidy up leftover separator/label artifacts."""
    if isinstance(pattern, str):
        updated = text.replace(pattern, " ")
    else:
        updated = pattern.sub(" ", text)
    updated = re.sub(r"\s{2,}", " ", updated).strip(" \t,;|·•-:/")
    return updated


def _has_meaningful_text(text: str) -> bool:
    return len(re.sub(r"[^A-Za-z0-9]", "", text or "")) >= 2


def extract_fields_from_lines(lines: list[OCRLine], side: str = "front") -> dict[str, Any]:
    """Classify OCR lines in 9 strict pool-removal steps, preserving per-field confidence and sources."""
    raw_text = "\n".join(line.text for line in lines)
    fields: dict[str, dict[str, Any]] = {}
    ml_preds = FieldClassifier.get_instance().predict_lines(lines)

    # Mutable line pool: each entry tracks remaining unclassified text and consumed flag
    pool: list[dict[str, Any]] = [
        {
            "idx": idx,
            "line": ln,
            "remaining": ln.text.strip(),
            "consumed": False,
        }
        for idx, ln in enumerate(lines)
    ]

    def _consume(item: dict[str, Any], force: bool = True) -> None:
        if force or not _has_meaningful_text(item["remaining"]):
            item["consumed"] = True
            item["remaining"] = ""

    def _ml_for(idx: int | None, target_label: str | None = None) -> tuple[float, str]:
        if idx is None or not (0 <= idx < len(ml_preds)):
            return 0.0, ""
        pred = ml_preds[idx]
        if target_label and pred.get("ml_probs"):
            return round(float(pred["ml_probs"].get(target_label, pred["ml_confidence"])), 2), str(
                pred.get("ml_label", "")
            )
        return round(float(pred.get("ml_confidence", 0.0)), 2), str(pred.get("ml_label", ""))

    def _set_field(
        name: str,
        value: str | None,
        ocr_conf: float,
        ext_conf: float | None = None,
        validation_status: str = "valid",
        validation_reason: str = "",
        ml_conf: float = 0.0,
        ml_label: str = "",
    ) -> None:
        if not value:
            return
        clean_val = value.strip()
        if not clean_val:
            return
        ocr_c = round(max(0.0, min(1.0, float(ocr_conf))), 2)
        ext_c = round(max(0.0, min(1.0, float(ext_conf if ext_conf is not None else ocr_c))), 2)
        ml_c = round(max(0.0, min(1.0, float(ml_conf))), 2)
        if validation_status == "invalid":
            combined = round(min(ocr_c, 0.45), 2)
        else:
            combined = round(min(ocr_c, ext_c), 2)
        new_rank = _VALIDATION_RANK.get(validation_status, 0)
        existing = fields.get(name)
        if existing is not None:
            old_rank = _VALIDATION_RANK.get(existing.get("validation_status", "not_detected"), 0)
            if new_rank < old_rank:
                return
            if new_rank == old_rank and combined <= existing["confidence"]:
                return
        fields[name] = {
            "value": clean_val,
            "confidence": combined,
            "ocr_confidence": ocr_c,
            "ml_confidence": ml_c,
            "ml_label": ml_label,
            "extraction_confidence": ext_c,
            "validation_status": validation_status,
            "validation_reason": validation_reason,
            "source": side,
        }

    # -----------------------------------------------------------------------
    # 1. Email & Website (strip matched spans; remove line if nothing left)
    # -----------------------------------------------------------------------
    extracted_emails: list[dict[str, Any]] = []
    seen_emails: set[str] = set()
    email_domains: set[str] = set()

    for item in pool:
        line = item["line"]
        text = item["remaining"]
        for match in EMAIL_RE.finditer(text):
            email_val = match.group(0).lower()
            is_valid, reason = validate_email(email_val)
            email_domains.add(email_val.split("@", 1)[1])
            if email_val not in seen_emails:
                seen_emails.add(email_val)
                extracted_emails.append(
                    {
                        "email": email_val,
                        "is_primary": len(extracted_emails) == 0,
                        "source": side,
                        "confidence": round(min(line.confidence, 0.96 if is_valid else 0.45), 2),
                        "validation_status": "valid" if is_valid else "invalid",
                    }
                )
            _set_field(
                "email",
                email_val,
                line.confidence,
                ext_conf=0.96 if is_valid else 0.45,
                validation_status="valid" if is_valid else "invalid",
                validation_reason=reason,
            )
            item["remaining"] = _strip_span(item["remaining"], match.group(0))
        if item["remaining"] != text:
            item["remaining"] = re.sub(
                r"^(?:e-?mail|mail)\s*[:\-]?\s*", "", item["remaining"], flags=re.IGNORECASE
            ).strip()
            if not _has_meaningful_text(item["remaining"]) or STANDALONE_FIELD_LABEL_RE.match(item["remaining"]):
                _consume(item)

    valid_tlds = {
        "com", "in", "org", "net", "co", "io", "biz", "info", "edu", "gov",
        "ai", "tech", "online", "shop", "store", "me", "us", "uk", "de",
    }
    for item in pool:
        if item["consumed"]:
            continue
        line = item["line"]
        line_no_email = EMAIL_RE.sub(" ", item["remaining"])
        line_no_email = re.sub(r"\bwww\s+", "www.", line_no_email, flags=re.IGNORECASE)
        line_no_email = re.sub(r"\s*\.\s*", ".", line_no_email)
        matched_web = False
        for match in WEBSITE_RE.finditer(line_no_email):
            raw_match = match.group(0)
            if "@" in raw_match:
                continue
            candidate = _clean_website(raw_match)
            if "." not in candidate or len(candidate) < 4:
                continue
            host = candidate.split("/")[0]
            tld = host.split(".")[-1]
            has_web_prefix = "www." in raw_match.lower() or "http" in raw_match.lower()
            if not has_web_prefix and tld not in valid_tlds:
                continue
            if candidate in email_domains and not has_web_prefix:
                continue
            if host in ("pvt.ltd", "co.ltd", "a.b.c"):
                continue
            is_valid, reason = validate_website(candidate)
            _set_field(
                "website",
                candidate,
                line.confidence,
                ext_conf=0.92 if (has_web_prefix and is_valid) else (0.85 if is_valid else 0.45),
                validation_status="valid" if is_valid else "invalid",
                validation_reason=reason,
            )
            matched_web = True
            item["remaining"] = _strip_span(item["remaining"], raw_match)
        if matched_web:
            # Collapse dot-spaces before stripping so "www. zenithpolymers .com" is removed cleanly
            collapsed = re.sub(r"\bwww\s+", "www.", item["remaining"], flags=re.IGNORECASE)
            collapsed = re.sub(r"\s*\.\s*", ".", collapsed)
            for m_w in WEBSITE_RE.finditer(re.sub(r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b", " ", collapsed)):
                if "@" not in m_w.group(0):
                    collapsed = collapsed.replace(m_w.group(0), " ")
            collapsed = re.sub(
                r"^(?:web(?:site)?|www)\s*[:.\-]?\s*", "", collapsed, flags=re.IGNORECASE
            ).strip(" \t,;|·•-:/")
            item["remaining"] = collapsed
            if not _has_meaningful_text(item["remaining"]) or STANDALONE_FIELD_LABEL_RE.match(item["remaining"]):
                _consume(item)

    # -----------------------------------------------------------------------
    # 2. GSTIN (positional OCR confusion repair + state code check)
    # -----------------------------------------------------------------------
    found_gstins: set[str] = set()
    for item in pool:
        if item["consumed"]:
            continue
        line = item["line"]
        upper_no_space = re.sub(r"\s+", "", item["remaining"].upper())
        has_gst_label = bool(re.search(r"\b(?:gst|gstin|uin)\b", item["remaining"], re.IGNORECASE))
        matched_gst = False

        for match in GSTIN_SEARCH_RE.finditer(upper_no_space):
            gst_val = match.group(1)
            found_gstins.add(gst_val)
            gst_check = validate_gstin_detailed(gst_val)
            _set_field(
                "gst_number",
                gst_val,
                line.confidence,
                ext_conf=0.96 if gst_check["is_valid"] else 0.45,
                validation_status=gst_check["status"],
                validation_reason=gst_check["reason"],
            )
            matched_gst = True

        if not matched_gst:
            for cand_match in GSTIN_CANDIDATE_RE.finditer(upper_no_space):
                raw_cand = cand_match.group(1)
                repaired = repair_gstin_ocr_confusions(raw_cand)
                if len(repaired) != 15:
                    continue
                if not has_gst_label and not GSTIN_RE.fullmatch(repaired):
                    continue
                gst_check = validate_gstin_detailed(repaired)
                format_ok = bool(
                    GSTIN_RE.fullmatch(repaired) and gst_check["valid_state_code"]
                )
                if format_ok or has_gst_label:
                    found_gstins.add(repaired)
                    _set_field(
                        "gst_number",
                        repaired,
                        line.confidence,
                        ext_conf=0.92 if gst_check["is_valid"] else (0.76 if format_ok else 0.45),
                        validation_status=(
                            "valid"
                            if gst_check["is_valid"]
                            else ("uncertain" if format_ok else "invalid")
                        ),
                        validation_reason=gst_check["reason"] or "Repaired OCR GSTIN characters.",
                    )
                    matched_gst = True
                    break

        if matched_gst:
            item["remaining"] = re.sub(
                r"(?:gstin(?:/uin)?|gst|uin)\s*[:\-]?\s*[0-9A-Z\s\-]{12,20}",
                " ",
                item["remaining"],
                flags=re.IGNORECASE,
            ).strip()
            if not _has_meaningful_text(item["remaining"]) or STANDALONE_FIELD_LABEL_RE.match(item["remaining"]):
                _consume(item)

    # -----------------------------------------------------------------------
    # 3. Phones (strip labels, split multiple numbers per line, remove from pool)
    # -----------------------------------------------------------------------
    all_phones: list[dict[str, Any]] = []
    seen_phone_norms: set[str] = set()
    phone_label_strip_re = re.compile(
        r"\b(?:mob(?:ile)?|phone|ph|tel|cell|call|contact|whatsapp|wa|fax)\s*[:.\-]?\s*|\b[mto]\s*[:.\-]\s*",
        re.IGNORECASE,
    )

    for item in pool:
        if item["consumed"]:
            continue
        line = item["line"]
        sanitized = item["remaining"]
        for gst in found_gstins:
            sanitized = re.sub(re.escape(gst), " ", sanitized, flags=re.IGNORECASE)

        matched_spans: list[str] = []

        # 3a. Indian mobile numbers (+91 / 0 / 10-digit starting 6-9)
        for match in INDIAN_MOBILE_RE.finditer(sanitized):
            full_printed = phone_label_strip_re.sub("", match.group(0)).strip(" :.-")
            norm = normalize_phone(match.group(1))
            if norm and len(norm) == 10 and norm[0] in "6789" and norm not in seen_phone_norms:
                seen_phone_norms.add(norm)
                seen_phone_norms.add(re.sub(r"\D", "", full_printed))
                all_phones.append(
                    {
                        "raw": full_printed,
                        "normalized": norm,
                        "type": "mobile",
                        "source": side,
                        "ocr_confidence": line.confidence,
                        "ext_confidence": 0.94,
                        "validation_status": "valid",
                        "validation_reason": "",
                    }
                )
            matched_spans.append(match.group(0))

        # 3b. International numbers (+<country> ...)
        for match in INTL_PHONE_RE.finditer(sanitized):
            full_printed = match.group(1).strip()
            digits_only = re.sub(r"\D", "", full_printed)
            norm = normalize_phone(full_printed) or digits_only
            if (
                7 <= len(digits_only) <= 15
                and digits_only not in seen_phone_norms
                and norm not in seen_phone_norms
            ):
                seen_phone_norms.add(digits_only)
                seen_phone_norms.add(norm)
                all_phones.append(
                    {
                        "raw": full_printed,
                        "normalized": norm,
                        "type": "mobile",
                        "source": side,
                        "ocr_confidence": line.confidence,
                        "ext_confidence": 0.88,
                        "validation_status": "valid",
                        "validation_reason": "International format",
                    }
                )
            matched_spans.append(match.group(0))

        # 3c. Landlines & STD / parenthesized area code (e.g. 022-24567890, (650)853-3000)
        for match in LANDLINE_RE.finditer(sanitized):
            raw_landline = match.group(1).strip()
            digits_only = re.sub(r"\D", "", raw_landline)
            norm = normalize_phone(raw_landline) or digits_only
            if any(
                digits_only == p["normalized"]
                or norm == p["normalized"]
                or digits_only.endswith(p["normalized"])
                for p in all_phones
                if p["normalized"]
            ):
                matched_spans.append(match.group(0))
                continue
            if (
                8 <= len(digits_only) <= 12
                and digits_only not in seen_phone_norms
                and norm not in seen_phone_norms
            ):
                seen_phone_norms.add(digits_only)
                seen_phone_norms.add(norm)
                all_phones.append(
                    {
                        "raw": raw_landline,
                        "normalized": norm,
                        "type": "landline",
                        "source": side,
                        "ocr_confidence": line.confidence,
                        "ext_confidence": 0.88,
                        "validation_status": "valid",
                        "validation_reason": "",
                    }
                )
            matched_spans.append(match.group(0))

        # 3c-2. Hyphenated numbers (e.g., +123-456-7890)
        for match in HYPHEN_PHONE_RE.finditer(sanitized):
            raw_hyph = match.group(1).strip()
            digits_only = re.sub(r"\D", "", raw_hyph)
            norm = normalize_phone(raw_hyph) or digits_only
            if (
                10 <= len(digits_only) <= 13
                and digits_only not in seen_phone_norms
                and norm not in seen_phone_norms
            ):
                seen_phone_norms.add(digits_only)
                seen_phone_norms.add(norm)
                all_phones.append(
                    {
                        "raw": raw_hyph,
                        "normalized": norm,
                        "type": "mobile",
                        "source": side,
                        "ocr_confidence": line.confidence,
                        "ext_confidence": 0.86,
                        "validation_status": "valid",
                        "validation_reason": "Hyphenated format",
                    }
                )
            matched_spans.append(match.group(0))

        # 3d. Labeled phone fallback (invalid/short candidates kept for manual review)
        for match in PHONE_LABEL_RE.finditer(sanitized):
            cand_raw = match.group(1).strip()
            digits_only = re.sub(r"\D", "", cand_raw)
            norm10 = digits_only[-10:] if len(digits_only) >= 10 else digits_only
            if digits_only and digits_only not in seen_phone_norms and norm10 not in seen_phone_norms:
                if len(digits_only) < 7 or len(digits_only) > 15:
                    seen_phone_norms.add(digits_only)
                    all_phones.append(
                        {
                            "raw": cand_raw,
                            "normalized": digits_only,
                            "type": "mobile",
                            "source": side,
                            "ocr_confidence": line.confidence,
                            "ext_confidence": 0.45,
                            "validation_status": "invalid",
                            "validation_reason": f"Unusual phone length ({len(digits_only)} digits).",
                        }
                    )
                    matched_spans.append(match.group(0))

        if matched_spans:
            rem = item["remaining"]
            for sp in matched_spans:
                rem = rem.replace(sp, " ")
            rem = phone_label_strip_re.sub(" ", rem)
            rem = re.sub(r"\s{2,}", " ", rem).strip(" \t,;|·•-:/")
            item["remaining"] = rem
            if not _has_meaningful_text(rem) or STANDALONE_FIELD_LABEL_RE.match(rem):
                _consume(item)

    mobiles = [p for p in all_phones if p["type"] != "landline"]
    landlines = [p for p in all_phones if p["type"] == "landline"]

    if mobiles:
        m0 = mobiles[0]
        _set_field(
            "primary_mobile",
            m0["raw"],
            m0["ocr_confidence"],
            ext_conf=m0["ext_confidence"],
            validation_status=m0["validation_status"],
            validation_reason=m0["validation_reason"],
        )
    if len(mobiles) > 1:
        m1 = mobiles[1]
        _set_field(
            "secondary_mobile",
            m1["raw"],
            m1["ocr_confidence"],
            ext_conf=m1["ext_confidence"],
            validation_status=m1["validation_status"],
            validation_reason=m1["validation_reason"],
        )
    if landlines:
        ll = landlines[0]
        _set_field(
            "landline",
            ll["raw"],
            ll["ocr_confidence"],
            ext_conf=ll["ext_confidence"],
            validation_status=ll["validation_status"],
            validation_reason=ll["validation_reason"],
        )

    # -----------------------------------------------------------------------
    # 4 & 5. PIN Code, State, District, City, Address (remove city/state/PIN from address line)
    # -----------------------------------------------------------------------
    address_indices: set[int] = set()
    sorted_cities = sorted(MAJOR_INDIAN_CITIES, key=len, reverse=True)
    sorted_states = sorted(INDIAN_STATES.keys(), key=len, reverse=True)

    for item in pool:
        if item["consumed"]:
            continue
        idx = item["idx"]
        line = item["line"]
        clean_line = _strip_label_prefix(item["remaining"])
        spaced_line = _split_camel_tokens(clean_line)
        lower = spaced_line.lower()
        spaced_lower = lower

        has_addr_kw = any(re.search(rf"\b{re.escape(kw)}\b", spaced_lower) for kw in ADDRESS_KEYWORDS)
        has_street_num = bool(re.match(r"^\d+[A-Za-z]?[,\s]+[A-Za-z]", clean_line))
        has_city = any(re.search(rf"\b{re.escape(c)}\b", lower) for c in sorted_cities)
        has_state = any(re.search(rf"\b{re.escape(s)}\b", lower) for s in sorted_states)
        is_explicit_addr = bool(
            re.match(r"^(?:address|addr|location|office|works)\s*[:\-]", line.text.strip(), re.IGNORECASE)
        )

        if STANDALONE_ADDRESS_LABEL_RE.match(line.text.strip()):
            _consume(item)
            for j in range(idx + 1, min(len(pool), idx + 4)):
                nxt_item = pool[j]
                if nxt_item["consumed"]:
                    continue
                nxt_raw = nxt_item["remaining"].strip()
                nxt_clean = _strip_label_prefix(nxt_raw)
                prev_ln = lines[j - 1]
                v_gap = lines[j].top - (prev_ln.top + prev_ln.height)
                if v_gap > max(40.0, prev_ln.height * 2.5):
                    break
                if (
                    not nxt_clean
                    or STANDALONE_FIELD_LABEL_RE.match(nxt_raw)
                    or _is_slogan_or_promo(nxt_clean)
                    or _has_company_suffix(nxt_clean.lower())
                    or any(re.search(rf"\b{re.escape(kw)}\b", _split_camel_tokens(nxt_clean).lower()) for kw in DESIGNATION_KEYWORDS)
                ):
                    break
                address_indices.add(j)
            continue

        pin_match = PIN_RE.search(clean_line)
        if pin_match:
            pin_val = pin_match.group(1)
            if not any(pin_val in (p["normalized"] or "") for p in all_phones) and not any(
                pin_val in g for g in found_gstins
            ):
                _set_field(
                    "pin_code",
                    pin_val,
                    line.confidence,
                    ext_conf=0.94 if (has_addr_kw or has_city or has_state) else 0.85,
                    validation_status="valid",
                )

        for state_key in sorted_states:
            if re.search(rf"\b{re.escape(state_key)}\b", lower):
                _set_field("state", INDIAN_STATES[state_key], line.confidence, ext_conf=0.92, validation_status="valid")
                break

        if "state" not in fields:
            for abbr, state_proper in STATE_ABBREVIATIONS.items():
                if re.search(rf"\b{abbr}\b", clean_line):
                    _set_field(
                        "state",
                        state_proper,
                        line.confidence,
                        ext_conf=0.75,
                        validation_status="uncertain",
                        validation_reason="Matched state abbreviation.",
                    )
                    break

        dist_match = DISTRICT_RE.search(clean_line)
        if dist_match:
            dist_raw = (dist_match.group(1) or dist_match.group(2) or "").strip(" ,.-")
            if dist_raw:
                _set_field("district", dist_raw.title(), line.confidence, ext_conf=0.88, validation_status="valid")

        for city_name in sorted_cities:
            if re.search(rf"\b{re.escape(city_name)}\b", lower) or (
                len(city_name) >= 5 and re.search(rf"{re.escape(city_name)}\b", lower)
            ):
                if city_name.title() != fields.get("district", {}).get("value"):
                    _set_field("city", city_name.title(), line.confidence, ext_conf=0.90, validation_status="valid")
                    break

        if "city" not in fields and "," in clean_line:
            tokens = [t.strip() for t in clean_line.split(",") if t.strip()]
            for t_idx, tok in enumerate(tokens):
                if DISTRICT_RE.search(tok) and t_idx > 0:
                    cand_city = re.sub(r"\d+", "", tokens[t_idx - 1]).strip()
                    if cand_city and len(cand_city) >= 3:
                        _set_field("city", cand_city.title(), line.confidence, ext_conf=0.80, validation_status="valid")
                        break

        # If a line has product keywords AND city/pin (e.g. "Industrial Motors & Gearboxes, Pune 411001")
        # and NO address keywords, strip city/state/PIN from it instead of absorbing the products into address!
        if (has_city or has_state or pin_match) and not has_addr_kw and not is_explicit_addr and _has_product_keyword(lower):
            rem = clean_line
            if pin_match:
                rem = re.sub(rf"\b{re.escape(pin_match.group(1))}\b", " ", rem)
            for c_kw in sorted_cities:
                rem = re.sub(rf"\b{re.escape(c_kw)}\b", " ", rem, flags=re.IGNORECASE)
            for s_kw in sorted_states:
                rem = re.sub(rf"\b{re.escape(s_kw)}\b", " ", rem, flags=re.IGNORECASE)
            item["remaining"] = re.sub(r"\s{2,}", " ", rem).strip(" \t,;-")
            continue

        if (
            (has_addr_kw or has_street_num or is_explicit_addr or pin_match or dist_match or has_city or has_state)
            and not DEALERS_PREFIX_RE.match(clean_line)
            and not STANDALONE_FIELD_LABEL_RE.match(line.text.strip())
            and not _is_slogan_or_promo(clean_line)
            and not _has_company_suffix(lower)
        ):
            address_indices.add(idx)

    # Bridge 1-line gaps inside multi-line address block
    if len(address_indices) >= 2:
        sorted_idx = sorted(address_indices)
        for pos in range(len(sorted_idx) - 1):
            a_i, a_j = sorted_idx[pos], sorted_idx[pos + 1]
            if a_j - a_i == 2:
                mid = a_i + 1
                mid_item = pool[mid]
                mid_txt = _strip_label_prefix(mid_item["remaining"])
                if (
                    not mid_item["consumed"]
                    and mid_txt
                    and not _is_slogan_or_promo(mid_txt)
                    and not _has_company_suffix(mid_txt.lower())
                    and not any(re.search(rf"\b{re.escape(kw)}\b", mid_txt.lower()) for kw in DESIGNATION_KEYWORDS)
                ):
                    address_indices.add(mid)

    def _strip_city_state_pin(addr_piece: str) -> str:
        """Remove extracted city, state, and PIN from address line per Phase 3 spec."""
        cleaned = addr_piece
        pin_val = fields.get("pin_code", {}).get("value")
        if pin_val:
            cleaned = re.sub(rf"(?:pin(?:\s*code)?\s*[:\-]?\s*)?\b{re.escape(pin_val)}\b", " ", cleaned, flags=re.IGNORECASE)
        state_val = fields.get("state", {}).get("value")
        if state_val:
            cleaned = re.sub(rf"\b{re.escape(state_val)}\b", " ", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\btamilnadu\b", " ", cleaned, flags=re.IGNORECASE)
        city_val = fields.get("city", {}).get("value")
        if city_val:
            cleaned = re.sub(rf"\b{re.escape(city_val)}\b", " ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*[-,]\s*$", "", cleaned)
        cleaned = re.sub(r"^[-,\s]+", "", cleaned)
        cleaned = re.sub(r",\s*,+", ",", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned)
        return cleaned.strip(" ,;-")

    if address_indices:
        raw_addr_parts: list[tuple[str, float]] = []
        cleaned_addr_parts: list[tuple[str, float]] = []
        for i in sorted(address_indices):
            it = pool[i]
            piece = _strip_label_prefix(it["remaining"])
            if piece:
                raw_addr_parts.append((piece, it["line"].confidence))
                stripped_piece = _strip_city_state_pin(piece)
                if stripped_piece:
                    cleaned_addr_parts.append((stripped_piece, it["line"].confidence))
            _consume(it)

        chosen_parts = cleaned_addr_parts if cleaned_addr_parts else raw_addr_parts
        if chosen_parts:
            joined_addr = ", ".join(txt.rstrip(",") for txt, _ in chosen_parts if txt)
            avg_addr_conf = sum(c for _, c in chosen_parts) / len(chosen_parts)
            _set_field(
                "full_address",
                joined_addr,
                avg_addr_conf,
                ext_conf=0.90,
                validation_status="valid",
            )

    # -----------------------------------------------------------------------
    # 6. Company Name (explicit label -> business suffix -> tallest top-half non-person line)
    # -----------------------------------------------------------------------
    max_bottom = max((ln.top + ln.height for ln in lines), default=100.0)
    max_height = max((ln.height for ln in lines), default=1.0)

    def _valid_company_candidate(txt: str) -> bool:
        if not txt or len(txt) < 2:
            return False
        if STANDALONE_FIELD_LABEL_RE.match(txt) or DEALERS_PREFIX_RE.match(txt):
            return False
        if _is_slogan_or_promo(txt):
            return False
        if EMAIL_RE.search(txt) or ("@" in txt and not re.match(r"^@(?=[A-Z])", txt)):
            return False
        if re.search(r"\d{4,}", txt) or re.fullmatch(r"[\d\s\-()+]+", txt):
            return False
        if txt.count(",") >= 2:
            return False
        if re.sub(r"\s+", " ", txt.strip().lower()) in {pat for pat, _ in BUSINESS_TYPE_PATTERNS}:
            return False
        if any(re.search(rf"\b{re.escape(kw)}\b", _split_camel_tokens(txt).lower()) for kw in DESIGNATION_KEYWORDS):
            return False
        return True

    # 6a. Explicit "Company:" label
    for item in pool:
        if item["consumed"]:
            continue
        if re.match(r"^company(?:\s+name)?\s*[:\-]\s*", item["line"].text.strip(), re.IGNORECASE):
            val = _strip_label_prefix(item["remaining"])
            if _valid_company_candidate(val):
                c_ml_c, c_ml_lbl = _ml_for(item["idx"], "company_name")
                _set_field(
                    "company_name",
                    val,
                    item["line"].confidence,
                    ext_conf=0.95,
                    ml_conf=c_ml_c,
                    ml_label=c_ml_lbl,
                )
                _consume(item)
                break

    # 6b. Business suffix OR tallest top-half non-person line
    if "company_name" not in fields:
        best_company: tuple[int, str, float, float, bool] | None = None
        top_half_limit = max_bottom * 0.58

        for item in pool:
            if item["consumed"]:
                continue
            idx = item["idx"]
            line = item["line"]
            txt = _strip_label_prefix(item["remaining"])
            if not _valid_company_candidate(txt):
                continue
            lower = txt.lower()
            has_suffix = _has_company_suffix(lower)
            # Do not treat a line right above a designation as a company unless it has a business suffix
            next_is_desig = (
                idx + 1 < len(pool)
                and not pool[idx + 1]["consumed"]
                and any(
                    re.search(rf"\b{re.escape(kw)}\b", _split_camel_tokens(pool[idx + 1]["remaining"]).lower())
                    for kw in DESIGNATION_KEYWORDS
                )
                and not _has_company_suffix(pool[idx + 1]["remaining"].lower())
            )
            if not has_suffix and (next_is_desig or _is_person_name_candidate(txt)):
                continue
            is_big_headline = (line.height >= max_height * 0.75) and ("," not in txt) and (line.top <= top_half_limit or idx <= 2)
            if not has_suffix and _has_product_keyword(lower) and not is_big_headline:
                continue
            if not has_suffix and line.top > top_half_limit and idx > 2:
                continue

            score = (line.height / max_height) * 0.55
            if line.top <= top_half_limit or idx <= 2:
                score += 0.25
            if has_suffix:
                score += 0.65
            else:
                ml_c, ml_lbl = _ml_for(idx)
                if ml_lbl == "company_name" and ml_c >= 0.65:
                    score += 0.18
                elif ml_lbl == "contact_person" and ml_c >= 0.65:
                    score -= 0.35

            if best_company is None or score > best_company[2]:
                best_company = (idx, txt, score, line.confidence, has_suffix)

        if best_company and best_company[2] >= 0.50:
            win_idx, _, win_score, win_ocr_conf, win_has_suffix = best_company
            win_line = lines[win_idx]

            def _is_mergeable_header(cand_idx: int) -> bool:
                if cand_idx < 0 or cand_idx >= len(pool):
                    return False
                c_item = pool[cand_idx]
                if c_item["consumed"]:
                    return False
                c_txt = _strip_label_prefix(c_item["remaining"])
                c_lower = c_txt.lower()
                if not _valid_company_candidate(c_txt) or len(c_txt) > 60:
                    return False
                if _is_person_name_candidate(c_txt) and not _has_company_suffix(c_lower):
                    return False
                if re.sub(r"\s+", " ", c_lower) in {pat for pat, _ in BUSINESS_TYPE_PATTERNS}:
                    return False
                if _has_product_keyword(c_lower) and not _has_company_suffix(c_lower):
                    return False
                return True

            header_indices: list[int] = [win_idx]
            v_gap_limit = max(60.0, win_line.height * 2.5)

            anchor_top = win_line.top
            for i in range(win_idx - 1, -1, -1):
                cand = lines[i]
                if pool[i]["consumed"]:
                    # Skip consumed phone/email corners at top without breaking header merge
                    if cand.top <= top_half_limit:
                        continue
                    break
                if abs(anchor_top - cand.top) > v_gap_limit:
                    break
                c_txt = _strip_label_prefix(pool[i]["remaining"])
                if _is_mergeable_header(i) and (
                    cand.height >= win_line.height * 0.55 or c_txt.upper() == c_txt
                ):
                    header_indices.insert(0, i)
                    anchor_top = cand.top
                else:
                    break

            anchor_bottom = win_line.top + win_line.height
            for i in range(win_idx + 1, len(lines)):
                cand = lines[i]
                if pool[i]["consumed"]:
                    if cand.top <= top_half_limit:
                        continue
                    break
                if abs(cand.top - anchor_bottom) > v_gap_limit:
                    break
                c_txt = _strip_label_prefix(pool[i]["remaining"])
                if _is_mergeable_header(i) and (
                    cand.height >= win_line.height * 0.55 or _has_company_suffix(c_txt.lower())
                ):
                    header_indices.append(i)
                    anchor_bottom = cand.top + cand.height
                else:
                    break

            full_company = " ".join(_strip_label_prefix(pool[i]["remaining"]) for i in header_indices)
            ext_c = min(0.95, 0.75 + (0.18 if win_has_suffix else 0.0) + (0.07 if win_idx <= 2 else 0.0))
            val_status = "valid" if (win_has_suffix or win_score >= 0.70) else "needs_manual_review"
            val_reason = "" if val_status == "valid" else "No explicit company suffix; verify company name."
            comp_ml_c, comp_ml_lbl = _ml_for(win_idx, "company_name")
            _set_field(
                "company_name",
                full_company,
                win_ocr_conf,
                ext_conf=ext_c,
                validation_status=val_status,
                validation_reason=val_reason,
                ml_conf=comp_ml_c,
                ml_label=comp_ml_lbl,
            )
            for i in header_indices:
                _consume(pool[i])

    # -----------------------------------------------------------------------
    # 7 & 8. Designation & Person Names (from remaining unconsumed lines only)
    # -----------------------------------------------------------------------
    extracted_contacts: list[dict[str, Any]] = []
    kw_pattern = "|".join(re.escape(kw) for kw in sorted(DESIGNATION_KEYWORDS, key=len, reverse=True))

    for item in pool:
        if item["consumed"]:
            continue
        idx = item["idx"]
        line = item["line"]
        clean_line = _strip_label_prefix(item["remaining"])
        spaced_line = _split_camel_tokens(clean_line)
        lower = spaced_line.lower()

        if any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in DESIGNATION_KEYWORDS):
            if _has_company_suffix(lower):
                continue
            person_name = ""
            desig_val = spaced_line
            sep_match = re.match(r"^([A-Za-z.\s]{3,40}?)\s*[-|–,/]\s*(.+)$", spaced_line)
            if sep_match and any(
                re.search(rf"\b{re.escape(kw)}\b", sep_match.group(2).lower())
                for kw in DESIGNATION_KEYWORDS
            ):
                person_name = sep_match.group(1).strip()
                desig_val = sep_match.group(2).strip()
            else:
                starts_with_desig = bool(re.match(rf"^(?:{kw_pattern})\b", lower))
                inline_match = (
                    None
                    if starts_with_desig
                    else re.match(
                        rf"^([A-Za-z.]+(?:\s+[A-Za-z.]+){{0,2}})\s+((?:{kw_pattern})\b.*)$",
                        spaced_line,
                        re.IGNORECASE,
                    )
                )
                if inline_match and not any(
                    re.search(rf"\b{re.escape(kw)}\b", inline_match.group(1).lower())
                    for kw in DESIGNATION_KEYWORDS
                ):
                    person_name = inline_match.group(1).strip()
                    desig_val = inline_match.group(2).strip()

            _consume(item)

            # Look at adjacent unconsumed line above if person_name not inline
            if not person_name and idx > 0 and not pool[idx - 1]["consumed"]:
                prev_item = pool[idx - 1]
                cand_line = _strip_label_prefix(prev_item["remaining"])
                cand_lower = cand_line.lower()
                if (
                    cand_line
                    and not STANDALONE_FIELD_LABEL_RE.match(prev_item["line"].text.strip())
                    and not _has_company_suffix(cand_lower)
                    and not _has_product_keyword(cand_lower)
                    and not re.search(r"\d", cand_line)
                    and not EMAIL_RE.search(cand_line)
                    and not _is_slogan_or_promo(cand_line)
                    and not any(re.search(rf"\b{re.escape(kw)}\b", cand_lower) for kw in ADDRESS_KEYWORDS)
                ):
                    person_name = re.sub(r"([a-z]{3,})([A-Z])$", r"\1 \2", cand_line)
                    _consume(prev_item)

            if not extracted_contacts:
                if person_name:
                    _set_field("primary_contact_person", person_name, line.confidence, ext_conf=0.90)
                _set_field("designation", desig_val, line.confidence, ext_conf=0.88)
            extracted_contacts.append(
                {
                    "name": person_name,
                    "designation": desig_val,
                    "is_primary": len(extracted_contacts) == 0,
                    "confidence": round(min(line.confidence, 0.88), 2),
                    "source": side,
                }
            )

    # Standalone person-name candidates from remaining pool
    for item in pool:
        if item["consumed"]:
            continue
        txt = _strip_label_prefix(item["remaining"])
        if _is_person_name_candidate(txt):
            clean_name = txt.strip()
            if not any(c["name"].lower() == clean_name.lower() for c in extracted_contacts if c["name"]):
                ml_c, ml_lbl = _ml_for(item["idx"], "contact_person")
                if not extracted_contacts:
                    _set_field(
                        "primary_contact_person",
                        clean_name,
                        item["line"].confidence,
                        ext_conf=0.82,
                        ml_conf=ml_c,
                        ml_label=ml_lbl,
                    )
                elif len(extracted_contacts) == 1 and "secondary_contact_person" not in fields:
                    _set_field(
                        "secondary_contact_person",
                        clean_name,
                        item["line"].confidence,
                        ext_conf=0.78,
                        ml_conf=ml_c,
                        ml_label=ml_lbl,
                    )
                extracted_contacts.append(
                    {
                        "name": clean_name,
                        "designation": "",
                        "is_primary": len(extracted_contacts) == 0,
                        "confidence": round(min(item["line"].confidence, 0.82), 2),
                        "source": side,
                    }
                )
            _consume(item)

    # -----------------------------------------------------------------------
    # 9. Business Type + Remaining Lines -> Products / Materials / Equipment / Services
    # -----------------------------------------------------------------------
    lower_all = raw_text.lower()
    for bt_pattern, bt_label in BUSINESS_TYPE_PATTERNS:
        if re.search(rf"\b{re.escape(bt_pattern)}\b", lower_all):
            _set_field("business_type", bt_label, 0.88, ext_conf=0.88)
            break

    extracted_materials: list[dict[str, Any]] = []
    seen_mat_lower: set[str] = set()

    for item in pool:
        if item["consumed"]:
            continue
        rem = _strip_label_prefix(item["remaining"])
        if not rem or STANDALONE_FIELD_LABEL_RE.match(rem) or _is_slogan_or_promo(rem):
            continue
        if "@" in rem or re.match(r"^(?:fax|tel|mob|ph)\s*[:\-]", rem, re.IGNORECASE):
            continue
        rem = DEALERS_PREFIX_RE.sub("", rem).strip()
        if not rem:
            continue

        # Skip pure business-type descriptor lines like "Wholesale & Retail"
        rem_lower = re.sub(r"\s+", " ", rem.lower())
        if rem_lower in {pat for pat, _ in BUSINESS_TYPE_PATTERNS} or rem_lower in {"wholesale re tail", "wholesale retail"}:
            continue

        chunks = [c.strip(" .:-") for c in re.split(r"[,|•/&]+", rem) if c.strip(" .:-")]
        for chunk in chunks:
            if len(chunk) < 2 or _is_slogan_or_promo(chunk):
                continue
            if re.fullmatch(r"[\d\s\-()+.]+", chunk):
                continue
            if chunk.lower() in {"wholesale", "retail", "manufacturer", "supplier", "dealer", "distributor"}:
                continue
            key = chunk.lower()
            if key in seen_mat_lower:
                continue
            seen_mat_lower.add(key)
            cat_name, sub_name, evidence = map_item_to_category(chunk)
            extracted_materials.append(
                {
                    "name": chunk,
                    "item_type": _infer_item_type(chunk),
                    "category": cat_name,
                    "subcategory": sub_name,
                    "evidence_text": evidence,
                    "confidence": round(item["line"].confidence, 2),
                    "source": side,
                }
            )

    # Also match canonical catalog/synonym materials from remaining/product text (never from slogans)
    product_text = "\n".join(m["name"] for m in extracted_materials)
    suggested_mats = suggest_materials(product_text) if product_text else []
    if not suggested_mats and extracted_materials:
        suggested_mats = [m["name"] for m in extracted_materials]

    if extracted_materials:
        _set_field("equipment_supplied", ", ".join(m["name"] for m in extracted_materials), 0.85, ext_conf=0.85)
        _set_field("material_supplier_type", ", ".join(m["name"] for m in extracted_materials), 0.85, ext_conf=0.85)

    cat_slug, cat_conf = _classify_category(raw_text)
    if cat_slug:
        _set_field("business_category", cat_slug, cat_conf, ext_conf=cat_conf)

    return {
        "fields": fields,
        "contacts": extracted_contacts,
        "phones": all_phones,
        "emails": extracted_emails,
        "materials": extracted_materials,
        "suggested_materials": suggested_mats or [m["name"] for m in extracted_materials],
        "raw_text": raw_text,
        "additional_phones": [m["raw"] for m in mobiles[2:]] + [l["raw"] for l in landlines[1:]],
        "extra_mobiles": [(m["raw"], m["ocr_confidence"]) for m in mobiles[2:]],
    }


def parse_raw_text(raw_text_front: str, raw_text_back: str = "") -> dict[str, Any]:
    """Parse raw OCR text lines directly into merged structured supplier fields."""
    front_lines = [
        OCRLine(
            text=ln.strip(),
            confidence=0.90,
            bbox=[[0, idx * 24.0], [100, idx * 24.0], [100, idx * 24.0 + 20.0], [0, idx * 24.0 + 20.0]],
            height=20.0,
            top=idx * 24.0,
            left=0.0,
            reading_order=idx,
            source="front",
        )
        for idx, ln in enumerate(raw_text_front.splitlines())
        if ln.strip()
    ]
    front_res = extract_fields_from_lines(front_lines, side="front")
    back_res = None
    if raw_text_back.strip():
        back_lines = [
            OCRLine(
                text=ln.strip(),
                confidence=0.90,
                bbox=[[0, idx * 24.0], [100, idx * 24.0], [100, idx * 24.0 + 20.0], [0, idx * 24.0 + 20.0]],
                height=20.0,
                top=idx * 24.0,
                left=0.0,
                reading_order=idx,
                source="back",
            )
            for idx, ln in enumerate(raw_text_back.splitlines())
            if ln.strip()
        ]
        back_res = extract_fields_from_lines(back_lines, side="back")
    return merge_front_back(front_res, back_res)


def _bbox_rect(bbox: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [float(p[0]) for p in bbox]
    ys = [float(p[1]) for p in bbox]
    return min(xs), min(ys), max(xs), max(ys)


def _boxes_overlap(b1: list[list[float]], b2: list[list[float]]) -> bool:
    x1a, y1a, x2a, y2a = _bbox_rect(b1)
    x1b, y1b, x2b, y2b = _bbox_rect(b2)
    ix1 = max(x1a, x1b)
    iy1 = max(y1a, y1b)
    ix2 = min(x2a, x2b)
    iy2 = min(y2a, y2b)
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1.0, (x2a - x1a) * (y2a - y1a))
    area_b = max(1.0, (x2b - x1b) * (y2b - y1b))
    iou = inter / max(1.0, area_a + area_b - inter)
    min_ratio = inter / min(area_a, area_b)
    return iou >= 0.30 or min_ratio >= 0.45


def _merge_pass_lines_by_bbox(
    orig_lines: list[OCRLine],
    enh_lines: list[OCRLine],
) -> list[OCRLine]:
    """Merge original and enhanced OCR lines by bounding-box overlap, keeping higher confidence."""
    merged: list[OCRLine] = list(orig_lines)
    for e_line in enh_lines:
        matched_idx: int | None = None
        for idx, m_line in enumerate(merged):
            if _boxes_overlap(m_line.bbox, e_line.bbox):
                matched_idx = idx
                break
        if matched_idx is None:
            merged.append(e_line)
        else:
            existing = merged[matched_idx]
            if e_line.confidence > existing.confidence or (
                abs(e_line.confidence - existing.confidence) < 1e-4
                and len(re.sub(r"\W", "", e_line.text)) > len(re.sub(r"\W", "", existing.text))
            ):
                merged[matched_idx] = e_line
    return merged


def _orientation_score(lines: list[OCRLine]) -> tuple[int, float, int]:
    """Rank 0/90/180/270 rotations by readable validity and highest mean confidence."""
    if not lines:
        return (0, 0.0, 0)
    alnum_chars = sum(sum(1 for ch in ln.text if ch.isalnum()) for ln in lines)
    mean_conf = sum(ln.confidence for ln in lines) / len(lines)
    has_text = 1 if alnum_chars >= 4 else 0
    return (has_text, round(mean_conf, 4), min(alnum_chars, 200))


def run_ocr_on_card_side(
    image_bytes: bytes,
    side: str = "front",
    engine: OCRProvider | None = None,
    include_debug: bool = False,
) -> dict[str, Any]:
    """Preprocess card side, pick best 0/90/180/270 rotation by mean confidence, run 2-pass OCR & merge."""
    ocr = engine or get_ocr_engine()
    max_dim = int(current_app.config.get("MAX_IMAGE_DIMENSION", 2000)) if has_app_context() else 2000
    passes = preprocess_for_ocr_passes(image_bytes, max_dim=max_dim, min_short_side=1000)

    base_rgb = passes["original_rgb"]
    best_rot_k = 0
    best_rot_rgb = base_rgb
    best_orig_lines: list[OCRLine] = []
    best_rot_score = (-1, -1.0, -1)
    pass_comparison: list[dict[str, Any]] = []

    for rot_k in (0, 1, 2, 3):
        rot_rgb = rotate_image_90(base_rgb, rot_k)
        rot_lines = ocr.read(rot_rgb, side=side)
        rot_score = _orientation_score(rot_lines)
        mean_conf = round(
            sum(ln.confidence for ln in rot_lines) / len(rot_lines), 3
        ) if rot_lines else 0.0
        pass_comparison.append(
            {
                "pass": f"original_rot_{rot_k * 90}",
                "line_count": len(rot_lines),
                "mean_confidence": mean_conf,
                "score": rot_score[1],
            }
        )
        # Prefer upright 0-deg when upright already has solid readable text unless rotated is clearly higher (+0.05)
        if rot_k == 0:
            best_rot_score = rot_score
            best_rot_k = rot_k
            best_rot_rgb = rot_rgb
            best_orig_lines = rot_lines
        else:
            base_has_text, base_conf, base_chars = best_rot_score
            r_has_text, r_conf, r_chars = rot_score
            if (r_has_text > base_has_text) or (
                r_has_text == base_has_text
                and (
                    (base_conf < 0.70 and r_conf > base_conf)
                    or (r_conf >= base_conf + 0.05 and r_chars >= max(6, int(base_chars * 0.6)))
                )
            ):
                best_rot_score = rot_score
                best_rot_k = rot_k
                best_rot_rgb = rot_rgb
                best_orig_lines = rot_lines

    enh_gray = build_enhanced_gray(best_rot_rgb)
    enh_lines = ocr.read(enh_gray, side=side)
    enh_mean = round(
        sum(ln.confidence for ln in enh_lines) / len(enh_lines), 3
    ) if enh_lines else 0.0
    pass_comparison.append(
        {
            "pass": f"enhanced_rot_{best_rot_k * 90}",
            "line_count": len(enh_lines),
            "mean_confidence": enh_mean,
            "score": enh_mean,
        }
    )

    merged_lines = _merge_pass_lines_by_bbox(best_orig_lines, enh_lines)
    norm_lines = _normalize_reading_order(merged_lines, source=side)

    if not norm_lines:
        raise OCRExtractionError(
            f"No readable text detected on the {side} image. You can enter the details manually below."
        )

    parsed = extract_fields_from_lines(norm_lines, side=side)
    parsed["engine"] = ocr.engine_name
    parsed["winning_pass"] = f"merged_rot_{best_rot_k * 90}"
    parsed["pass_comparison"] = pass_comparison
    parsed["ocr_lines"] = [ln.to_dict() for ln in norm_lines]

    if include_debug:
        parsed["debug_images"] = {
            "original": encode_image_data_url(best_rot_rgb),
            "processed": encode_image_data_url(enh_gray),
        }

    return parsed


def _empty_field(source: str = "front") -> dict[str, Any]:
    return {
        "value": "",
        "confidence": 0.0,
        "ocr_confidence": 0.0,
        "ml_confidence": 0.0,
        "ml_label": "",
        "extraction_confidence": 0.0,
        "validation_status": "not_detected",
        "validation_reason": "",
        "source": source,
    }


def _ensure_field_meta(item: dict[str, Any], default_source: str = "front") -> dict[str, Any]:
    val = (item.get("value") or "").strip()
    conf = round(float(item.get("confidence", 0.0)), 2)
    return {
        "value": val,
        "confidence": conf,
        "ocr_confidence": round(float(item.get("ocr_confidence", conf)), 2),
        "ml_confidence": round(float(item.get("ml_confidence", 0.0)), 2),
        "ml_label": str(item.get("ml_label", "")),
        "extraction_confidence": round(float(item.get("extraction_confidence", conf)), 2),
        "validation_status": item.get("validation_status", "valid" if val else "not_detected"),
        "validation_reason": item.get("validation_reason", ""),
        "source": item.get("source", default_source),
    }


def merge_front_back(
    front_result: dict[str, Any],
    back_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge front and optional back OCR results, preferring validated over unvalidated and higher confidence."""
    all_fields = (
        "company_name",
        "primary_contact_person",
        "designation",
        "primary_mobile",
        "secondary_contact_person",
        "secondary_mobile",
        "landline",
        "gst_number",
        "email",
        "website",
        "full_address",
        "city",
        "district",
        "state",
        "pin_code",
        "business_category",
        "business_type",
        "material_supplier_type",
        "equipment_supplied",
    )
    conflict_check_fields = {
        "company_name",
        "primary_contact_person",
        "designation",
        "gst_number",
        "email",
        "website",
        "full_address",
        "city",
        "state",
        "pin_code",
    }

    front_fields = front_result.get("fields", {})
    back_fields = back_result.get("fields", {}) if back_result else {}

    merged: dict[str, dict[str, Any]] = {}
    conflicts: dict[str, list[dict[str, Any]]] = {}

    for key in all_fields:
        f_raw = front_fields.get(key)
        b_raw = back_fields.get(key)
        f_item = _ensure_field_meta(f_raw, "front") if f_raw and f_raw.get("value") else None
        b_item = _ensure_field_meta(b_raw, "back") if b_raw and b_raw.get("value") else None

        if f_item and b_item:
            f_rank = _VALIDATION_RANK.get(f_item["validation_status"], 0)
            b_rank = _VALIDATION_RANK.get(b_item["validation_status"], 0)
            # Never overwrite a validated value with an unvalidated/lower-rank one
            if b_rank > f_rank or (b_rank == f_rank and b_item["confidence"] > f_item["confidence"]):
                merged[key] = b_item
            else:
                merged[key] = f_item

            if key in conflict_check_fields:
                if f_item["value"].strip().lower() != b_item["value"].strip().lower():
                    conflicts[key] = [f_item, b_item]
        elif f_item:
            merged[key] = f_item
        elif b_item:
            merged[key] = b_item
        else:
            merged[key] = _empty_field("front")

    # Merge & deduplicate phones by normalized value (prefer validated, then higher confidence)
    merged_phones: list[dict[str, Any]] = []
    phone_by_norm: dict[str, int] = {}

    for side_res in (front_result, back_result):
        if not side_res:
            continue
        for p in side_res.get("phones", []):
            norm = p.get("normalized") or normalize_phone(p.get("raw")) or re.sub(r"\D", "", p.get("raw", ""))
            if not norm:
                continue
            rank = _VALIDATION_RANK.get(p.get("validation_status", "valid"), 0)
            conf = float(p.get("ocr_confidence", 0.8))
            if norm in phone_by_norm:
                idx = phone_by_norm[norm]
                cur = merged_phones[idx]
                cur_rank = _VALIDATION_RANK.get(cur.get("validation_status", "valid"), 0)
                cur_conf = float(cur.get("ocr_confidence", 0.8))
                if rank > cur_rank or (rank == cur_rank and conf > cur_conf):
                    merged_phones[idx] = dict(p, normalized=norm)
            else:
                phone_by_norm[norm] = len(merged_phones)
                merged_phones.append(dict(p, normalized=norm))

    # Sync primary/secondary mobile & landline from deduplicated merged_phones
    mobiles_merged = [p for p in merged_phones if p.get("type") != "landline"]
    landlines_merged = [p for p in merged_phones if p.get("type") == "landline"]
    if mobiles_merged:
        merged["primary_mobile"] = {
            "value": mobiles_merged[0]["raw"],
            "confidence": round(float(mobiles_merged[0].get("ocr_confidence", 0.9)), 2),
            "ocr_confidence": round(float(mobiles_merged[0].get("ocr_confidence", 0.9)), 2),
            "ml_confidence": 0.0,
            "ml_label": "",
            "extraction_confidence": float(mobiles_merged[0].get("ext_confidence", 0.9)),
            "validation_status": mobiles_merged[0].get("validation_status", "valid"),
            "validation_reason": mobiles_merged[0].get("validation_reason", ""),
            "source": mobiles_merged[0].get("source", "front"),
        }
    if len(mobiles_merged) > 1:
        merged["secondary_mobile"] = {
            "value": mobiles_merged[1]["raw"],
            "confidence": round(float(mobiles_merged[1].get("ocr_confidence", 0.9)), 2),
            "ocr_confidence": round(float(mobiles_merged[1].get("ocr_confidence", 0.9)), 2),
            "ml_confidence": 0.0,
            "ml_label": "",
            "extraction_confidence": float(mobiles_merged[1].get("ext_confidence", 0.9)),
            "validation_status": mobiles_merged[1].get("validation_status", "valid"),
            "validation_reason": mobiles_merged[1].get("validation_reason", ""),
            "source": mobiles_merged[1].get("source", "front"),
        }
    if landlines_merged:
        merged["landline"] = {
            "value": landlines_merged[0]["raw"],
            "confidence": round(float(landlines_merged[0].get("ocr_confidence", 0.88)), 2),
            "ocr_confidence": round(float(landlines_merged[0].get("ocr_confidence", 0.88)), 2),
            "ml_confidence": 0.0,
            "ml_label": "",
            "extraction_confidence": float(landlines_merged[0].get("ext_confidence", 0.88)),
            "validation_status": landlines_merged[0].get("validation_status", "valid"),
            "validation_reason": landlines_merged[0].get("validation_reason", ""),
            "source": landlines_merged[0].get("source", "front"),
        }

    additional_phones = [m["raw"] for m in mobiles_merged[2:]] + [l["raw"] for l in landlines_merged[1:]]

    # Merge & deduplicate emails by normalized value
    merged_emails: list[dict[str, Any]] = []
    email_by_addr: dict[str, int] = {}
    for side_res in (front_result, back_result):
        if not side_res:
            continue
        for em in side_res.get("emails", []):
            addr = (em.get("email") or "").strip().lower()
            if not addr:
                continue
            rank = _VALIDATION_RANK.get(em.get("validation_status", "valid"), 0)
            conf = float(em.get("confidence", 0.9))
            if addr in email_by_addr:
                idx = email_by_addr[addr]
                cur = merged_emails[idx]
                cur_rank = _VALIDATION_RANK.get(cur.get("validation_status", "valid"), 0)
                if rank > cur_rank or (rank == cur_rank and conf > float(cur.get("confidence", 0.0))):
                    merged_emails[idx] = dict(em, email=addr)
            else:
                email_by_addr[addr] = len(merged_emails)
                merged_emails.append(dict(em, email=addr, is_primary=len(merged_emails) == 0))

    # Merge contacts across front and back
    merged_contacts: list[dict[str, Any]] = []
    seen_contact_keys: set[str] = set()
    for side_res in (front_result, back_result):
        if not side_res:
            continue
        for c in side_res.get("contacts", []):
            key = f"{(c.get('name') or '').strip().lower()}|{(c.get('designation') or '').strip().lower()}"
            if not key.strip("|") or key in seen_contact_keys:
                continue
            seen_contact_keys.add(key)
            merged_contacts.append(
                {
                    "name": c.get("name", ""),
                    "designation": c.get("designation", ""),
                    "is_primary": len(merged_contacts) == 0,
                    "confidence": c.get("confidence", 0.85),
                    "source": c.get("source", "front"),
                }
            )

    # Union materials (front + back)
    merged_materials: list[dict[str, Any]] = []
    seen_mat_names: set[str] = set()
    for side_res in (front_result, back_result):
        if not side_res:
            continue
        for m in side_res.get("materials", []):
            m_name = (m.get("name") or "").strip()
            if not m_name or m_name.lower() in seen_mat_names:
                continue
            seen_mat_names.add(m_name.lower())
            merged_materials.append(dict(m))

    combined_mats: list[str] = []
    seen_mats: set[str] = set()
    for mat in (back_result or {}).get("suggested_materials", []) + front_result.get("suggested_materials", []):
        if mat.lower() not in seen_mats:
            combined_mats.append(mat)
            seen_mats.add(mat.lower())

    if combined_mats:
        mat_source = "back" if (back_result and back_result.get("suggested_materials")) else "front"
        merged["equipment_supplied"] = {
            "value": ", ".join(combined_mats),
            "confidence": 0.85,
            "ocr_confidence": 0.85,
            "extraction_confidence": 0.85,
            "validation_status": "valid",
            "validation_reason": "",
            "source": mat_source,
        }
        merged["material_supplier_type"] = dict(merged["equipment_supplied"])

    populated_confs = [v["confidence"] for v in merged.values() if v.get("value")]
    avg_conf = round(sum(populated_confs) / len(populated_confs), 2) if populated_confs else 0.0

    # Build Phase 3 save-contract nested structure + confidence & sources maps
    if not merged_contacts and (merged["primary_contact_person"]["value"] or merged["designation"]["value"]):
        merged_contacts.append(
            {
                "name": merged["primary_contact_person"]["value"],
                "designation": merged["designation"]["value"],
                "is_primary": True,
                "confidence": merged["primary_contact_person"]["confidence"] or merged["designation"]["confidence"],
                "source": merged["primary_contact_person"]["source"],
            }
        )
    if not merged_emails and merged["email"]["value"]:
        merged_emails.append(
            {
                "email": merged["email"]["value"],
                "is_primary": True,
                "source": merged["email"]["source"],
                "confidence": merged["email"]["confidence"],
            }
        )

    contract_fields = {
        "company": {
            "name": merged["company_name"]["value"],
            "type": merged["business_type"]["value"],
            "website": merged["website"]["value"],
            "gstin": merged["gst_number"]["value"],
        },
        "address": {
            "line": merged["full_address"]["value"],
            "city": merged["city"]["value"],
            "district": merged["district"]["value"],
            "state": merged["state"]["value"],
            "pincode": merged["pin_code"]["value"],
            "country": "India",
        },
        "contacts": [
            {
                "name": c["name"],
                "designation": c.get("designation", ""),
                "is_primary": bool(c.get("is_primary", False)),
            }
            for c in merged_contacts
        ],
        "phones": [
            {
                "raw": p["raw"],
                "normalized": p["normalized"],
                "type": p.get("type", "mobile"),
                "contact_index": 0 if idx == 0 and merged_contacts else None,
                "source": p.get("source", "front"),
            }
            for idx, p in enumerate(merged_phones)
        ],
        "emails": [
            {
                "email": e["email"],
                "is_primary": bool(e.get("is_primary", False)),
                "source": e.get("source", "front"),
            }
            for e in merged_emails
        ],
        "materials": [
            {
                "name": m["name"],
                "item_type": m.get("item_type", "product"),
                "category": m.get("category", ""),
                "subcategory": m.get("subcategory", ""),
                "evidence_text": m.get("evidence_text", ""),
            }
            for m in merged_materials
        ],
    }

    confidence_map = {
        "company.name": merged["company_name"]["confidence"],
        "company.type": merged["business_type"]["confidence"],
        "company.website": merged["website"]["confidence"],
        "company.gstin": merged["gst_number"]["confidence"],
        "address.line": merged["full_address"]["confidence"],
        "address.city": merged["city"]["confidence"],
        "address.district": merged["district"]["confidence"],
        "address.state": merged["state"]["confidence"],
        "address.pincode": merged["pin_code"]["confidence"],
        "contacts.0.name": merged["primary_contact_person"]["confidence"],
        "contacts.0.designation": merged["designation"]["confidence"],
        "phones.0.raw": merged["primary_mobile"]["confidence"],
        "phones.1.raw": merged["secondary_mobile"]["confidence"],
        "emails.0.email": merged["email"]["confidence"],
    }
    sources_map = {
        "company.name": merged["company_name"]["source"],
        "company.type": merged["business_type"]["source"],
        "company.website": merged["website"]["source"],
        "company.gstin": merged["gst_number"]["source"],
        "address.line": merged["full_address"]["source"],
        "address.city": merged["city"]["source"],
        "address.district": merged["district"]["source"],
        "address.state": merged["state"]["source"],
        "address.pincode": merged["pin_code"]["source"],
        "contacts.0.name": merged["primary_contact_person"]["source"],
        "contacts.0.designation": merged["designation"]["source"],
        "phones.0.raw": merged["primary_mobile"]["source"],
        "phones.1.raw": merged["secondary_mobile"]["source"],
        "emails.0.email": merged["email"]["source"],
    }

    raw_lines_all = list(front_result.get("ocr_lines", [])) + (
        list(back_result.get("ocr_lines", [])) if back_result else []
    )

    structured = {
        "company_name": merged["company_name"]["value"],
        "contact_number": merged["primary_mobile"]["value"],
        "secondary_contact_number": merged["secondary_mobile"]["value"],
        "email": merged["email"]["value"],
        "gst_number": merged["gst_number"]["value"],
        "address": merged["full_address"]["value"],
        "material_supplier_type": merged["material_supplier_type"]["value"],
        "products_supplied": merged["equipment_supplied"]["value"],
        "business_type": merged["business_type"]["value"],
    }

    return {
        "structured": structured,
        "contract_fields": contract_fields,
        "confidence": confidence_map,
        "sources": sources_map,
        "raw_lines": raw_lines_all,
        "fields": merged,
        "conflicts": conflicts,
        "additional_phones": additional_phones,
        "suggested_materials": combined_mats,
        "raw_text": {
            "front": front_result.get("raw_text", ""),
            "back": back_result.get("raw_text", "") if back_result else "",
        },
        "ocr_lines": {
            "front": front_result.get("ocr_lines", []),
            "back": back_result.get("ocr_lines", []) if back_result else [],
        },
        "pass_comparison": {
            "front": front_result.get("pass_comparison", []),
            "back": back_result.get("pass_comparison", []) if back_result else [],
        },
        "debug_images": {
            "front": front_result.get("debug_images", {}),
            "back": back_result.get("debug_images", {}) if back_result else {},
        },
        "avg_confidence": avg_conf,
        "engine": front_result.get("engine", "rapidocr"),
    }
