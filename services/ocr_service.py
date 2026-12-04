"""Swappable OCR engine interface (PaddleOCR/EasyOCR), Indian card parser, and material matcher."""

from __future__ import annotations

import logging
import re
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from flask import current_app, has_app_context

from database.db import normalize_phone
from services.image_service import (
    encode_image_data_url,
    preprocess_for_ocr_passes,
    rotate_image_90,
)
from services.ml_classifier import FieldClassifier

logger = logging.getLogger(__name__)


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
        """Serialize OCR segment for debugging and inspection."""
        return {
            "text": self.text,
            "confidence": round(float(self.confidence), 4),
            "bbox": self.bbox,
            "height": round(float(self.height), 1),
            "top": round(float(self.top), 1),
            "left": round(float(self.left), 1),
            "reading_order": self.reading_order,
            "source": self.source,
        }


def _normalize_reading_order(lines: list[OCRLine], source: str = "front") -> list[OCRLine]:
    """Order OCR lines top-to-bottom, left-to-right using row clustering and assign reading_order."""
    if not lines:
        return []
    sorted_by_top = sorted(lines, key=lambda l: (l.top, l.left))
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
        row.sort(key=lambda l: l.left)
        for ln in row:
            ln.reading_order = idx
            ln.source = source
            ordered.append(ln)
            idx += 1
    return ordered


class BaseOCREngine(ABC):
    """Abstract OCR engine interface supporting PaddleOCR and EasyOCR."""

    engine_name: str = "base"

    @abstractmethod
    def extract_lines(self, image: np.ndarray) -> list[OCRLine]:
        """Run OCR on an image array and return structured OCRLine items."""


class PaddleOCREngine(BaseOCREngine):
    """CPU-only lazy-loaded singleton PaddleOCR reader."""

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
    def _get_reader(cls) -> Any:
        if cls._reader is not None:
            return cls._reader

        with cls._lock:
            if cls._reader is not None:
                return cls._reader

            from paddleocr import PaddleOCR

            logger.info("Lazy-loading PaddleOCR reader (lang=en, use_gpu=False)...")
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


class RapidOCREngine(BaseOCREngine):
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
    def _get_reader(cls) -> Any:
        if cls._reader is not None:
            return cls._reader

        with cls._lock:
            if cls._reader is not None:
                return cls._reader

            from rapidocr_onnxruntime import RapidOCR

            logger.info("Lazy-loading RapidOCR (bundled PaddleOCR ONNX) reader...")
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


class EasyOCREngine(BaseOCREngine):
    """CPU-only lazy-loaded singleton EasyOCR reader."""

    engine_name: str = "easyocr"
    _reader: Any = None
    _lock = threading.Lock()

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

            logger.info("Lazy-loading EasyOCR reader (languages=%s, gpu=%s)...", languages, gpu)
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


def get_ocr_engine(engine_name: str | None = None) -> BaseOCREngine:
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
GSTIN_RE = re.compile(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1})\b")
GSTIN_CANDIDATE_RE = re.compile(r"\b([0-9]{2}[A-Z0-9]{12,14})\b")
PIN_RE = re.compile(r"(?<!\d)([1-9][0-9]{5})(?!\d)")
INDIAN_MOBILE_RE = re.compile(
    r"(?<!\d)(?:\+?91[\s\-.]?|0)?([6-9]\d{4}[\s\-.]?\d{5})(?!\d)"
)
LANDLINE_RE = re.compile(
    r"(?<!\d)(?:\+?91[\s\-.]?)?(\(?0\d{2,4}\)?[\s\-.]?\d{3,4}[\s\-.]?\d{4})(?!\d)"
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
    r"^(?:company(?:\s+name)?|address|addr|office|works|email|e-mail|mail|gstin(?:/uin)?|gst|uin|state|district|dist|city|pin(?:\s*code)?|pincode|mobile|mob|phone|ph|tel|cell|web|website|material\s*supplier|products?|business\s*type)\s*[:\-]\s*",
    re.IGNORECASE,
)
PHONE_LABEL_RE = re.compile(
    r"\b(?:mob(?:ile)?|phone|ph|tel|cell|call|contact|m|t)\s*[:.\-]?\s*([+\d\(\)][+\d\s\-().]{6,20}\d)",
    re.IGNORECASE,
)

SLOGAN_PHRASES: tuple[str, ...] = (
    "thank you", "thanks", "visit again", "welcome", "tagline", "slogan",
    "your trust", "best service", "best price", "fresh quality", "healthy life",
    "fresh vegetables", "fresh fruits", "we serve", "committed to", "delivering excellence",
    "fresh every day", "quality is our", "customer satisfaction", "all kinds of",
    "deals in", "we deal in", "suppliers of", "wholesale & retail", "wholesale and retail",
    "open all days", "home delivery", "follow us", "like us", "scan qr",
)

_GST_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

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
    "kozhikode", "mysuru", "mysore", "mangaluru", "mangalore", "noida", "gurugram",
    "gurgaon", "bhubaneswar", "dehradun",
}

DESIGNATION_KEYWORDS: tuple[str, ...] = (
    "managing director", "director", "chief executive", "ceo", "cto", "cfo", "coo",
    "founder", "co-founder", "proprietor", "partner", "president", "vice president",
    "vp", "general manager", "manager", "assistant manager", "head", "lead",
    "executive", "officer", "engineer", "architect", "consultant", "advocate",
    "chartered accountant", "doctor", "coordinator", "supervisor", "specialist",
    "representative", "dealer", "distributor", "sales",
)

COMPANY_SUFFIXES: tuple[str, ...] = (
    "pvt ltd", "pvt. ltd.", "private limited", "ltd", "limited", "llp", "inc", "llc",
    "enterprises", "enterprise", "traders", "trading", "industries", "industrial",
    "solutions", "technologies", "technology", "tech", "systems", "services",
    "associates", "corporation", "corp", "co.", "agency", "agencies", "exports", "imports",
    "impex", "pharma", "pharmaceuticals", "builders", "infra", "infrastructure",
    "group", "studio", "works", "india", "international", "logistics", "engineering",
    "engineers", "automation", "controls", "machinery", "equipments", "equipment",
    "suppliers", "distributors", "hardware", "electricals", "electronics",
    "hydraulics", "pneumatics", "bearings", "steels", "metals", "polymers",
    "plastics", "chemicals", "packaging", "components", "spares",
    "farm fresh", "farms", "foods", "agro", "mart", "emporium", "stores",
)

ADDRESS_KEYWORDS: tuple[str, ...] = (
    "road", "rd", "street", "st", "nagar", "colony", "plot", "floor", "flr",
    "block", "sector", "phase", "cross", "main", "layout", "complex", "tower",
    "plaza", "building", "bldg", "marg", "chowk", "area", "estate", "midc",
    "gidc", "opp", "near", "behind", "pin", "lane", "avenue", "arcade", "park",
    "village", "post", "taluk", "no.", "door", "feet", "industrial", "circle",
    "square", "highway", "bypass",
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


VALID_GST_STATE_CODES: set[str] = {f"{i:02d}" for i in range(1, 39)} | {"97", "99"}
PAN_STRUCTURE_RE = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")


def validate_gstin_detailed(gstin: str) -> dict[str, Any]:
    """Validate 15-char GSTIN: state code, PAN structure, entity/Z, and mod-36 checksum."""
    code = re.sub(r"[\s\-]+", "", (gstin or "").strip().upper())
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


def _is_person_name_candidate(txt: str) -> bool:
    """Check if a line looks like a 2-4 word human name (Title Case, ALL CAPS, or initials)."""
    clean = _strip_honorific(_strip_label_prefix(txt))
    lower = clean.lower()
    words = clean.split()
    if not (2 <= len(words) <= 4):
        return False
    if _is_slogan_or_promo(clean):
        return False
    if re.search(r"\d", clean) or EMAIL_RE.search(clean):
        return False
    if any(re.search(rf"\b{re.escape(sfx)}\b", lower) for sfx in COMPANY_SUFFIXES):
        return False
    if any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in ADDRESS_KEYWORDS):
        return False
    if any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in DESIGNATION_KEYWORDS):
        return False
    if any(re.search(rf"\b{re.escape(st)}\b", lower) for st in INDIAN_STATES):
        return False
    if any(re.search(rf"\b{re.escape(c)}\b", lower) for c in MAJOR_INDIAN_CITIES):
        return False
    if any(
        re.search(rf"\b{re.escape(syn)}\b", lower)
        for syns in MATERIAL_SYNONYMS.values()
        for syn in syns
    ):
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


def extract_fields_from_lines(lines: list[OCRLine], side: str = "front") -> dict[str, Any]:
    """Extract structured supplier fields, OCR/ML/extraction confidences, and validation status."""
    raw_text = "\n".join(line.text for line in lines)
    fields: dict[str, dict[str, Any]] = {}
    ml_preds = FieldClassifier.get_instance().predict_lines(lines)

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
        combined = round(min(ocr_c, ext_c) if validation_status != "invalid" else min(ocr_c, 0.55), 2)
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

    # 1. Email & Website (strictly separated)
    email_domains: set[str] = set()
    for line in lines:
        for match in EMAIL_RE.finditer(line.text):
            email_val = match.group(0).lower()
            is_valid, reason = validate_email(email_val)
            email_domains.add(email_val.split("@", 1)[1])
            _set_field(
                "email",
                email_val,
                line.confidence,
                ext_conf=0.96 if is_valid else 0.50,
                validation_status="valid" if is_valid else "invalid",
                validation_reason=reason,
            )

    valid_tlds = {
        "com", "in", "org", "net", "co", "io", "biz", "info", "edu", "gov",
        "ai", "tech", "online", "shop", "store", "me", "us", "uk", "de",
    }
    for line in lines:
        line_no_email = EMAIL_RE.sub(" ", line.text)
        line_no_email = re.sub(r"\bwww\s+", "www.", line_no_email, flags=re.IGNORECASE)
        line_no_email = re.sub(r"\s*\.\s*", ".", line_no_email)
        for match in WEBSITE_RE.finditer(line_no_email):
            raw_match = match.group(0)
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
                ext_conf=0.92 if (has_web_prefix and is_valid) else (0.82 if is_valid else 0.45),
                validation_status="valid" if is_valid else "invalid",
                validation_reason=reason,
            )

    # 2. GSTIN (official 15-char structure, state code, PAN structure, entity, mod-36 checksum)
    found_gstins: set[str] = set()
    for line in lines:
        upper_no_space = re.sub(r"\s+", "", line.text.upper())
        for match in GSTIN_RE.finditer(upper_no_space):
            gst_val = match.group(1)
            found_gstins.add(gst_val)
            gst_check = validate_gstin_detailed(gst_val)
            _set_field(
                "gst_number",
                gst_val,
                line.confidence,
                ext_conf=0.96 if gst_check["is_valid"] else 0.55,
                validation_status=gst_check["status"],
                validation_reason=gst_check["reason"],
            )
        if "gst_number" not in fields:
            has_gst_label = bool(re.search(r"\b(?:gst|gstin|uin)\b", line.text, re.IGNORECASE))
            for cand_match in GSTIN_CANDIDATE_RE.finditer(upper_no_space):
                cand_gst = cand_match.group(1)
                if not has_gst_label and len(cand_gst) != 15:
                    continue
                if len(cand_gst) >= 14:
                    found_gstins.add(cand_gst)
                    gst_check = validate_gstin_detailed(cand_gst)
                    _set_field(
                        "gst_number",
                        cand_gst,
                        line.confidence,
                        ext_conf=0.45,
                        validation_status="invalid",
                        validation_reason=gst_check["reason"] or "Invalid GSTIN format/checksum.",
                    )
                    break

    # 3. Phones: Indian Mobile, International, Landline/STD, and labeled candidates
    mobiles: list[dict[str, Any]] = []
    landlines: list[dict[str, Any]] = []
    seen_phone_norms: set[str] = set()

    def _sanitized_for_phone(text: str) -> str:
        s = text
        for gst in found_gstins:
            s = re.sub(re.escape(gst), " ", s, flags=re.IGNORECASE)
        return s

    for line in lines:
        sanitized = _sanitized_for_phone(line.text)
        # 3a. Indian mobile numbers (+91 / 0 / 10-digit)
        for match in INDIAN_MOBILE_RE.finditer(sanitized):
            full_printed = _strip_label_prefix(match.group(0)).strip()
            norm = normalize_phone(match.group(1))
            if norm and len(norm) == 10 and norm not in seen_phone_norms:
                seen_phone_norms.add(norm)
                mobiles.append(
                    {
                        "value": full_printed,
                        "norm": norm,
                        "ocr_confidence": line.confidence,
                        "ext_confidence": 0.94,
                        "validation_status": "valid",
                        "validation_reason": "",
                    }
                )
        # 3b. International numbers (+<country> ...)
        for match in INTL_PHONE_RE.finditer(sanitized):
            full_printed = match.group(1).strip()
            digits_only = re.sub(r"\D", "", full_printed)
            if 7 <= len(digits_only) <= 15 and digits_only not in seen_phone_norms:
                seen_phone_norms.add(digits_only)
                mobiles.append(
                    {
                        "value": full_printed,
                        "norm": digits_only,
                        "ocr_confidence": line.confidence,
                        "ext_confidence": 0.88,
                        "validation_status": "valid",
                        "validation_reason": "International format",
                    }
                )
        # 3c. Landlines & STD codes
        for match in LANDLINE_RE.finditer(sanitized):
            raw_landline = match.group(1).strip()
            digits_only = re.sub(r"\D", "", raw_landline)
            if 8 <= len(digits_only) <= 12 and digits_only not in seen_phone_norms:
                seen_phone_norms.add(digits_only)
                landlines.append(
                    {
                        "value": raw_landline,
                        "norm": digits_only,
                        "ocr_confidence": line.confidence,
                        "ext_confidence": 0.88,
                        "validation_status": "valid",
                        "validation_reason": "",
                    }
                )
        # 3c-2. Hyphenated phone numbers (e.g., 123-456-7890 / +123-456-7890)
        for match in HYPHEN_PHONE_RE.finditer(sanitized):
            raw_hyph = match.group(1).strip()
            digits_only = re.sub(r"\D", "", raw_hyph)
            if 10 <= len(digits_only) <= 13 and digits_only not in seen_phone_norms:
                seen_phone_norms.add(digits_only)
                mobiles.append(
                    {
                        "value": raw_hyph,
                        "norm": digits_only,
                        "ocr_confidence": line.confidence,
                        "ext_confidence": 0.86,
                        "validation_status": "valid",
                        "validation_reason": "Hyphenated format",
                    }
                )
        # 3d. Labeled phone fallback (preserve invalid/partial candidates for manual review)
        for match in PHONE_LABEL_RE.finditer(sanitized):
            cand_raw = match.group(1).strip()
            digits_only = re.sub(r"\D", "", cand_raw)
            norm10 = digits_only[-10:] if len(digits_only) >= 10 else digits_only
            if digits_only and digits_only not in seen_phone_norms and norm10 not in seen_phone_norms:
                if len(digits_only) < 7 or len(digits_only) > 15:
                    seen_phone_norms.add(digits_only)
                    mobiles.append(
                        {
                            "value": cand_raw,
                            "norm": digits_only,
                            "ocr_confidence": line.confidence,
                            "ext_confidence": 0.45,
                            "validation_status": "invalid",
                            "validation_reason": f"Unusual phone length ({len(digits_only)} digits).",
                        }
                    )

    if mobiles:
        m0 = mobiles[0]
        _set_field(
            "primary_mobile",
            m0["value"],
            m0["ocr_confidence"],
            ext_conf=m0["ext_confidence"],
            validation_status=m0["validation_status"],
            validation_reason=m0["validation_reason"],
        )
    if len(mobiles) > 1:
        m1 = mobiles[1]
        _set_field(
            "secondary_mobile",
            m1["value"],
            m1["ocr_confidence"],
            ext_conf=m1["ext_confidence"],
            validation_status=m1["validation_status"],
            validation_reason=m1["validation_reason"],
        )
    if landlines:
        ll = landlines[0]
        _set_field(
            "landline",
            ll["value"],
            ll["ocr_confidence"],
            ext_conf=ll["ext_confidence"],
            validation_status=ll["validation_status"],
            validation_reason=ll["validation_reason"],
        )

    # 4. PIN Code, State, District, City, Address (with multi-line bridging)
    address_indices: set[int] = set()
    for idx, line in enumerate(lines):
        clean_line = _strip_label_prefix(line.text)
        lower = clean_line.lower()

        pin_match = PIN_RE.search(clean_line)
        if pin_match:
            pin_val = pin_match.group(1)
            if not any(pin_val in m["norm"] for m in mobiles) and not any(
                pin_val in g for g in found_gstins
            ):
                _set_field("pin_code", pin_val, line.confidence, ext_conf=0.92, validation_status="valid")

        for state_key, state_proper in INDIAN_STATES.items():
            if re.search(rf"\b{re.escape(state_key)}\b", lower):
                _set_field("state", state_proper, line.confidence, ext_conf=0.92, validation_status="valid")
                break

        if "state" not in fields:
            for abbr, state_proper in STATE_ABBREVIATIONS.items():
                if re.search(rf"\b{abbr}\b", clean_line):
                    _set_field("state", state_proper, line.confidence, ext_conf=0.75, validation_status="uncertain", validation_reason="Matched state abbreviation.")
                    break

        dist_match = DISTRICT_RE.search(clean_line)
        if dist_match:
            dist_raw = (dist_match.group(1) or dist_match.group(2) or "").strip(" ,.-")
            if dist_raw:
                _set_field("district", dist_raw.title(), line.confidence, ext_conf=0.88, validation_status="valid")

        for city_name in MAJOR_INDIAN_CITIES:
            if re.search(rf"\b{re.escape(city_name)}\b", lower):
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

        has_addr_kw = any(re.search(rf"\b{kw}\b", lower) for kw in ADDRESS_KEYWORDS)
        has_city_or_state = any(
            re.search(rf"\b{re.escape(c)}\b", lower) for c in MAJOR_INDIAN_CITIES
        ) or any(re.search(rf"\b{re.escape(s)}\b", lower) for s in INDIAN_STATES)
        is_explicit_addr = bool(
            re.match(r"^(?:address|addr|office|works)\s*[:\-]", line.text.strip(), re.IGNORECASE)
        )
        if (
            (has_addr_kw or is_explicit_addr or pin_match or dist_match or has_city_or_state)
            and not EMAIL_RE.search(clean_line)
            and not INDIAN_MOBILE_RE.search(clean_line)
            and not INTL_PHONE_RE.search(clean_line)
            and not GSTIN_RE.search(clean_line.upper())
            and not _is_slogan_or_promo(clean_line)
        ):
            address_indices.add(idx)

    # Bridge single-line gaps inside a multi-line address block (e.g., locality/area line)
    if len(address_indices) >= 2:
        sorted_idx = sorted(address_indices)
        for pos in range(len(sorted_idx) - 1):
            a_i, a_j = sorted_idx[pos], sorted_idx[pos + 1]
            if a_j - a_i == 2:
                mid = a_i + 1
                mid_txt = _strip_label_prefix(lines[mid].text)
                if (
                    mid_txt
                    and not EMAIL_RE.search(mid_txt)
                    and not INDIAN_MOBILE_RE.search(mid_txt)
                    and not INTL_PHONE_RE.search(mid_txt)
                    and not GSTIN_RE.search(mid_txt.upper())
                    and not _is_slogan_or_promo(mid_txt)
                    and not any(re.search(rf"\b{re.escape(sfx)}\b", mid_txt.lower()) for sfx in COMPANY_SUFFIXES)
                    and not any(re.search(rf"\b{re.escape(kw)}\b", mid_txt.lower()) for kw in DESIGNATION_KEYWORDS)
                ):
                    address_indices.add(mid)

    if address_indices:
        ordered_addr = [
            (_strip_label_prefix(lines[i].text), lines[i].confidence)
            for i in sorted(address_indices)
        ]
        joined_addr = ", ".join(txt.rstrip(",") for txt, _ in ordered_addr if txt)
        avg_addr_conf = sum(c for _, c in ordered_addr) / len(ordered_addr)
        _set_field(
            "full_address",
            joined_addr,
            avg_addr_conf,
            ext_conf=0.90 if len(ordered_addr) >= 1 else 0.70,
            validation_status="valid",
        )

    # 5. Designation, Primary & Secondary Contact Persons (never combined)
    designation_line_idx: int | None = None
    for idx, line in enumerate(lines):
        clean_line = _strip_label_prefix(line.text)
        lower = clean_line.lower()
        if any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in DESIGNATION_KEYWORDS):
            if not any(re.search(rf"\b{re.escape(sfx)}\b", lower) for sfx in COMPANY_SUFFIXES):
                sep_match = re.match(r"^([A-Za-z.\s]{3,40}?)\s*[-|–,/]\s*(.+)$", clean_line)
                if sep_match and any(
                    re.search(rf"\b{re.escape(kw)}\b", sep_match.group(2).lower())
                    for kw in DESIGNATION_KEYWORDS
                ):
                    _set_field("primary_contact_person", sep_match.group(1), line.confidence, ext_conf=0.90)
                    _set_field("designation", sep_match.group(2), line.confidence, ext_conf=0.90)
                else:
                    # Also handle "Name Designation" without separator (e.g., "Selvam CEO & Founder")
                    kw_pattern = "|".join(re.escape(kw) for kw in sorted(DESIGNATION_KEYWORDS, key=len, reverse=True))
                    starts_with_desig = bool(re.match(rf"^(?:{kw_pattern})\b", lower))
                    inline_match = (
                        None
                        if starts_with_desig
                        else re.match(
                            rf"^([A-Za-z.]+(?:\s+[A-Za-z.]+){{0,2}})\s+((?:{kw_pattern})\b.*)$",
                            clean_line,
                            re.IGNORECASE,
                        )
                    )
                    if inline_match and not any(
                        re.search(rf"\b{re.escape(kw)}\b", inline_match.group(1).lower())
                        for kw in DESIGNATION_KEYWORDS
                    ):
                        _set_field("primary_contact_person", inline_match.group(1), line.confidence, ext_conf=0.86)
                        _set_field("designation", inline_match.group(2), line.confidence, ext_conf=0.86)
                    else:
                        _set_field("designation", clean_line, line.confidence, ext_conf=0.88)
                designation_line_idx = idx
                break

    if designation_line_idx is not None and designation_line_idx > 0 and "primary_contact_person" not in fields:
        cand_line = _strip_label_prefix(lines[designation_line_idx - 1].text)
        cand_lower = cand_line.lower()
        if (
            cand_line
            and not any(re.search(rf"\b{re.escape(sfx)}\b", cand_lower) for sfx in COMPANY_SUFFIXES)
            and not re.search(r"\d{3,}", cand_line)
            and not EMAIL_RE.search(cand_line)
            and not _is_slogan_or_promo(cand_line)
            and (designation_line_idx - 1) not in address_indices
        ):
            _set_field(
                "primary_contact_person",
                cand_line,
                lines[designation_line_idx - 1].confidence,
                ext_conf=0.88,
            )

    person_candidates: list[tuple[int, str, float]] = []
    for idx, line in enumerate(lines):
        if idx in address_indices:
            continue
        ml_c, ml_lbl = _ml_for(idx)
        if ml_lbl == "company_name" and ml_c >= 0.72:
            continue
        if _is_person_name_candidate(line.text):
            person_candidates.append((idx, _strip_label_prefix(line.text), line.confidence))

    if "primary_contact_person" not in fields and person_candidates:
        p_idx, p_val, p_conf = person_candidates[0]
        p_ml_c, p_ml_lbl = _ml_for(p_idx, "contact_person")
        _set_field(
            "primary_contact_person",
            p_val,
            p_conf,
            ext_conf=0.78,
            validation_status="valid",
            ml_conf=p_ml_c,
            ml_label=p_ml_lbl,
        )

    primary_person_val = fields.get("primary_contact_person", {}).get("value", "")
    for c_idx, cand_name, cand_conf in person_candidates:
        if cand_name.lower() != primary_person_val.lower():
            s_ml_c, s_ml_lbl = _ml_for(c_idx, "contact_person")
            _set_field(
                "secondary_contact_person",
                cand_name,
                cand_conf,
                ext_conf=0.76,
                ml_conf=s_ml_c,
                ml_label=s_ml_lbl,
            )
            break

    # 6. Company Name (explicit label OR suffix keywords + largest bbox / top position + ML signal)
    for idx, line in enumerate(lines):
        if re.match(r"^company(?:\s+name)?\s*[:\-]\s*", line.text.strip(), re.IGNORECASE):
            c_ml_c, c_ml_lbl = _ml_for(idx, "company_name")
            _set_field(
                "company_name",
                _strip_label_prefix(line.text),
                line.confidence,
                ext_conf=0.95,
                ml_conf=c_ml_c,
                ml_label=c_ml_lbl,
            )
            break

    if "company_name" not in fields:
        best_company: tuple[int, str, float, float, bool] | None = None
        max_height = max((l.height for l in lines), default=1.0)
        total_lines = max(1, len(lines))
        for idx, line in enumerate(lines):
            txt = _strip_label_prefix(line.text)
            lower = txt.lower()
            if EMAIL_RE.search(txt) or INDIAN_MOBILE_RE.search(txt) or INTL_PHONE_RE.search(txt) or GSTIN_RE.search(txt.upper()):
                continue
            if _is_slogan_or_promo(txt):
                continue
            if idx in address_indices and not any(
                re.search(rf"\b{re.escape(sfx)}\b", lower) for sfx in COMPANY_SUFFIXES
            ):
                continue
            if txt in (
                fields.get("primary_contact_person", {}).get("value"),
                fields.get("secondary_contact_person", {}).get("value"),
                fields.get("designation", {}).get("value"),
            ):
                continue

            has_suffix = any(re.search(rf"\b{re.escape(sfx)}\b", lower) for sfx in COMPANY_SUFFIXES)
            score = (line.height / max_height) * 0.55
            if idx <= 2:
                score += 0.25
            elif idx >= total_lines - 1:
                score -= 0.25
            if has_suffix:
                score += 0.65
            else:
                ml_c, ml_lbl = _ml_for(idx)
                if ml_lbl == "company_name" and ml_c >= 0.65:
                    score += 0.18
                elif ml_lbl == "contact_person" and ml_c >= 0.65:
                    score -= 0.35
            if any(
                re.search(rf"\b{re.escape(syn)}\b", lower)
                for syns in MATERIAL_SYNONYMS.values()
                for syn in syns
            ) and not has_suffix:
                score -= 0.45

            if best_company is None or score > best_company[2]:
                best_company = (idx, txt, score, line.confidence, has_suffix)

        if best_company and best_company[2] >= 0.55:
            win_idx, _, win_score, win_ocr_conf, win_has_suffix = best_company
            win_line = lines[win_idx]

            def _is_mergeable_header(cand_idx: int) -> bool:
                if cand_idx < 0 or cand_idx >= len(lines):
                    return False
                if designation_line_idx is not None and cand_idx == designation_line_idx:
                    return False
                raw_cand = lines[cand_idx].text.strip()
                if re.match(r"^(?:web(?:site)?|e-?mail|mob(?:ile)?|tel|phone|gst(?:in)?|addr(?:ess)?)\s*[:\-]", raw_cand, re.IGNORECASE):
                    return False
                c_txt = _strip_label_prefix(raw_cand)
                c_lower = c_txt.lower()
                if not c_txt or len(c_txt) < 2 or len(c_txt) > 60:
                    return False
                c_dot_norm = re.sub(r"\s*\.\s*", ".", c_txt)
                if (
                    EMAIL_RE.search(c_txt)
                    or INDIAN_MOBILE_RE.search(c_txt)
                    or INTL_PHONE_RE.search(c_txt)
                    or GSTIN_RE.search(c_txt.upper())
                    or PIN_RE.search(c_txt)
                    or "www." in c_dot_norm.lower()
                    or "http://" in c_dot_norm.lower()
                    or "https://" in c_dot_norm.lower()
                ):
                    return False
                if _is_slogan_or_promo(c_txt) or cand_idx in address_indices:
                    return False
                if c_txt in (
                    fields.get("primary_contact_person", {}).get("value"),
                    fields.get("secondary_contact_person", {}).get("value"),
                    fields.get("designation", {}).get("value"),
                ):
                    return False
                if any(
                    re.search(rf"\b{re.escape(syn)}\b", c_lower)
                    for syns in MATERIAL_SYNONYMS.values()
                    for syn in syns
                ) and not any(re.search(rf"\b{re.escape(sfx)}\b", c_lower) for sfx in COMPANY_SUFFIXES):
                    return False
                return True

            header_indices: list[int] = [win_idx]
            v_gap_limit = max(60.0, win_line.height * 2.8)

            anchor_top = win_line.top
            for i in range(win_idx - 1, -1, -1):
                cand = lines[i]
                c_txt = _strip_label_prefix(cand.text)
                if INDIAN_MOBILE_RE.search(c_txt) or INTL_PHONE_RE.search(c_txt) or EMAIL_RE.search(c_txt):
                    continue
                if abs(anchor_top - cand.top) > v_gap_limit:
                    break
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
                c_txt = _strip_label_prefix(cand.text)
                if INDIAN_MOBILE_RE.search(c_txt) or INTL_PHONE_RE.search(c_txt) or EMAIL_RE.search(c_txt):
                    continue
                if abs(cand.top - anchor_bottom) > v_gap_limit:
                    break
                if _is_mergeable_header(i) and (
                    cand.height >= win_line.height * 0.55
                    or any(re.search(rf"\b{re.escape(sfx)}\b", c_txt.lower()) for sfx in COMPANY_SUFFIXES)
                ):
                    header_indices.append(i)
                    anchor_bottom = cand.top + cand.height
                else:
                    break

            full_company = " ".join(_strip_label_prefix(lines[i].text) for i in header_indices)
            ext_c = min(0.95, 0.72 + (0.20 if win_has_suffix else 0.0) + (0.08 if win_idx <= 2 else 0.0))
            val_status = "valid" if (win_has_suffix or win_score >= 0.72) else "needs_manual_review"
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

    # 7. Business Type, Category & Materials/Equipment Suggestions
    lower_all = raw_text.lower()
    for bt_pattern, bt_label in BUSINESS_TYPE_PATTERNS:
        if re.search(rf"\b{re.escape(bt_pattern)}\b", lower_all):
            _set_field("business_type", bt_label, 0.88, ext_conf=0.88)
            break

    cat_slug, cat_conf = _classify_category(raw_text)
    if cat_slug:
        _set_field("business_category", cat_slug, cat_conf, ext_conf=cat_conf)

    suggested_mats = suggest_materials(raw_text)
    if suggested_mats:
        _set_field("equipment_supplied", ", ".join(suggested_mats), 0.85, ext_conf=0.85)
        _set_field("material_supplier_type", ", ".join(suggested_mats), 0.85, ext_conf=0.85)

    return {
        "fields": fields,
        "suggested_materials": suggested_mats,
        "raw_text": raw_text,
        "additional_phones": [m["value"] for m in mobiles[2:]] + [l["value"] for l in landlines[1:]],
        "extra_mobiles": [(m["value"], m["ocr_confidence"]) for m in mobiles[2:]],
    }


def parse_raw_text(raw_text_front: str, raw_text_back: str = "") -> dict[str, Any]:
    """Parse raw OCR text lines directly into merged structured supplier fields."""
    front_lines = [
        OCRLine(text=ln.strip(), confidence=0.90, bbox=[[0, 0], [100, 0], [100, 20], [0, 20]], height=20.0, top=idx * 24.0, left=0.0)
        for idx, ln in enumerate(raw_text_front.splitlines())
        if ln.strip()
    ]
    front_res = extract_fields_from_lines(front_lines, side="front")
    back_res = None
    if raw_text_back.strip():
        back_lines = [
            OCRLine(text=ln.strip(), confidence=0.90, bbox=[[0, 0], [100, 0], [100, 20], [0, 20]], height=20.0, top=idx * 24.0, left=0.0)
            for idx, ln in enumerate(raw_text_back.splitlines())
            if ln.strip()
        ]
        back_res = extract_fields_from_lines(back_lines, side="back")
    return merge_front_back(front_res, back_res)


def _score_ocr_pass(lines: list[OCRLine]) -> float:
    """Score an OCR pass by alphanumeric content, confidence, and low noise."""
    if not lines:
        return 0.0
    alnum_chars = sum(sum(1 for ch in l.text if ch.isalnum()) for l in lines)
    if alnum_chars < 4:
        return 0.0
    total_chars = sum(len(l.text) for l in lines)
    alnum_ratio = alnum_chars / float(max(1, total_chars))
    avg_conf = sum(l.confidence for l in lines) / len(lines)
    # Cap char bonus so noisy binary hallucinations don't outweigh clean text
    return round(avg_conf * (min(alnum_chars, 320) ** 0.5) * (0.5 + 0.5 * alnum_ratio), 4)


def run_ocr_on_card_side(
    image_bytes: bytes,
    side: str = "front",
    engine: BaseOCREngine | None = None,
    include_debug: bool = False,
) -> dict[str, Any]:
    """Preprocess one card side, run multi-pass OCR with orientation retries, and extract fields."""
    ocr = engine or get_ocr_engine()
    max_dim = int(current_app.config.get("MAX_IMAGE_DIMENSION", 1600)) if has_app_context() else 1600
    passes = preprocess_for_ocr_passes(image_bytes, max_dim=max_dim)

    pass_order = [
        ("original_rgb", passes["original_rgb"]),
        ("enhanced_rgb", passes["enhanced_rgb"]),
        ("deskewed_gray", passes["deskewed_gray"]),
        ("adaptive_binary", passes["adaptive_binary"]),
    ]

    best_pass_name = "original_rgb"
    best_lines: list[OCRLine] = []
    best_score = -1.0
    pass_comparison: list[dict[str, Any]] = []

    for pass_name, pass_img in pass_order:
        raw_lines = ocr.extract_lines(pass_img)
        norm_lines = _normalize_reading_order(raw_lines, source=side)
        score = _score_ocr_pass(norm_lines)
        pass_comparison.append(
            {
                "pass": pass_name,
                "line_count": len(norm_lines),
                "score": score,
                "avg_confidence": round(
                    sum(l.confidence for l in norm_lines) / len(norm_lines), 3
                )
                if norm_lines
                else 0.0,
            }
        )
        if score > best_score:
            best_score = score
            best_lines = norm_lines
            best_pass_name = pass_name

    # Retry with 90/180/270 degree orientations if primary passes yielded sparse/no readable text
    readable_tokens = sum(len(re.findall(r"[A-Za-z0-9]{2,}", l.text)) for l in best_lines)
    if not best_lines or readable_tokens < 3:
        for rot_k in (1, 3, 2):
            rotated = rotate_image_90(passes["original_rgb"], rot_k)
            rot_lines = _normalize_reading_order(ocr.extract_lines(rotated), source=side)
            rot_score = _score_ocr_pass(rot_lines)
            pass_comparison.append(
                {
                    "pass": f"rotated_{rot_k * 90}",
                    "line_count": len(rot_lines),
                    "score": rot_score,
                    "avg_confidence": round(
                        sum(l.confidence for l in rot_lines) / len(rot_lines), 3
                    )
                    if rot_lines
                    else 0.0,
                }
            )
            if rot_score > best_score:
                best_score = rot_score
                best_lines = rot_lines
                best_pass_name = f"rotated_{rot_k * 90}"

    if not best_lines:
        raise OCRExtractionError(
            f"No readable text detected on the {side} image. You can enter the details manually below."
        )

    parsed = extract_fields_from_lines(best_lines, side=side)
    parsed["engine"] = ocr.engine_name
    parsed["winning_pass"] = best_pass_name
    parsed["pass_comparison"] = pass_comparison
    parsed["ocr_lines"] = [ln.to_dict() for ln in best_lines]

    if include_debug:
        parsed["debug_images"] = {
            "original": encode_image_data_url(passes["original_rgb"]),
            "processed": encode_image_data_url(passes["deskewed_gray"]),
            "adaptive": encode_image_data_url(passes["adaptive_binary"]),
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
    """Merge front and optional back OCR results, preferring valid/reliable values and preserving conflicts."""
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
            if key == "business_category":
                if f_item["value"] == "other" and b_item["value"] != "other":
                    merged[key] = b_item
                elif b_rank > f_rank or (b_rank == f_rank and b_item["confidence"] > f_item["confidence"]):
                    merged[key] = b_item
                else:
                    merged[key] = f_item
            else:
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

    # Deduplicate mobiles & promote extra mobile from back into secondary_mobile
    p_norm = normalize_phone(merged["primary_mobile"]["value"]) or re.sub(
        r"\D", "", merged["primary_mobile"]["value"]
    )
    s_norm = normalize_phone(merged["secondary_mobile"]["value"]) or re.sub(
        r"\D", "", merged["secondary_mobile"]["value"]
    )

    candidate_mobiles: list[dict[str, Any]] = []
    for side_name, side_fields in (("front", front_fields), ("back", back_fields)):
        for m_key in ("primary_mobile", "secondary_mobile"):
            item = side_fields.get(m_key)
            if item and item.get("value"):
                candidate_mobiles.append(_ensure_field_meta(item, side_name))

    additional_phones: list[str] = []
    seen_all_norms: set[str] = {n for n in (p_norm, s_norm) if n}
    if p_norm:
        for cand in candidate_mobiles:
            c_norm = normalize_phone(cand["value"]) or re.sub(r"\D", "", cand["value"])
            if c_norm and c_norm not in seen_all_norms:
                if not merged["secondary_mobile"]["value"]:
                    merged["secondary_mobile"] = cand
                    s_norm = c_norm
                    seen_all_norms.add(c_norm)
                else:
                    seen_all_norms.add(c_norm)
                    additional_phones.append(cand["value"])

    for extra_val in front_result.get("additional_phones", []) + (
        back_result.get("additional_phones", []) if back_result else []
    ):
        e_norm = normalize_phone(extra_val) or re.sub(r"\D", "", extra_val)
        if e_norm and e_norm not in seen_all_norms:
            seen_all_norms.add(e_norm)
            additional_phones.append(extra_val)

    # Union suggested materials from front + back
    combined_mats: list[str] = []
    seen_mats: set[str] = set()
    for mat in (back_result or {}).get("suggested_materials", []) + front_result.get(
        "suggested_materials", []
    ):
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
