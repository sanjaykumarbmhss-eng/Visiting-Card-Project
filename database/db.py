"""SQLAlchemy, Flask-Migrate, Flask-Login, CSRF, Limiter, and database seed helpers."""

from __future__ import annotations

import logging
import re

from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_login import LoginManager
from flask_migrate import Migrate
from flask_sqlalchemy import SQLAlchemy
from flask_wtf.csrf import CSRFProtect
from sqlalchemy import text

logger = logging.getLogger(__name__)

db = SQLAlchemy()
migrate = Migrate()
login_manager = LoginManager()
csrf = CSRFProtect()
limiter = Limiter(key_func=get_remote_address)

DEFAULT_CATEGORIES: list[tuple[str, str]] = [
    ("Motors & Drives", "motors-drives"),
    ("Pumps & Valves", "pumps-valves"),
    ("Bearings & Power Transmission", "bearings-transmission"),
    ("Electrical & Automation", "electrical-automation"),
    ("Hydraulics & Pneumatics", "hydraulics-pneumatics"),
    ("Welding & Fabrication", "welding-fabrication"),
    ("Industrial Tools & Hardware", "industrial-tools-hardware"),
    ("Safety & PPE", "safety-ppe"),
    ("Cables & Wires", "cables-wires"),
    ("Manufacturing & Engineering", "manufacturing-engineering"),
    ("Trading & Wholesale", "trading-wholesale"),
    ("Other", "other"),
]

DEFAULT_MATERIALS: list[tuple[str, str]] = [
    ("Industrial Motors", "industrial-motors"),
    ("Electrical Motors", "electrical-motors"),
    ("Industrial Pumps", "industrial-pumps"),
    ("Bearings", "bearings"),
    ("Industrial Fans", "industrial-fans"),
    ("Gearboxes", "gearboxes"),
    ("Electrical Components", "electrical-components"),
    ("Safety Equipment", "safety-equipment"),
    ("Welding Machines", "welding-machines"),
    ("Hydraulic Equipment", "hydraulic-equipment"),
    ("Pneumatic Equipment", "pneumatic-equipment"),
    ("Industrial Tools", "industrial-tools"),
    ("Mechanical Spare Parts", "mechanical-spare-parts"),
    ("Automation Components", "automation-components"),
    ("Cables and Wires", "cables-and-wires"),
    ("Industrial Sensors", "industrial-sensors"),
]


def slugify_text(value: str) -> str:
    """Create a URL/lookup-safe slug from a category or material name."""
    slug = re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")
    return slug or "other"


def normalize_phone(phone: str | None) -> str | None:
    """Normalize an Indian phone number to digits (10-digit mobile without +91/0)."""
    if not phone:
        return None
    digits = re.sub(r"\D", "", phone)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    elif len(digits) > 10 and digits[-10] in "6789" and len(digits) in (11, 12):
        digits = digits[-10:]
    return digits or None


def check_db_health() -> bool:
    """Run a lightweight connectivity check against the database."""
    try:
        db.session.execute(text("SELECT 1"))
        return True
    except Exception:
        logger.exception("Database health check failed")
        return False


def seed_default_categories() -> int:
    """Insert default supplier categories if they do not already exist."""
    from database.models import Category

    existing = {row[0] for row in db.session.query(Category.slug).all()}
    created = 0
    for name, slug in DEFAULT_CATEGORIES:
        if slug not in existing:
            db.session.add(Category(name=name, slug=slug, is_default=True))
            created += 1
    if created:
        db.session.commit()
        logger.info("Seeded %d default categories.", created)
    return created


def seed_default_materials() -> int:
    """Insert the 16 seeded industrial materials if they do not already exist."""
    from database.models import Material

    existing = {row[0] for row in db.session.query(Material.slug).all()}
    created = 0
    for name, slug in DEFAULT_MATERIALS:
        if slug not in existing:
            db.session.add(Material(name=name, slug=slug))
            created += 1
    if created:
        db.session.commit()
        logger.info("Seeded %d default materials.", created)
    return created
