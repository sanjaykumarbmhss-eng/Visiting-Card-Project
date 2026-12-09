"""Flask application factory and entry point for SmartBiz."""

from __future__ import annotations

import logging
import os
import sys
import uuid
from typing import Any

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request
from flask_wtf.csrf import CSRFError

from config import config_by_name
from database.db import (
    check_db_health,
    csrf,
    db,
    limiter,
    login_manager,
    migrate,
    seed_default_categories,
    seed_default_materials,
)
from database.models import AdminUser

load_dotenv()


def _configure_logging(app: Flask) -> None:
    """Configure structured application logging to stdout."""
    log_level = getattr(logging, app.config.get("LOG_LEVEL", "INFO").upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s in %(module)s: %(message)s"
    )
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(log_level)

    app.logger.setLevel(log_level)


def _register_extensions(app: Flask) -> None:
    """Bind Flask extensions to the application instance."""
    db.init_app(app)
    migrate.init_app(app, db)

    login_manager.init_app(app)
    login_manager.login_view = "auth.login"
    login_manager.login_message = "Please sign in to access SmartBiz."
    login_manager.login_message_category = "warning"

    @login_manager.user_loader
    def load_user(user_id: str) -> AdminUser | None:
        try:
            uid = uuid.UUID(user_id)
        except (ValueError, TypeError):
            return None
        return db.session.get(AdminUser, uid)

    csrf.init_app(app)
    limiter.init_app(app)


def _register_security_headers(app: Flask) -> None:
    """Attach security headers to every HTTP response."""

    @app.after_request
    def add_security_headers(response: Response) -> Response:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(self), microphone=(), geolocation=()"
        )
        supabase_url = app.config.get("SUPABASE_URL", "")
        img_src = f"'self' data: blob: {supabase_url}".strip()
        csp = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
            "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com; "
            "font-src 'self' https://cdn.jsdelivr.net https://fonts.gstatic.com; "
            f"img-src {img_src}; "
            f"connect-src 'self' {supabase_url}; "
            "manifest-src 'self';"
        )
        response.headers.setdefault("Content-Security-Policy", csp)
        return response


def _wants_json_response() -> bool:
    """Determine if the client expects a JSON error payload."""
    if request.path.startswith("/api/") or request.path.startswith("/scanner/"):
        if request.accept_mimetypes.accept_json and not request.accept_mimetypes.accept_html:
            return True
        if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return True
    return request.accept_mimetypes.best == "application/json"


def _register_error_handlers(app: Flask) -> None:
    """Centralized error handlers without leaking stack traces in production."""

    def _error_response(status_code: int, message: str) -> tuple[Any, int]:
        if _wants_json_response():
            return jsonify({"error": message, "status": status_code}), status_code
        return (
            render_template("error.html", status_code=status_code, message=message),
            status_code,
        )

    @app.errorhandler(400)
    def bad_request(err: Exception) -> tuple[Any, int]:
        return _error_response(400, "Bad request. Please check your input.")

    @app.errorhandler(401)
    def unauthorized(err: Exception) -> tuple[Any, int]:
        return _error_response(401, "Authentication required.")

    @app.errorhandler(403)
    def forbidden(err: Exception) -> tuple[Any, int]:
        return _error_response(403, "You do not have permission to access this resource.")

    @app.errorhandler(404)
    def not_found(err: Exception) -> tuple[Any, int]:
        return _error_response(404, "The requested resource was not found.")

    @app.errorhandler(413)
    def payload_too_large(err: Exception) -> tuple[Any, int]:
        return _error_response(413, "Uploaded files exceed the maximum allowed size (5 MB per image).")

    @app.errorhandler(429)
    def ratelimit_exceeded(err: Exception) -> tuple[Any, int]:
        return _error_response(429, "Too many requests. Please wait a moment and try again.")

    @app.errorhandler(CSRFError)
    def handle_csrf_error(err: CSRFError) -> tuple[Any, int]:
        return _error_response(400, "Security token expired or invalid. Please refresh and try again.")

    @app.errorhandler(500)
    def internal_error(err: Exception) -> tuple[Any, int]:
        db.session.rollback()
        app.logger.exception("Unhandled internal server error: %s", err)
        return _error_response(500, "An unexpected error occurred. Please try again later.")


def _register_blueprints(app: Flask) -> None:
    """Register application blueprints."""
    blueprint_specs = [
        ("routes.auth", "auth_bp"),
        ("routes.dashboard", "dashboard_bp"),
        ("routes.scanner", "scanner_bp"),
        ("routes.contacts", "contacts_bp"),
        ("routes.materials", "materials_bp"),
        ("routes.api", "api_bp"),
    ]
    for module_path, attr_name in blueprint_specs:
        try:
            module = __import__(module_path, fromlist=[attr_name])
            bp = getattr(module, attr_name)
            app.register_blueprint(bp)
        except ImportError as exc:
            app.logger.warning("Blueprint %s.%s failed to load: %s", module_path, attr_name, exc)


def _register_core_routes(app: Flask) -> None:
    """Register health check and CLI commands."""

    @app.get("/service-worker.js")
    def service_worker() -> Response:
        return app.send_static_file("service-worker.js")

    @app.get("/health")
    def health() -> tuple[Response, int]:
        db_ok = check_db_health()
        status_code = 200 if db_ok else 503
        return (
            jsonify(
                {
                    "status": "ok" if db_ok else "degraded",
                    "database": "connected" if db_ok else "unreachable",
                    "app": app.config.get("APP_NAME", "SmartBiz"),
                }
            ),
            status_code,
        )

    @app.cli.command("create-admin")
    def create_admin_command() -> None:
        """Create or update the single admin user from ADMIN_USERNAME and ADMIN_PASSWORD_HASH."""
        username = (app.config.get("ADMIN_USERNAME") or os.environ.get("ADMIN_USERNAME") or "").strip()
        pw_hash = (app.config.get("ADMIN_PASSWORD_HASH") or os.environ.get("ADMIN_PASSWORD_HASH") or "").strip()

        if not username or not pw_hash:
            raise SystemExit(
                "Error: ADMIN_USERNAME and ADMIN_PASSWORD_HASH environment variables must be set."
            )

        admin = db.session.query(AdminUser).filter(AdminUser.username == username).first()
        if admin is None:
            admin = AdminUser(username=username, password_hash=pw_hash, is_active=True)
            db.session.add(admin)
            action = "Created"
        else:
            admin.password_hash = pw_hash
            admin.is_active = True
            admin.failed_attempts = 0
            admin.locked_until = None
            action = "Updated"

        db.session.commit()
        app.logger.info("%s admin user '%s'.", action, username)

    @app.cli.command("seed-defaults")
    def seed_defaults_command() -> None:
        """Seed default categories and industrial materials."""
        cats = seed_default_categories()
        mats = seed_default_materials()
        app.logger.info("Seeded %d categories and %d materials.", cats, mats)


def create_app(config_name: str | None = None) -> Flask:
    """Create and configure the Flask application instance."""
    env_name = config_name or os.environ.get("FLASK_ENV", "development")
    config_cls = config_by_name.get(env_name, config_by_name["development"])

    if env_name == "production" and hasattr(config_cls, "validate"):
        config_cls.validate()

    app = Flask(__name__)
    app.config.from_object(config_cls)

    if app.config["SQLALCHEMY_DATABASE_URI"].startswith("sqlite:///"):
        os.makedirs(app.instance_path, exist_ok=True)

    _configure_logging(app)
    _register_extensions(app)
    _register_security_headers(app)
    _register_error_handlers(app)
    _register_core_routes(app)
    _register_blueprints(app)

    if not app.config.get("TESTING"):
        try:
            from services.ocr_service import get_ocr_engine

            with app.app_context():
                get_ocr_engine().warmup()
        except Exception:
            app.logger.exception("OCR engine startup warmup failed")

    @app.context_processor
    def inject_nav_notifications() -> dict[str, Any]:
        """Provide real DB-backed notification counts for the top navbar bell."""
        info: dict[str, Any] = {"pending_review_count": 0, "today_scans_count": 0}
        try:
            from flask_login import current_user

            if current_user and current_user.is_authenticated:
                from database.models import BulkJobItem
                from services.contact_service import get_today_scan_count

                info["today_scans_count"] = get_today_scan_count()
                try:
                    info["pending_review_count"] = (
                        db.session.query(BulkJobItem)
                        .filter(BulkJobItem.status == "needs_review")
                        .count()
                    )
                except Exception:
                    app.logger.exception("Failed counting pending bulk review items")
                    info["pending_review_count"] = 0
        except Exception:
            app.logger.exception("Failed building nav notification context")
        from services.contact_service import (
            SUPPLIER_BUCKET_COLORS,
            SUPPLIER_DONUT_BUCKETS,
            classify_supplier_bucket,
            get_supplier_bucket_color,
        )

        return {
            "nav_notifications": info,
            "supplier_buckets": SUPPLIER_DONUT_BUCKETS,
            "supplier_bucket_colors": SUPPLIER_BUCKET_COLORS,
            "classify_supplier_bucket": classify_supplier_bucket,
            "supplier_bucket_color": get_supplier_bucket_color,
        }

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
