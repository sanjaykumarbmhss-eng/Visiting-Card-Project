"""Single-admin authentication routes: login and logout only (no registration)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from urllib.parse import urljoin, urlparse

from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user
from flask_wtf import FlaskForm
from wtforms import PasswordField, StringField
from wtforms.validators import DataRequired, Length

from database.db import db, limiter
from database.models import AdminUser

logger = logging.getLogger(__name__)

auth_bp = Blueprint("auth", __name__)


class AdminLoginForm(FlaskForm):
    """Single-admin sign-in form (username and password only)."""

    username = StringField("Username", validators=[DataRequired(), Length(min=1, max=80)])
    password = PasswordField("Password", validators=[DataRequired(), Length(min=1, max=128)])


def _is_safe_redirect_url(target: str | None) -> bool:
    """Prevent open-redirect vulnerabilities on ?next= parameter."""
    if not target:
        return False
    ref_url = urlparse(request.host_url)
    test_url = urlparse(urljoin(request.host_url, target))
    return test_url.scheme in ("http", "https") and ref_url.netloc == test_url.netloc


@auth_bp.route("/login", methods=["GET", "POST"])
@limiter.limit("5 per minute", methods=["POST"])
def login():
    """Authenticate the single administrator."""
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.index"))

    form = AdminLoginForm()
    if form.validate_on_submit():
        username = form.username.data.strip()
        admin = db.session.query(AdminUser).filter(AdminUser.username == username).first()

        if admin is not None and admin.is_locked():
            logger.warning("Locked admin login attempt from IP=%s", request.remote_addr)
            flash("Invalid username or password.", "danger")
            return render_template("login.html", form=form), 429

        if admin is None or not admin.is_active or not admin.check_password(form.password.data):
            if admin is not None:
                admin.failed_attempts += 1
                max_attempts = int(current_app.config.get("LOGIN_LOCKOUT_ATTEMPTS", 5))
                if admin.failed_attempts >= max_attempts:
                    lock_secs = int(current_app.config.get("LOGIN_LOCKOUT_SECONDS", 300))
                    admin.locked_until = datetime.now(timezone.utc) + timedelta(seconds=lock_secs)
                    logger.warning(
                        "Admin account locked for %ds after %d failed attempts",
                        lock_secs,
                        admin.failed_attempts,
                    )
                db.session.commit()
            logger.warning("Failed admin login attempt from IP=%s", request.remote_addr)
            flash("Invalid username or password.", "danger")
            return render_template("login.html", form=form), 401

        admin.failed_attempts = 0
        admin.locked_until = None
        db.session.commit()

        login_user(admin)
        logger.info("Admin signed in successfully.")
        next_page = request.args.get("next")
        if _is_safe_redirect_url(next_page):
            return redirect(next_page)
        return redirect(url_for("dashboard.index"))

    return render_template("login.html", form=form)


@auth_bp.post("/logout")
@login_required
def logout():
    """Sign out the administrator."""
    logout_user()
    flash("You have been signed out.", "info")
    return redirect(url_for("auth.login"))
