"""Tests for single-admin authentication, lockout, CLI create-admin, and route protection."""

from __future__ import annotations

import pytest
from werkzeug.security import generate_password_hash

from app import create_app
from database.db import db
from database.models import AdminUser


@pytest.fixture()
def client():
    app = create_app("testing")
    app.config["ADMIN_USERNAME"] = "smartbiz_admin"
    app.config["ADMIN_PASSWORD_HASH"] = generate_password_hash("AdminPass#2026")
    app.config["LOGIN_LOCKOUT_ATTEMPTS"] = 3
    app.config["LOGIN_LOCKOUT_SECONDS"] = 300

    with app.app_context():
        db.create_all()
        admin = AdminUser(
            username="smartbiz_admin",
            password_hash=app.config["ADMIN_PASSWORD_HASH"],
        )
        db.session.add(admin)
        db.session.commit()

        with app.test_client() as test_client:
            yield test_client

        db.session.remove()
        db.drop_all()


def test_no_registration_route_exists(client) -> None:
    resp = client.get("/register")
    assert resp.status_code == 404


def test_health_is_public_and_protected_routes_require_login(client) -> None:
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.get_json()["status"] == "ok"

    for path in ("/", "/dashboard", "/scanner/", "/contacts/"):
        resp = client.get(path, follow_redirects=False)
        assert resp.status_code == 302
        assert "/login" in resp.headers["Location"]


def test_admin_login_and_logout(client) -> None:
    bad_resp = client.post(
        "/login",
        data={"username": "smartbiz_admin", "password": "wrong-password"},
        follow_redirects=False,
    )
    assert bad_resp.status_code == 401
    assert b"Invalid username or password" in bad_resp.data

    ok_resp = client.post(
        "/login",
        data={"username": "smartbiz_admin", "password": "AdminPass#2026"},
        follow_redirects=False,
    )
    assert ok_resp.status_code == 302
    assert "/dashboard" in ok_resp.headers["Location"]

    logout_resp = client.post("/logout", follow_redirects=False)
    assert logout_resp.status_code == 302
    assert "/login" in logout_resp.headers["Location"]


def test_admin_lockout_after_repeated_failures(client) -> None:
    for _ in range(3):
        client.post("/login", data={"username": "smartbiz_admin", "password": "wrong"})

    locked_resp = client.post(
        "/login",
        data={"username": "smartbiz_admin", "password": "AdminPass#2026"},
    )
    assert locked_resp.status_code == 429
    assert b"Invalid username or password" in locked_resp.data


def test_create_admin_cli_command() -> None:
    app = create_app("testing")
    app.config["ADMIN_USERNAME"] = "cli_admin"
    app.config["ADMIN_PASSWORD_HASH"] = generate_password_hash("CliSecret99")

    with app.app_context():
        db.create_all()
        runner = app.test_cli_runner()
        result = runner.invoke(args=["create-admin"])
        assert result.exit_code == 0

        admin = db.session.query(AdminUser).filter_by(username="cli_admin").first()
        assert admin is not None
        assert admin.check_password("CliSecret99")
        db.session.remove()
        db.drop_all()
