"""
Targeted Tests — Sign Up, Sign In, Token Session Verification & Frontend Auth Page Wiring
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import main
from app.api import auth as auth_module


def test_auth_signup_signin_me_and_error_cases():
    """Verify full signup/signin/me lifecycle using isolated in-memory user store."""
    auth_module._MEMORY_USERS.clear()
    client = TestClient(main.app)

    with patch("app.api.auth.get_db", return_value=None):
        # 1. Sign Up creates user + signed Bearer token
        signup_res = client.post(
            "/api/auth/signup",
            json={
                "full_name": "Dr. Asha Nair",
                "email": "Asha.Nair@Example.EDU",
                "password": "securePassword123",
                "affiliation": "Department of CSE, NIT",
            },
        )
        assert signup_res.status_code == 200
        signup_data = signup_res.json()
        assert signup_data["token"]
        assert signup_data["user"]["email"] == "asha.nair@example.edu"
        assert signup_data["user"]["full_name"] == "Dr. Asha Nair"
        assert "password_hash" not in signup_data["user"]

        # 2. Duplicate email returns 409 Conflict
        dup_res = client.post(
            "/api/auth/signup",
            json={
                "full_name": "Another Name",
                "email": "asha.nair@example.edu",
                "password": "anotherPassword123",
            },
        )
        assert dup_res.status_code == 409

        # 3. Sign In with wrong password returns 401
        bad_signin = client.post(
            "/api/auth/signin",
            json={"email": "asha.nair@example.edu", "password": "wrongPassword"},
        )
        assert bad_signin.status_code == 401

        # 4. Sign In with valid credentials succeeds
        good_signin = client.post(
            "/api/auth/signin",
            json={"email": "asha.nair@example.edu", "password": "securePassword123"},
        )
        assert good_signin.status_code == 200
        token = good_signin.json()["token"]
        assert token

        # 5. GET /api/auth/me validates Bearer token
        me_ok = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me_ok.status_code == 200
        assert me_ok.json()["user"]["email"] == "asha.nair@example.edu"

        # 6. Tampered or missing token returns 401
        me_bad = client.get("/api/auth/me", headers={"Authorization": "Bearer invalid.token"})
        assert me_bad.status_code == 401
        me_missing = client.get("/api/auth/me")
        assert me_missing.status_code == 401

        # 7. Sign Out succeeds
        signout_res = client.post("/api/auth/signout")
        assert signout_res.status_code == 200
        assert signout_res.json()["ok"] is True


def test_frontend_auth_page_and_service_wiring():
    """Verify AuthPage.jsx, authApi.js, Header.jsx, and App.jsx expose sign-in/sign-up cleanly."""
    root = Path(__file__).resolve().parents[1]
    auth_page = (root / "frontend-react" / "src" / "components" / "AuthPage.jsx").read_text(encoding="utf-8")
    auth_api = (root / "frontend-react" / "src" / "services" / "authApi.js").read_text(encoding="utf-8")
    app_src = (root / "frontend-react" / "src" / "App.jsx").read_text(encoding="utf-8")
    sidebar_src = (root / "frontend-react" / "src" / "components" / "Sidebar.jsx").read_text(encoding="utf-8")
    header_src = (root / "frontend-react" / "src" / "components" / "Header.jsx").read_text(encoding="utf-8")

    assert "Sign In" in auth_page and "Sign Up" in auth_page
    assert "Continue as Guest" in auth_page
    assert "/api/auth" in auth_api
    assert "AuthPage" in app_src and "fetchCurrentUser" in app_src
    assert "Sign Out" in sidebar_src
    assert "Sign In" in header_src
