"""
Authentication API routes: Sign Up, Sign In, Current User, Sign Out.
Persists users in MongoDB (`users` collection) when connected and falls back
to an in-memory store when MongoDB is unavailable.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import hmac
import json
import re
import secrets
import time
from typing import Any, Dict, Optional, Tuple
import uuid

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.core.config import settings
from app.core.database import get_db

router = APIRouter(prefix="/api/auth", tags=["Auth"])

TOKEN_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days
_PBKDF2_ITERATIONS = 120_000
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_GUEST_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

# Fallback store used when MongoDB is unavailable (e.g. offline dev or unit tests)
_MEMORY_USERS: Dict[str, Dict[str, Any]] = {}


def _hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        _PBKDF2_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt}${digest}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        algo, iter_str, salt, expected_hex = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        actual_hex = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt),
            iterations,
        ).hex()
        return hmac.compare_digest(actual_hex, expected_hex)
    except Exception:
        return False


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def _create_token(user: Dict[str, Any]) -> str:
    now = int(time.time())
    payload = {
        "sub": user["user_id"],
        "email": user["email"],
        "iat": now,
        "exp": now + TOKEN_TTL_SECONDS,
    }
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(
        settings.auth_secret_key.encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return f"{payload_b64}.{_b64url_encode(sig)}"


def _verify_token(token: str) -> Optional[Dict[str, Any]]:
    try:
        payload_b64, sig_b64 = token.split(".", 1)
        expected_sig = hmac.new(
            settings.auth_secret_key.encode("utf-8"),
            payload_b64.encode("ascii"),
            hashlib.sha256,
        ).digest()
        if not hmac.compare_digest(_b64url_encode(expected_sig), sig_b64):
            return None
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def _public_user(doc: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "user_id": doc["user_id"],
        "full_name": doc["full_name"],
        "email": doc["email"],
        "affiliation": doc.get("affiliation", ""),
        "created_at": doc.get("created_at", ""),
    }


async def _find_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    db = get_db()
    if db is not None:
        return await db["users"].find_one({"email": email})
    return _MEMORY_USERS.get(email)


async def _insert_user(doc: Dict[str, Any]) -> None:
    db = get_db()
    if db is not None:
        await db["users"].insert_one(dict(doc))
    else:
        _MEMORY_USERS[doc["email"]] = dict(doc)


class SignUpRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., max_length=200)
    password: str = Field(..., min_length=6, max_length=128)
    affiliation: str = Field(default="", max_length=180)

    @field_validator("full_name")
    @classmethod
    def clean_name(cls, v: str) -> str:
        val = v.strip()
        if len(val) < 2:
            raise ValueError("Full name must be at least 2 characters.")
        return val

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        val = v.strip().lower()
        if not _EMAIL_RE.match(val):
            raise ValueError("Please enter a valid email address.")
        return val

    @field_validator("affiliation")
    @classmethod
    def clean_affiliation(cls, v: str) -> str:
        return v.strip()


class SignInRequest(BaseModel):
    email: str = Field(..., max_length=200)
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, v: str) -> str:
        val = v.strip().lower()
        if not _EMAIL_RE.match(val):
            raise ValueError("Please enter a valid email address.")
        return val


@router.post("/signup")
async def signup(payload: SignUpRequest):
    """Create a researcher account and return a signed Bearer token."""
    existing = await _find_user_by_email(payload.email)
    if existing is not None:
        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists. Please sign in.",
        )

    user_doc = {
        "user_id": uuid.uuid4().hex,
        "full_name": payload.full_name,
        "email": payload.email,
        "affiliation": payload.affiliation,
        "password_hash": _hash_password(payload.password),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    await _insert_user(user_doc)
    public = _public_user(user_doc)
    return {"token": _create_token(public), "user": public}


@router.post("/signin")
async def signin(payload: SignInRequest):
    """Verify researcher credentials and return a signed Bearer token."""
    user_doc = await _find_user_by_email(payload.email)
    if user_doc is None or not _verify_password(payload.password, user_doc.get("password_hash", "")):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    public = _public_user(user_doc)
    return {"token": _create_token(public), "user": public}


@router.get("/me")
async def current_user(authorization: Optional[str] = Header(default=None)):
    """Validate the Bearer token and return the signed-in researcher profile."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Authentication token is missing.")

    token = authorization.split(" ", 1)[1].strip()
    claims = _verify_token(token)
    if not claims or not claims.get("email"):
        raise HTTPException(status_code=401, detail="Session expired or invalid token.")

    user_doc = await _find_user_by_email(claims["email"])
    if user_doc is None or user_doc.get("user_id") != claims.get("sub"):
        raise HTTPException(status_code=401, detail="User account no longer exists.")

    return {"user": _public_user(user_doc)}


@router.post("/signout")
async def signout():
    """Stateless sign-out confirmation for client session cleanup."""
    return {"ok": True}


def resolve_bearer_claims(
    authorization: Optional[str] = None,
    token_param: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Extract and verify Bearer JWT-like claims if a token was provided; return None if absent."""
    token = ""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
    elif token_param:
        token = str(token_param).strip()

    if not token:
        return None

    claims = _verify_token(token)
    if not claims or not claims.get("sub"):
        raise HTTPException(status_code=401, detail="Session expired or invalid token.")
    return claims


def resolve_caller_identity(
    authorization: Optional[str] = Header(default=None),
    x_guest_session: Optional[str] = Header(default=None, alias="X-Guest-Session"),
    token: Optional[str] = None,
) -> Tuple[Optional[str], bool]:
    """
    Resolve caller ownership identity:
      - Signed-in user: (user_id, True)
      - Anonymous guest with valid X-Guest-Session: (f"guest:{session_id}", False)
      - Direct unauthenticated client: (None, False)
    """
    claims = resolve_bearer_claims(authorization, token)
    if claims and claims.get("sub"):
        return str(claims["sub"]), True

    if x_guest_session:
        guest_id = str(x_guest_session).strip()
        if _GUEST_SESSION_RE.match(guest_id):
            return f"guest:{guest_id}", False

    return None, False
