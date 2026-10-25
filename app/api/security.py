"""Demo authentication: signed bearer tokens for two roles.

client  — a business identified by INN (simulates sign-in through the bank's ID; no password in the demo);
manager / underwriter — bank employees with a login and password (seeded test accounts, see README).
Production would use the bank's SSO; the API contract (Bearer token, role checks) stays the same."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .. import settings

bearer = HTTPBearer(auto_error=False)


def hash_password(pw: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    return base64.b64encode(salt).decode() + "$" + base64.b64encode(hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 120_000)).decode()


def check_password(pw: str, stored: str) -> bool:
    salt_b64, _ = stored.split("$", 1)
    return hmac.compare_digest(hash_password(pw, base64.b64decode(salt_b64)), stored)


def make_token(role: str, sub: str, name: str = "") -> str:
    body = base64.urlsafe_b64encode(json.dumps({"role": role, "sub": sub, "name": name, "exp": int(time.time()) + settings.TOKEN_TTL}).encode()).decode()
    sig = hmac.new(settings.SECRET.encode(), body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def read_token(tok: str) -> dict:
    try:
        body, sig = tok.rsplit(".", 1)
        if not hmac.compare_digest(sig, hmac.new(settings.SECRET.encode(), body.encode(), hashlib.sha256).hexdigest()):
            raise ValueError("signature")
        data = json.loads(base64.urlsafe_b64decode(body))
        if data["exp"] < time.time():
            raise ValueError("expired")
        return data
    except Exception as e:
        raise HTTPException(401, f"Неверный или просроченный токен ({e})")


def principal(cred: HTTPAuthorizationCredentials | None = Depends(bearer)) -> dict:
    if not cred:
        raise HTTPException(401, "Нужен токен: POST /api/auth/client или /api/auth/login")
    return read_token(cred.credentials)


def client_principal(p: dict = Depends(principal)) -> dict:
    if p["role"] != "client":
        raise HTTPException(403, "Только для клиента")
    return p


def staff_principal(p: dict = Depends(principal)) -> dict:
    if p["role"] not in ("manager", "underwriter"):
        raise HTTPException(403, "Только для сотрудника банка")
    return p
