"""Request authentication.

Recommended production setup is two layers:
  1. Cloud Run IAM (`--no-allow-unauthenticated`): only principals with roles/run.invoker reach the container.
  2. This dependency, as defense in depth:
     - AUTH_MODE=google_id_token: verifies the Google-signed ID token in `Authorization: Bearer ...`
       (audience = service URL) and optionally restricts by email / Workspace domain.
     - AUTH_MODE=api_key: `X-API-Key` header checked against API_KEYS (mount from Secret Manager).
"""

from __future__ import annotations

import hmac
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request, status

from ..config import Settings, get_settings


@dataclass
class Principal:
    subject: str
    method: str


def _verify_google_id_token(token: str, s: Settings) -> Principal:
    from google.auth.transport import requests as google_requests
    from google.oauth2 import id_token

    try:
        claims = id_token.verify_oauth2_token(token, google_requests.Request(), audience=s.auth_audience or None)
    except ValueError as e:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, f"invalid token: {e}") from e
    email = (claims.get("email") or "").lower()
    if s.allowed_emails or s.allowed_domain:
        if not claims.get("email_verified", False):
            raise HTTPException(status.HTTP_403_FORBIDDEN, "email not verified")
        ok = email in s.allowed_emails or (s.allowed_domain and email.endswith("@" + s.allowed_domain))
        if not ok:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "principal not allowed")
    return Principal(subject=email or claims.get("sub", "unknown"), method="google_id_token")


def require_auth(request: Request, s: Settings = Depends(get_settings)) -> Principal:
    mode = s.auth_mode
    if mode == "none":
        return Principal(subject="anonymous", method="none")
    if mode == "api_key":
        key = request.headers.get("x-api-key", "")
        if key and any(hmac.compare_digest(key, k) for k in s.api_keys):
            return Principal(subject=f"api_key:{key[:4]}…", method="api_key")
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid X-API-Key")
    if mode == "google_id_token":
        header = request.headers.get("authorization", "")
        if not header.lower().startswith("bearer "):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing bearer token")
        return _verify_google_id_token(header.split(" ", 1)[1].strip(), s)
    raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, f"unknown AUTH_MODE {mode!r}")
