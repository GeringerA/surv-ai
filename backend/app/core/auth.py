"""Authentication, PBKDF2 password hashing, signed session tokens, RBAC matrix, and audit logging."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import hmac
import json
import secrets
import time
from typing import Any, Callable, Dict, FrozenSet, Optional, Tuple

from fastapi import Depends, HTTPException, Request, WebSocket
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.models.entities import AuditEvent, ProjectMembership, UserAccount

VALID_ROLES: Tuple[str, ...] = ("owner", "admin", "pls_reviewer", "drafter", "viewer", "agent")
ASSIGNABLE_HUMAN_ROLES: Tuple[str, ...] = ("owner", "admin", "pls_reviewer", "drafter", "viewer")

ROLE_PERMISSIONS: Dict[str, FrozenSet[str]] = {
    "viewer": frozenset({"read", "follow_camera"}),
    "agent": frozenset({"read", "presence", "propose_cnn_edit"}),
    "drafter": frozenset({
        "read", "presence", "follow_camera",
        "edit_geometry", "edit_labels", "review_agent_proposal", "export_cad",
    }),
    "pls_reviewer": frozenset({
        "read", "presence", "follow_camera",
        "edit_geometry", "edit_labels", "review_agent_proposal", "export_cad",
        "approve_geometry", "lock_geometry", "signoff_qa",
    }),
    "admin": frozenset({
        "read", "presence", "follow_camera",
        "edit_geometry", "edit_labels", "review_agent_proposal", "export_cad",
        "approve_geometry", "lock_geometry", "signoff_qa",
        "manage_members", "manage_training", "delete_resources",
    }),
    "owner": frozenset({
        "read", "presence", "follow_camera",
        "edit_geometry", "edit_labels", "review_agent_proposal", "export_cad",
        "approve_geometry", "lock_geometry", "signoff_qa",
        "manage_members", "manage_training", "delete_resources", "manage_org",
    }),
}

ROLE_COLORS: Dict[str, str] = {
    "owner": "#EB5E28",
    "admin": "#f59e0b",
    "pls_reviewer": "#10b981",
    "drafter": "#38bdf8",
    "viewer": "#a1a1aa",
    "agent": "#EB5E28",
}

_PBKDF2_ITERATIONS = 180_000
_TOKEN_TTL_SECONDS = 7 * 24 * 3600
_EPHEMERAL_DEV_SECRET = secrets.token_urlsafe(32)


def _signing_secret() -> bytes:
    raw = (settings.AUTH_SECRET or settings.API_KEY or _EPHEMERAL_DEV_SECRET).strip()
    return raw.encode("utf-8")


def _b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64u_decode(data: str) -> bytes:
    pad = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode((data + pad).encode("ascii"))


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iters_s, salt_hex, digest_hex = stored.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iters = int(iters_s)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
        candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iters)
        return hmac.compare_digest(candidate, expected)
    except Exception:
        return False


def create_session_token(user: UserAccount, ttl_seconds: int = _TOKEN_TTL_SECONDS) -> str:
    payload = {
        "sub": user.id,
        "email": user.email,
        "name": user.display_name,
        "role": user.global_role,
        "is_agent": bool(user.is_agent),
        "color": user.avatar_color,
        "exp": int(time.time()) + ttl_seconds,
    }
    body = _b64u_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    sig = _b64u_encode(hmac.new(_signing_secret(), body.encode("ascii"), hashlib.sha256).digest())
    return f"surv.{body}.{sig}"


def verify_session_token(token: str) -> Optional[Dict[str, Any]]:
    if not token or not token.startswith("surv."):
        return None
    parts = token.split(".")
    if len(parts) != 3:
        return None
    _, body, sig = parts
    expected_sig = _b64u_encode(hmac.new(_signing_secret(), body.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(sig.encode("ascii"), expected_sig.encode("ascii")):
        return None
    try:
        payload = json.loads(_b64u_decode(body).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        if not payload.get("sub"):
            return None
        return payload
    except Exception:
        return None


def extract_bearer_token(headers, query_params=None) -> str:
    auth = (headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        tok = auth[7:].strip()
        if tok.startswith("surv."):
            return tok
    if query_params is not None:
        tok = (query_params.get("token") or "").strip()
        if tok.startswith("surv."):
            return tok
    return ""


def permissions_for_role(role: str) -> list[str]:
    return sorted(ROLE_PERMISSIONS.get(role, frozenset()))


def role_has_permission(role: str, perm: str) -> bool:
    return perm in ROLE_PERMISSIONS.get(role, frozenset())


def user_public_dict(user: UserAccount) -> Dict[str, Any]:
    return {
        "id": user.id,
        "email": user.email,
        "display_name": user.display_name,
        "global_role": user.global_role,
        "avatar_color": user.avatar_color,
        "google_linked": bool(user.google_sub),
        "avatar_url": user.avatar_url,
        "is_active": bool(user.is_active),
        "is_agent": bool(user.is_agent),
        "created_at": user.created_at.isoformat() if user.created_at else None,
        "last_seen_at": user.last_seen_at.isoformat() if user.last_seen_at else None,
    }


def resolve_effective_role(db: Session, user: UserAccount, project_id: Optional[str] = None) -> str:
    if user.global_role == "owner":
        return "owner"
    if project_id:
        mem = (
            db.query(ProjectMembership)
            .filter(ProjectMembership.project_id == project_id, ProjectMembership.user_id == user.id)
            .first()
        )
        if mem and mem.role in ROLE_PERMISSIONS:
            return mem.role
    return user.global_role


def get_optional_user(request: Request, db: Session = Depends(get_db)) -> Optional[UserAccount]:
    tok = extract_bearer_token(request.headers, request.query_params)
    if not tok:
        return None
    payload = verify_session_token(tok)
    if not payload:
        return None
    user = db.query(UserAccount).filter(UserAccount.id == payload["sub"], UserAccount.is_active.is_(True)).first()
    if user:
        user.last_seen_at = datetime.now(timezone.utc)
        db.flush()
    return user


def get_current_user(user: Optional[UserAccount] = Depends(get_optional_user)) -> UserAccount:
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return user


def require_permission(perm: str) -> Callable:
    def _dep(user: UserAccount = Depends(get_current_user)) -> UserAccount:
        if not role_has_permission(user.global_role, perm):
            raise HTTPException(
                status_code=403,
                detail=f"Role '{user.global_role}' lacks required permission '{perm}'.",
            )
        return user

    return _dep


def verify_ws_user(websocket: WebSocket, db: Session) -> Optional[Dict[str, Any]]:
    tok = extract_bearer_token(websocket.headers, websocket.query_params)
    if not tok:
        return None
    payload = verify_session_token(tok)
    if not payload:
        return None
    user = db.query(UserAccount).filter(UserAccount.id == payload["sub"], UserAccount.is_active.is_(True)).first()
    if not user:
        return None
    return {
        "user_id": user.id,
        "name": user.display_name,
        "role": user.global_role,
        "is_agent": bool(user.is_agent),
        "color": user.avatar_color,
    }


def verify_google_id_token(credential: str) -> Dict[str, Any]:
    """Verify a Google Identity Services ID token (JWT) against GOOGLE_CLIENT_ID and optional domain allowlist."""
    expected_client_id = settings.GOOGLE_CLIENT_ID.strip()
    if not expected_client_id:
        raise HTTPException(
            status_code=503,
            detail="Google Sign-In is not configured on this server (missing GOOGLE_CLIENT_ID).",
        )
    tok = (credential or "").strip()
    if not tok:
        raise HTTPException(status_code=401, detail="Missing Google ID token credential.")

    idinfo: Optional[Dict[str, Any]] = None
    try:
        from google.auth.transport import requests as google_requests
        from google.oauth2 import id_token as google_id_token

        idinfo = google_id_token.verify_oauth2_token(
            tok,
            google_requests.Request(),
            expected_client_id,
        )
    except ImportError:
        import httpx

        try:
            resp = httpx.get(
                "https://oauth2.googleapis.com/tokeninfo",
                params={"id_token": tok},
                timeout=8.0,
            )
            if resp.status_code != 200:
                raise HTTPException(status_code=401, detail="Invalid or expired Google ID token.")
            idinfo = resp.json()
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Failed to verify Google ID token: {exc}")
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=f"Invalid Google ID token: {exc}")

    iss = str(idinfo.get("iss") or "")
    if iss not in ("accounts.google.com", "https://accounts.google.com"):
        raise HTTPException(status_code=401, detail="Invalid Google token issuer.")

    aud = str(idinfo.get("aud") or "")
    if not hmac.compare_digest(aud.encode("utf-8"), expected_client_id.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Google token audience mismatch.")

    exp_raw = idinfo.get("exp")
    try:
        if int(exp_raw) <= int(time.time()):
            raise HTTPException(status_code=401, detail="Google ID token has expired.")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=401, detail="Google ID token missing valid expiration.")

    email_verified = idinfo.get("email_verified")
    if not (email_verified is True or str(email_verified).lower() == "true"):
        raise HTTPException(status_code=401, detail="Google account email must be verified.")

    sub = str(idinfo.get("sub") or "").strip()
    email = str(idinfo.get("email") or "").strip().lower()
    if not sub or not email:
        raise HTTPException(status_code=401, detail="Google token missing subject or email.")

    allowed_domains = [
        d.strip().lower().lstrip("@")
        for d in settings.GOOGLE_ALLOWED_DOMAINS.split(",")
        if d.strip()
    ]
    if allowed_domains:
        domain = email.split("@")[-1]
        if domain not in allowed_domains:
            raise HTTPException(
                status_code=403,
                detail=f"Google domain '{domain}' is not allowed for this workspace.",
            )

    return {
        "sub": sub,
        "email": email,
        "name": str(idinfo.get("name") or email.split("@")[0]).strip()[:120],
        "picture": str(idinfo.get("picture") or "").strip()[:500] or None,
    }


def record_audit(
    db: Session,
    actor: UserAccount,
    action: str,
    resource_type: str,
    resource_id: Optional[str] = None,
    project_id: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
) -> AuditEvent:
    ev = AuditEvent(
        project_id=project_id,
        actor_user_id=actor.id,
        actor_role=actor.global_role,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        details=details or {},
    )
    db.add(ev)
    db.flush()
    return ev
