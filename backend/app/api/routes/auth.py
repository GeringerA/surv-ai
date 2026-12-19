"""Authentication, account management, RBAC role assignments, project memberships & audit log routes."""

from __future__ import annotations

from datetime import datetime, timezone
import secrets
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.auth import (
    ASSIGNABLE_HUMAN_ROLES,
    ROLE_COLORS,
    ROLE_PERMISSIONS,
    VALID_ROLES,
    create_session_token,
    get_current_user,
    hash_password,
    permissions_for_role,
    record_audit,
    require_permission,
    user_public_dict,
    verify_google_id_token,
    verify_password,
)
from app.core.config import settings
from app.core.database import get_db
from app.models.entities import AuditEvent, Project, ProjectMembership, UserAccount

router = APIRouter(tags=["auth-rbac"])


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=4, max_length=255)
    password: str = Field(..., min_length=8, max_length=200)
    display_name: str = Field(..., min_length=1, max_length=120)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=4, max_length=255)
    password: str = Field(..., min_length=1, max_length=200)


class GoogleAuthRequest(BaseModel):
    credential: str = Field(..., min_length=10, max_length=4096)


class UpdateRoleRequest(BaseModel):
    role: str = Field(..., min_length=2, max_length=32)


class UpsertMemberRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=64)
    role: str = Field(..., min_length=2, max_length=32)


def _normalize_email(email: str) -> str:
    val = email.strip().lower()
    if "@" not in val or "." not in val.split("@")[-1]:
        raise HTTPException(status_code=400, detail="Enter a valid email address.")
    return val


@router.post("/api/auth/register")
def register_account(body: RegisterRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    email = _normalize_email(body.email)
    existing = db.query(UserAccount).filter(UserAccount.email == email).first()
    if existing:
        raise HTTPException(status_code=409, detail="An account with that email already exists.")

    human_count = db.query(UserAccount).filter(UserAccount.is_agent.is_(False)).count()
    assigned_role = "owner" if human_count == 0 else "drafter"

    user = UserAccount(
        email=email,
        display_name=body.display_name.strip(),
        password_hash=hash_password(body.password),
        global_role=assigned_role,
        avatar_color=ROLE_COLORS.get(assigned_role, "#38bdf8"),
        is_active=True,
        is_agent=False,
        last_seen_at=datetime.now(timezone.utc),
    )
    db.add(user)
    db.flush()
    record_audit(
        db,
        actor=user,
        action="account.register",
        resource_type="user_account",
        resource_id=user.id,
        details={"email": user.email, "role": assigned_role},
    )
    db.commit()
    db.refresh(user)
    token = create_session_token(user)
    return {
        "token": token,
        "user": user_public_dict(user),
        "permissions": permissions_for_role(user.global_role),
    }


@router.post("/api/auth/login")
def login_account(body: LoginRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    email = _normalize_email(body.email)
    user = db.query(UserAccount).filter(UserAccount.email == email).first()
    if not user or not user.is_active or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    user.last_seen_at = datetime.now(timezone.utc)
    record_audit(
        db,
        actor=user,
        action="account.login",
        resource_type="user_account",
        resource_id=user.id,
    )
    db.commit()
    db.refresh(user)
    token = create_session_token(user)
    return {
        "token": token,
        "user": user_public_dict(user),
        "permissions": permissions_for_role(user.global_role),
    }


@router.get("/api/auth/providers")
def get_auth_providers() -> Dict[str, Any]:
    cid = settings.GOOGLE_CLIENT_ID.strip()
    return {
        "google_enabled": bool(cid),
        "google_client_id": cid or None,
    }


@router.post("/api/auth/google")
def google_sign_in(body: GoogleAuthRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    claims = verify_google_id_token(body.credential)
    sub = claims["sub"]
    email = claims["email"]
    name = claims["name"]
    picture = claims["picture"]

    user = db.query(UserAccount).filter(UserAccount.google_sub == sub).first()
    if user is None:
        user = db.query(UserAccount).filter(UserAccount.email == email).first()

    if user is not None:
        if not user.is_active:
            raise HTTPException(status_code=403, detail="This account is deactivated.")
        if not user.google_sub:
            user.google_sub = sub
        if picture:
            user.avatar_url = picture
        user.last_seen_at = datetime.now(timezone.utc)
    else:
        human_count = db.query(UserAccount).filter(UserAccount.is_agent.is_(False)).count()
        assigned_role = "owner" if human_count == 0 else "drafter"
        user = UserAccount(
            email=email,
            display_name=name,
            password_hash=hash_password(secrets.token_urlsafe(32)),
            global_role=assigned_role,
            avatar_color=ROLE_COLORS.get(assigned_role, "#38bdf8"),
            google_sub=sub,
            avatar_url=picture,
            is_active=True,
            is_agent=False,
            last_seen_at=datetime.now(timezone.utc),
        )
        db.add(user)

    db.flush()
    record_audit(
        db,
        actor=user,
        action="account.google_login",
        resource_type="user_account",
        resource_id=user.id,
        details={"email": user.email, "role": user.global_role},
    )
    db.commit()
    db.refresh(user)
    token = create_session_token(user)
    return {
        "token": token,
        "user": user_public_dict(user),
        "permissions": permissions_for_role(user.global_role),
    }


@router.get("/api/auth/me")
def get_me(user: UserAccount = Depends(get_current_user)) -> Dict[str, Any]:
    return {
        "user": user_public_dict(user),
        "permissions": permissions_for_role(user.global_role),
        "roles_catalog": {r: sorted(perms) for r, perms in ROLE_PERMISSIONS.items()},
    }


@router.get("/api/auth/users")
def list_users(
    actor: UserAccount = Depends(require_permission("manage_members")),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    users = db.query(UserAccount).order_by(UserAccount.is_agent.asc(), UserAccount.created_at.asc()).all()
    return [user_public_dict(u) for u in users]


@router.patch("/api/auth/users/{user_id}/role")
def update_user_role(
    user_id: str,
    body: UpdateRoleRequest,
    actor: UserAccount = Depends(require_permission("manage_members")),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    new_role = body.role.strip().lower()
    if new_role not in VALID_ROLES:
        raise HTTPException(status_code=400, detail=f"Invalid role '{new_role}'.")

    target = db.query(UserAccount).filter(UserAccount.id == user_id).first()
    if not target:
        raise HTTPException(status_code=404, detail="User not found.")

    if target.is_agent and new_role != "agent":
        raise HTTPException(status_code=400, detail="AI agent accounts must remain in the 'agent' role.")
    if not target.is_agent and new_role not in ASSIGNABLE_HUMAN_ROLES:
        raise HTTPException(status_code=400, detail="Human accounts cannot be assigned the 'agent' role.")

    if (target.global_role == "owner" or new_role == "owner") and actor.global_role != "owner":
        raise HTTPException(status_code=403, detail="Only an owner can grant or revoke the owner role.")

    old_role = target.global_role
    target.global_role = new_role
    target.avatar_color = ROLE_COLORS.get(new_role, target.avatar_color)
    record_audit(
        db,
        actor=actor,
        action="role.update",
        resource_type="user_account",
        resource_id=target.id,
        details={"old_role": old_role, "new_role": new_role},
    )
    db.commit()
    db.refresh(target)
    return {
        "user": user_public_dict(target),
        "permissions": permissions_for_role(target.global_role),
    }


@router.get("/api/projects/{project_id}/members")
def list_project_members(
    project_id: str,
    actor: UserAccount = Depends(require_permission("read")),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    if not db.query(Project).filter(Project.id == project_id).first():
        raise HTTPException(status_code=404, detail="Project not found.")
    rows = (
        db.query(ProjectMembership, UserAccount)
        .join(UserAccount, UserAccount.id == ProjectMembership.user_id)
        .filter(ProjectMembership.project_id == project_id)
        .all()
    )
    return [
        {
            "id": m.id,
            "project_id": m.project_id,
            "user_id": m.user_id,
            "role": m.role,
            "user": user_public_dict(u),
            "created_at": m.created_at.isoformat() if m.created_at else None,
        }
        for m, u in rows
    ]


@router.post("/api/projects/{project_id}/members")
def upsert_project_member(
    project_id: str,
    body: UpsertMemberRequest,
    actor: UserAccount = Depends(require_permission("manage_members")),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    if not db.query(Project).filter(Project.id == project_id).first():
        raise HTTPException(status_code=404, detail="Project not found.")
    target_user = db.query(UserAccount).filter(UserAccount.id == body.user_id).first()
    if not target_user:
        raise HTTPException(status_code=404, detail="User not found.")
    role = body.role.strip().lower()
    if role not in VALID_ROLES:
        raise HTTPException(status_code=400, detail=f"Invalid role '{role}'.")
    if role == "owner" and actor.global_role != "owner":
        raise HTTPException(status_code=403, detail="Only an owner can grant project owner role.")

    mem = (
        db.query(ProjectMembership)
        .filter(ProjectMembership.project_id == project_id, ProjectMembership.user_id == target_user.id)
        .first()
    )
    if mem:
        mem.role = role
    else:
        mem = ProjectMembership(project_id=project_id, user_id=target_user.id, role=role)
        db.add(mem)
    db.flush()
    record_audit(
        db,
        actor=actor,
        action="project_member.upsert",
        resource_type="project_membership",
        resource_id=mem.id,
        project_id=project_id,
        details={"target_user_id": target_user.id, "role": role},
    )
    db.commit()
    db.refresh(mem)
    return {
        "id": mem.id,
        "project_id": mem.project_id,
        "user_id": mem.user_id,
        "role": mem.role,
        "user": user_public_dict(target_user),
    }


@router.delete("/api/projects/{project_id}/members/{user_id}")
def delete_project_member(
    project_id: str,
    user_id: str,
    actor: UserAccount = Depends(require_permission("manage_members")),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    mem = (
        db.query(ProjectMembership)
        .filter(ProjectMembership.project_id == project_id, ProjectMembership.user_id == user_id)
        .first()
    )
    if not mem:
        raise HTTPException(status_code=404, detail="Project member not found.")
    db.delete(mem)
    record_audit(
        db,
        actor=actor,
        action="project_member.remove",
        resource_type="project_membership",
        resource_id=mem.id,
        project_id=project_id,
        details={"target_user_id": user_id},
    )
    db.commit()
    return {"removed": True, "project_id": project_id, "user_id": user_id}


@router.get("/api/auth/audit")
def list_audit_events(
    limit: int = Query(100, ge=1, le=500),
    actor: UserAccount = Depends(require_permission("manage_members")),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    events = db.query(AuditEvent).order_by(AuditEvent.created_at.desc()).limit(limit).all()
    return [
        {
            "id": ev.id,
            "project_id": ev.project_id,
            "actor_user_id": ev.actor_user_id,
            "actor_role": ev.actor_role,
            "action": ev.action,
            "resource_type": ev.resource_type,
            "resource_id": ev.resource_id,
            "details": ev.details or {},
            "created_at": ev.created_at.isoformat() if ev.created_at else None,
        }
        for ev in events
    ]
