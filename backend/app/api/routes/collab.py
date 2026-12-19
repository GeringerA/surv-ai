"""Real-time multiplayer presence WebSocket hub and agentic CNN co-labeling proposal routes."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.auth import (
    get_current_user,
    record_audit,
    require_permission,
    role_has_permission,
    verify_ws_user,
)
from app.core.config import settings
from app.core.database import SessionLocal, get_db
from app.core.security import extract_api_key, _is_valid_key
from app.models.entities import AgentProposal, PointCloud, UserAccount

router = APIRouter(tags=["multiplayer-collab"])


class PresenceHub:
    """Async room hub storing connected collaborators and broadcasting live cursors/cameras/edits."""

    def __init__(self) -> None:
        self._rooms: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._lock = asyncio.Lock()

    async def join(self, room_id: str, session_id: str, ws: WebSocket, profile: Dict[str, Any]) -> List[Dict[str, Any]]:
        async with self._lock:
            room = self._rooms.setdefault(room_id, {})
            room[session_id] = {
                "ws": ws,
                "state": {
                    "session_id": session_id,
                    "user_id": profile.get("user_id", session_id),
                    "name": profile.get("name", "Collaborator"),
                    "role": profile.get("role", "drafter"),
                    "is_agent": bool(profile.get("is_agent", False)),
                    "color": profile.get("color", "#38bdf8"),
                    "cursor_xyz": None,
                    "camera_pos": None,
                    "camera_target": None,
                    "active_tool": "orbit",
                    "active_feature_id": None,
                    "status_text": "Joined workspace",
                    "updated_at": time.time(),
                },
            }
            return [entry["state"] for entry in room.values()]

    async def leave(self, room_id: str, session_id: str) -> None:
        async with self._lock:
            room = self._rooms.get(room_id)
            if not room:
                return
            room.pop(session_id, None)
            if not room:
                self._rooms.pop(room_id, None)

    async def update_state(self, room_id: str, session_id: str, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        async with self._lock:
            room = self._rooms.get(room_id)
            if not room or session_id not in room:
                return None
            st = room[session_id]["state"]
            for k in ("cursor_xyz", "camera_pos", "camera_target", "active_tool", "active_feature_id", "status_text"):
                if k in patch:
                    st[k] = patch[k]
            st["updated_at"] = time.time()
            return dict(st)

    async def snapshot(self, room_id: str) -> List[Dict[str, Any]]:
        async with self._lock:
            room = self._rooms.get(room_id)
            if not room:
                return []
            return [dict(entry["state"]) for entry in room.values()]

    async def broadcast(self, room_id: str, payload: Dict[str, Any], exclude_session: Optional[str] = None) -> None:
        async with self._lock:
            room = self._rooms.get(room_id)
            if not room:
                return
            targets = [
                (sid, entry["ws"])
                for sid, entry in room.items()
                if sid != exclude_session
            ]
        raw = json.dumps(payload)
        dead: List[str] = []
        for sid, ws in targets:
            try:
                await ws.send_text(raw)
            except Exception:
                dead.append(sid)
        for sid in dead:
            await self.leave(room_id, sid)


presence_hub = PresenceHub()


def _proposal_to_dict(p: AgentProposal) -> Dict[str, Any]:
    return {
        "id": p.id,
        "point_cloud_id": p.point_cloud_id,
        "agent_user_id": p.agent_user_id,
        "target_geometry_id": p.target_geometry_id,
        "proposal_type": p.proposal_type,
        "feature_type": p.feature_type,
        "label": p.label,
        "proposed_geometry": p.proposed_geometry,
        "confidence": float(p.confidence or 0.0),
        "rationale": p.rationale or "",
        "status": p.status,
        "reviewed_by_user_id": p.reviewed_by_user_id,
        "created_at": p.created_at.isoformat() if p.created_at else None,
        "reviewed_at": p.reviewed_at.isoformat() if p.reviewed_at else None,
    }


class CreateProposalRequest(BaseModel):
    target_geometry_id: Optional[str] = None
    proposal_type: str = Field(default="cnn_adjustment", max_length=48)
    feature_type: str = Field(..., min_length=1, max_length=64)
    label: str = Field(..., min_length=1, max_length=120)
    proposed_geometry: Dict[str, Any]
    confidence: float = Field(default=0.88, ge=0.0, le=1.0)
    rationale: str = Field(default="", max_length=1000)


class ResolveProposalRequest(BaseModel):
    decision: str = Field(..., pattern="^(accepted|adjusted|rejected)$")
    adjusted_geometry: Optional[Dict[str, Any]] = None
    lock: bool = False


@router.get("/api/collab/{point_cloud_id}/presence")
async def get_room_presence(point_cloud_id: str) -> Dict[str, Any]:
    participants = await presence_hub.snapshot(point_cloud_id)
    return {"point_cloud_id": point_cloud_id, "participants": participants}


@router.get("/api/collab/{point_cloud_id}/agent-proposals")
def list_agent_proposals(
    point_cloud_id: str,
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    rows = (
        db.query(AgentProposal)
        .filter(AgentProposal.point_cloud_id == point_cloud_id)
        .order_by(AgentProposal.created_at.desc())
        .limit(100)
        .all()
    )
    return [_proposal_to_dict(r) for r in rows]


@router.post("/api/collab/{point_cloud_id}/agent-proposals")
async def create_agent_proposal(
    point_cloud_id: str,
    body: CreateProposalRequest,
    actor: UserAccount = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    if not (
        role_has_permission(actor.global_role, "propose_cnn_edit")
        or role_has_permission(actor.global_role, "edit_geometry")
    ):
        raise HTTPException(
            status_code=403,
            detail=f"Role '{actor.global_role}' cannot create CNN adjustment proposals.",
        )

    pc = db.query(PointCloud).filter(PointCloud.id == point_cloud_id).first()
    if not pc:
        raise HTTPException(status_code=404, detail="Point cloud not found.")

    prop = AgentProposal(
        point_cloud_id=point_cloud_id,
        agent_user_id=actor.id,
        target_geometry_id=body.target_geometry_id,
        proposal_type=body.proposal_type,
        feature_type=body.feature_type,
        label=body.label,
        proposed_geometry=body.proposed_geometry,
        confidence=body.confidence,
        rationale=body.rationale,
        status="pending",
    )
    db.add(prop)
    db.flush()
    record_audit(
        db,
        actor=actor,
        action="agent_proposal.create",
        resource_type="agent_proposal",
        resource_id=prop.id,
        project_id=pc.project_id,
        details={"feature_type": prop.feature_type, "label": prop.label},
    )
    db.commit()
    db.refresh(prop)
    out = _proposal_to_dict(prop)
    await presence_hub.broadcast(point_cloud_id, {"type": "agent_proposal", "proposal": out})
    return out


@router.post("/api/collab/agent-proposals/{proposal_id}/resolve")
async def resolve_agent_proposal(
    proposal_id: str,
    body: ResolveProposalRequest,
    actor: UserAccount = Depends(require_permission("review_agent_proposal")),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    if body.lock and not role_has_permission(actor.global_role, "approve_geometry"):
        raise HTTPException(
            status_code=403,
            detail=f"Role '{actor.global_role}' cannot lock/approve geometries (requires pls_reviewer or higher).",
        )

    prop = db.query(AgentProposal).filter(AgentProposal.id == proposal_id).first()
    if not prop:
        raise HTTPException(status_code=404, detail="Proposal not found.")

    prop.status = body.decision
    if body.adjusted_geometry is not None:
        prop.proposed_geometry = body.adjusted_geometry
    prop.reviewed_by_user_id = actor.id
    prop.reviewed_at = datetime.now(timezone.utc)

    pc = db.query(PointCloud).filter(PointCloud.id == prop.point_cloud_id).first()
    record_audit(
        db,
        actor=actor,
        action=f"agent_proposal.{body.decision}",
        resource_type="agent_proposal",
        resource_id=prop.id,
        project_id=pc.project_id if pc else None,
        details={"locked": body.lock, "label": prop.label},
    )
    db.commit()
    db.refresh(prop)
    out = _proposal_to_dict(prop)
    await presence_hub.broadcast(
        prop.point_cloud_id,
        {"type": "proposal_resolved", "proposal": out, "locked": body.lock, "by": actor.display_name},
    )
    return out


@router.websocket("/ws/presence/{point_cloud_id}")
async def ws_presence_room(websocket: WebSocket, point_cloud_id: str) -> None:
    """Real-time multiplayer room for cursor positions, camera follow poses, and live edits."""
    db = SessionLocal()
    profile: Optional[Dict[str, Any]] = None
    try:
        profile = verify_ws_user(websocket, db)
        if profile is None:
            expected_key = settings.API_KEY.strip()
            provided_key = extract_api_key(websocket.headers, websocket.query_params)
            if settings.is_production and (not expected_key or not _is_valid_key(provided_key, expected_key)):
                await websocket.close(code=1008)
                return
            if expected_key and not _is_valid_key(provided_key, expected_key):
                await websocket.close(code=1008)
                return
            profile = {
                "user_id": websocket.query_params.get("user_id") or f"guest-{uuid.uuid4().hex[:6]}",
                "name": websocket.query_params.get("name") or "Collaborator",
                "role": "drafter" if not settings.is_production else "viewer",
                "is_agent": websocket.query_params.get("is_agent") == "true",
                "color": websocket.query_params.get("color") or "#38bdf8",
            }
        pending = [
            _proposal_to_dict(r)
            for r in db.query(AgentProposal)
            .filter(AgentProposal.point_cloud_id == point_cloud_id, AgentProposal.status == "pending")
            .order_by(AgentProposal.created_at.desc())
            .limit(50)
            .all()
        ]
    finally:
        db.close()

    await websocket.accept()
    session_id = str(uuid.uuid4())
    participants = await presence_hub.join(point_cloud_id, session_id, websocket, profile)
    await websocket.send_text(
        json.dumps(
            {
                "type": "room_state",
                "session_id": session_id,
                "participants": participants,
                "proposals": pending,
            }
        )
    )
    await presence_hub.broadcast(
        point_cloud_id,
        {
            "type": "participant_joined",
            "participant": next((p for p in participants if p["session_id"] == session_id), None),
        },
        exclude_session=session_id,
    )

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            mtype = msg.get("type")
            if mtype == "presence_update":
                updated = await presence_hub.update_state(point_cloud_id, session_id, msg)
                if updated:
                    await presence_hub.broadcast(
                        point_cloud_id,
                        {"type": "presence_update", "participant": updated},
                        exclude_session=session_id,
                    )
            elif mtype == "geometry_patch":
                if not role_has_permission(str(profile.get("role", "viewer")), "edit_geometry"):
                    await websocket.send_text(json.dumps({"type": "error", "detail": "Read-only role cannot broadcast geometry edits."}))
                    continue
                await presence_hub.broadcast(
                    point_cloud_id,
                    {
                        "type": "geometry_patch",
                        "from_session": session_id,
                        "from_name": profile.get("name"),
                        "patch": msg.get("patch"),
                    },
                    exclude_session=session_id,
                )
            elif mtype == "proposal_event":
                await presence_hub.broadcast(point_cloud_id, msg, exclude_session=session_id)
    except WebSocketDisconnect:
        pass
    finally:
        await presence_hub.leave(point_cloud_id, session_id)
        await presence_hub.broadcast(point_cloud_id, {"type": "participant_left", "session_id": session_id})
