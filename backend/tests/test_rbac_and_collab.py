"""Tests for RBAC, account management, audit logging, multiplayer presence WS & agentic CNN proposals."""

from __future__ import annotations

import uuid

from fastapi.testclient import TestClient

from app.main import app


def _register(client: TestClient, email: str, password: str, name: str) -> dict:
    r = client.post(
        "/api/auth/register",
        json={"email": email, "password": password, "display_name": name},
    )
    assert r.status_code == 200, r.text
    return r.json()


def test_rbac_accounts_roles_and_proposals() -> None:
    with TestClient(app) as client:
        suf = uuid.uuid4().hex[:6]
        owner_data = _register(client, f"owner-{suf}@surv.ai", "StrongPass!123", "Workspace Owner")
        owner_hdr = {"Authorization": f"Bearer {owner_data['token']}"}

        drafter_data = _register(client, f"drafter-{suf}@surv.ai", "StrongPass!123", "Survey Drafter")
        drafter_hdr = {"Authorization": f"Bearer {drafter_data['token']}"}
        assert drafter_data["user"]["global_role"] == "drafter"

        # Login works and /me returns permissions
        login_r = client.post(
            "/api/auth/login",
            json={"email": f"drafter-{suf}@surv.ai", "password": "StrongPass!123"},
        )
        assert login_r.status_code == 200
        me_r = client.get("/api/auth/me", headers=drafter_hdr)
        assert me_r.status_code == 200
        assert "edit_geometry" in me_r.json()["permissions"]

        # Drafter cannot manage roles or read audit logs
        assert client.get("/api/auth/users", headers=drafter_hdr).status_code == 403
        assert client.get("/api/auth/audit", headers=drafter_hdr).status_code == 403

        # Promote owner_data to owner explicitly in case existing DB already had a human account
        from app.core.database import SessionLocal
        from app.models.entities import UserAccount

        with SessionLocal() as db:
            u = db.query(UserAccount).filter(UserAccount.id == owner_data["user"]["id"]).first()
            u.global_role = "owner"
            db.commit()

        # Owner can demote a user to viewer and read audit log
        viewer_data = _register(client, f"viewer-{suf}@surv.ai", "StrongPass!123", "Read Only Viewer")
        viewer_hdr = {"Authorization": f"Bearer {viewer_data['token']}"}
        role_r = client.patch(
            f"/api/auth/users/{viewer_data['user']['id']}/role",
            json={"role": "viewer"},
            headers=owner_hdr,
        )
        assert role_r.status_code == 200, role_r.text
        assert role_r.json()["user"]["global_role"] == "viewer"

        audit_r = client.get("/api/auth/audit", headers=owner_hdr)
        assert audit_r.status_code == 200
        assert any(ev["action"] == "role.update" for ev in audit_r.json())

        # Create an AgentProposal and verify RBAC enforcement on resolve + lock
        pcs = client.get("/api/pointclouds", headers=owner_hdr).json()
        assert len(pcs) >= 1
        pc_id = pcs[0]["id"]

        prop_r = client.post(
            f"/api/collab/{pc_id}/agent-proposals",
            json={
                "proposal_type": "cnn_adjustment",
                "feature_type": "turn_arrow",
                "label": "Right Turn Arrow",
                "proposed_geometry": {"vertices": [[0, 0, 0], [1, 0, 0], [1, 2, 0]], "feature_type": "turn_arrow"},
                "confidence": 0.91,
                "rationale": "Snapped rough paint contour to canonical MUTCD right-turn template.",
            },
            headers=drafter_hdr,
        )
        assert prop_r.status_code == 200, prop_r.text
        prop_id = prop_r.json()["id"]

        # Viewer CANNOT resolve proposals
        assert (
            client.post(
                f"/api/collab/agent-proposals/{prop_id}/resolve",
                json={"decision": "accepted"},
                headers=viewer_hdr,
            ).status_code
            == 403
        )

        # Drafter CANNOT lock/approve (requires pls_reviewer or higher)
        assert (
            client.post(
                f"/api/collab/agent-proposals/{prop_id}/resolve",
                json={"decision": "accepted", "lock": True},
                headers=drafter_hdr,
            ).status_code
            == 403
        )

        # Drafter CAN accept without locking
        ok_r = client.post(
            f"/api/collab/agent-proposals/{prop_id}/resolve",
            json={"decision": "accepted", "lock": False},
            headers=drafter_hdr,
        )
        assert ok_r.status_code == 200
        assert ok_r.json()["status"] == "accepted"

        # Cleanup test users & proposal cleanly from local dev DB
        from app.models.entities import AgentProposal, AuditEvent

        with SessionLocal() as db:
            db.query(AgentProposal).filter(AgentProposal.id == prop_id).delete()
            uids = [owner_data["user"]["id"], drafter_data["user"]["id"], viewer_data["user"]["id"]]
            db.query(AuditEvent).filter(AuditEvent.actor_user_id.in_(uids)).delete(synchronize_session=False)
            db.query(UserAccount).filter(UserAccount.id.in_(uids)).delete(synchronize_session=False)
            db.commit()


def test_ws_presence_two_clients_broadcast() -> None:
    with TestClient(app) as client:
        pc_id = "test-presence-room"
        with client.websocket_connect(f"/ws/presence/{pc_id}?name=DrafterA&user_id=u1") as ws1:
            init1 = ws1.receive_json()
            assert init1["type"] == "room_state"
            with client.websocket_connect(f"/ws/presence/{pc_id}?name=Gen9Agent&user_id=a1&is_agent=true") as ws2:
                init2 = ws2.receive_json()
                assert init2["type"] == "room_state"
                assert len(init2["participants"]) == 2
                joined_msg = ws1.receive_json()
                assert joined_msg["type"] == "participant_joined"

                ws2.send_json({
                    "type": "presence_update",
                    "cursor_xyz": [1.5, 2.5, 0.1],
                    "camera_pos": [10.0, -10.0, 8.0],
                    "camera_target": [1.5, 2.5, 0.1],
                    "status_text": "Refining Right Turn Arrow",
                })
                upd = ws1.receive_json()
                assert upd["type"] == "presence_update"
                assert upd["participant"]["cursor_xyz"] == [1.5, 2.5, 0.1]
                assert upd["participant"]["is_agent"] is True


def test_google_auth_endpoint_and_role_preservation(monkeypatch) -> None:
    from app.api.routes import auth as auth_routes
    from app.core.config import settings
    from app.core.database import SessionLocal
    from app.models.entities import AuditEvent, UserAccount

    with TestClient(app) as client:
        # Providers endpoint reports status cleanly
        prov = client.get("/api/auth/providers")
        assert prov.status_code == 200
        assert "google_enabled" in prov.json()

        # Fail closed when GOOGLE_CLIENT_ID is unset
        monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", "")
        r_unconf = client.post("/api/auth/google", json={"credential": "fake.jwt.token.value"})
        assert r_unconf.status_code == 503

        # With mocked Google ID token verifier, first sign-in creates linked user,
        # subsequent sign-in preserves an updated RBAC role (e.g. pls_reviewer).
        suf = uuid.uuid4().hex[:6]
        fake_sub = f"google-sub-{suf}"
        fake_email = f"guser-{suf}@surv.ai"
        fake_pic = "https://lh3.googleusercontent.com/a/default-user"

        monkeypatch.setattr(
            auth_routes,
            "verify_google_id_token",
            lambda cred: {
                "sub": fake_sub,
                "email": fake_email,
                "name": "Google Surveyor",
                "picture": fake_pic,
            },
        )
        r1 = client.post("/api/auth/google", json={"credential": "valid.mock.google.jwt"})
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        uid = d1["user"]["id"]
        assert d1["user"]["google_linked"] is True
        assert d1["user"]["avatar_url"] == fake_pic
        assert d1["token"].startswith("surv.")

        with SessionLocal() as db:
            u = db.query(UserAccount).filter(UserAccount.id == uid).first()
            u.global_role = "pls_reviewer"
            db.commit()

        r2 = client.post("/api/auth/google", json={"credential": "valid.mock.google.jwt"})
        assert r2.status_code == 200
        assert r2.json()["user"]["global_role"] == "pls_reviewer"
        assert "approve_geometry" in r2.json()["permissions"]

        with SessionLocal() as db:
            db.query(AuditEvent).filter(AuditEvent.actor_user_id == uid).delete(synchronize_session=False)
            db.query(UserAccount).filter(UserAccount.id == uid).delete(synchronize_session=False)
            db.commit()
