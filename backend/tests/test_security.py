"""Security regression tests for SURV.AI backend."""

from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import settings
from app.core.security import rate_limiter
from app.main import app
from app.schemas.api import TrainedModelOut


def test_model_downloads_blocked_by_default():
    rate_limiter.reset()
    with TestClient(app) as client:
        r_pt = client.get("/api/models/any-model-id/download")
        assert r_pt.status_code == 403
        r_onnx = client.get("/api/models/any-model-id/download-onnx")
        assert r_onnx.status_code == 403


def test_local_file_import_blocked_and_dir_sandboxed(tmp_path: Path, monkeypatch):
    rate_limiter.reset()
    outside = tmp_path / "outside.laz"
    outside.write_bytes(b"dummy")

    with TestClient(app) as client:
        r_ins = client.post("/api/pointclouds/inspect-local", json={"file_path": str(outside)})
        assert r_ins.status_code == 403

        projs = client.get("/api/projects").json()
        proj_id = projs[0]["id"]
        r_imp = client.post(
            f"/api/projects/{proj_id}/pointclouds/import-local",
            json={"file_path": str(outside)},
        )
        assert r_imp.status_code == 403

        allowed_dir = tmp_path / "allowed"
        allowed_dir.mkdir()
        monkeypatch.setattr(settings, "ALLOW_LOCAL_FILE_IMPORT", True)
        monkeypatch.setattr(settings, "LOCAL_IMPORT_ALLOWED_DIR", str(allowed_dir))

        r_trav = client.post(
            "/api/pointclouds/inspect-local",
            json={"file_path": str(allowed_dir / ".." / "outside.laz")},
        )
        assert r_trav.status_code == 403


def test_api_key_auth_and_production_fail_closed(monkeypatch):
    rate_limiter.reset()
    with TestClient(app) as client:
        monkeypatch.setattr(settings, "API_KEY", "super-secret-survai-key")

        assert client.get("/api/health").status_code == 200
        assert client.get("/api/projects").status_code == 401
        assert client.get("/api/projects", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get("/api/projects", headers={"X-API-Key": "super-secret-survai-key"}).status_code == 200
        assert client.get("/api/projects", headers={"Authorization": "Bearer super-secret-survai-key"}).status_code == 200

        # Production mode with empty API_KEY must fail closed (503)
        monkeypatch.setattr(settings, "SURVAI_ENV", "production")
        monkeypatch.setattr(settings, "API_KEY", "")
        assert client.get("/api/projects").status_code == 503


def test_production_hides_info_wandb_and_minimizes_health(monkeypatch):
    rate_limiter.reset()
    monkeypatch.setattr(settings, "SURVAI_ENV", "production")
    monkeypatch.setattr(settings, "API_KEY", "prod-test-key")
    monkeypatch.setattr(settings, "ENABLE_ADMIN_ROUTES", False)

    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json() == {"status": "ok"}

        hdrs = {"X-API-Key": "prod-test-key"}
        assert client.get("/api/info", headers=hdrs).status_code == 403
        assert client.get("/api/settings/wandb", headers=hdrs).status_code == 403
        assert client.put("/api/settings/wandb", headers=hdrs, json={"mode": "disabled"}).status_code == 403
        assert client.post("/api/models/abc/activate", headers=hdrs).status_code == 403


def test_cors_rejects_untrusted_origin_and_sets_security_headers():
    rate_limiter.reset()
    with TestClient(app) as client:
        res = client.get("/api/health", headers={"Origin": "https://competitor.example"})
        assert res.status_code == 200
        assert "access-control-allow-origin" not in res.headers
        assert res.headers.get("x-content-type-options") == "nosniff"
        assert res.headers.get("x-frame-options") == "DENY"
        assert res.headers.get("referrer-policy") == "no-referrer"
        assert res.headers.get("cache-control") == "no-store"

        allowed = client.get("/api/health", headers={"Origin": "http://localhost:3000"})
        assert allowed.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_rate_limiter_enforces_429(monkeypatch):
    rate_limiter.reset()
    monkeypatch.setattr(settings, "RATE_LIMIT_PER_MINUTE", 3)
    with TestClient(app) as client:
        for _ in range(3):
            assert client.get("/api/projects").status_code == 200
        blocked = client.get("/api/projects")
        assert blocked.status_code == 429
        assert blocked.headers.get("retry-after") == "60"
    rate_limiter.reset()


def test_trained_model_out_redacts_server_paths():
    dto = TrainedModelOut(
        id="m1",
        name="Test Model",
        architecture="voxel_unet",
        dataset_id=None,
        checkpoint_path=r"C:\Users\PC\secret\checkpoints\m1.pt",
        onnx_path="/app/data/checkpoints/m1.onnx",
        config={},
        metrics={},
        status="completed",
        is_active=True,
        current_epoch=1,
        total_epochs=1,
        logs=[],
        created_at=datetime.now(timezone.utc),
        completed_at=None,
    )
    assert dto.checkpoint_path == "m1.pt"
    assert dto.onnx_path == "m1.onnx"
