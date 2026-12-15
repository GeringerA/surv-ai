"""End-to-end backend tests covering ML architectures, training, inference, consensus, and CAD exports."""

from pathlib import Path

import ezdxf
import laspy
import numpy as np
import torch
from fastapi.testclient import TestClient

from app.main import app
from app.ml.architectures.detection_head import DetectionHead3D, nms_3d_axis_aligned
from app.ml.architectures.pointnet2 import PointNet2SemanticSeg
from app.ml.architectures.vectorization_head import PolylineRefinementHead
from app.ml.architectures.voxel_unet import VoxelUNet3D
from app.ml.datasets.pointcloud_dataset import PointCloudSample
from app.ml.inference.engine import InferenceEngine
from app.ml.training.trainer import PointCloudTrainer, TrainingConfig
from app.services.synthetic_lidar import generate_civil_corridor


def test_architectures_forward_backward():
    xyz = torch.randn(2, 512, 3)
    feats = torch.randn(2, 512, 7)

    pn2 = PointNet2SemanticSeg(num_classes=11, in_channels=7, width_mult=0.5)
    logits, emb = pn2(xyz, feats, return_embeddings=True)
    assert logits.shape == (2, 512, 11)
    assert emb.shape == (2, 512, 128)
    logits.sum().backward()

    vunet = VoxelUNet3D(num_classes=11, in_channels=7, grid_size=16, base_channels=16)
    v_logits, v_emb = vunet(xyz, feats, return_embeddings=True)
    assert v_logits.shape == (2, 512, 11)
    assert v_emb.shape == (2, 512, 128)
    v_logits.sum().backward()

    det = DetectionHead3D(in_channels=128, num_det_classes=3)
    out = det(xyz, v_emb.detach())
    assert out["centers"].shape == (2, 512, 3)
    assert out["sizes"].shape == (2, 512, 3)
    assert out["cls_logits"].shape == (2, 512, 4)

    keep = nms_3d_axis_aligned(
        np.array([[0, 0, 0, 1, 1, 1], [0.1, 0, 0, 1, 1, 1], [5, 5, 0, 1, 1, 1]], dtype=np.float32),
        np.array([0.9, 0.8, 0.85], dtype=np.float32),
    )
    assert keep == [0, 2]

    poly_head = PolylineRefinementHead()
    verts = torch.randn(1, 10, 3)
    refined = poly_head(verts)
    assert refined.shape == (1, 10, 3)


def test_trainer_and_inference_engine(tmp_path: Path):
    scan = generate_civil_corridor(num_points=18_000, seed=11)
    sample = PointCloudSample(
        positions=scan["positions"],
        rgb=scan["rgb"],
        intensity=scan["intensity"],
        labels=scan["labels"],
    )
    ckpt = tmp_path / "test_model.pt"
    cfg = TrainingConfig(
        architecture="voxel_unet",
        epochs=2,
        batch_size=2,
        num_points=1024,
        train_samples_per_epoch=6,
        val_samples_per_epoch=2,
    )
    trainer = PointCloudTrainer(cfg, ckpt)
    metrics = trainer.fit([sample])
    assert ckpt.exists()
    assert "miou" in metrics

    engine = InferenceEngine(checkpoint_path=ckpt, runtime="pytorch")
    res = engine.predict(scan["positions"], scan["rgb"], scan["intensity"], run_vectorization=True)
    assert res["predictions"].shape == (scan["positions"].shape[0],)
    assert res["confidence"].shape == (scan["positions"].shape[0],)
    assert "pytorch" in res["runtime_used"]

    # Verify vectorizers extract curbs, poles, wires, and buildings cleanly with fit metrics
    base_engine = InferenceEngine(runtime="baseline-geometric")
    base_res = base_engine.predict(scan["positions"], scan["rgb"], scan["intensity"], run_vectorization=True)
    assert len(base_res["features"]) > 0
    poly_feats = [f for f in base_res["features"] if f["annotation_type"] == "polyline"]
    assert len(poly_feats) > 0
    for f in base_res["features"]:
        fit = f["attributes"].get("fit")
        assert fit is not None
        for k in ("rmse_3d_m", "rmse_xy_m", "rmse_z_m", "p95_err_m", "max_err_m", "inlier_ratio", "quality_grade"):
            assert k in fit
        assert fit["quality_grade"] in ("tight", "acceptable", "loose", "unverified")
    assert isinstance(poly_feats[0]["attributes"]["fit"].get("segment_errors"), list)

    # Export to ONNX and run ONNX Runtime inference + benchmark (VoxelUNet3D)
    from app.ml.inference.onnx_runtime import benchmark_checkpoint, export_checkpoint_to_onnx

    onnx_path = tmp_path / "test_model.onnx"
    exp = export_checkpoint_to_onnx(ckpt, onnx_path)
    assert onnx_path.exists()
    assert exp["file_size_mb"] > 0

    ort_engine = InferenceEngine(onnx_path=onnx_path, runtime="onnx")
    ort_res = ort_engine.predict(scan["positions"], scan["rgb"], scan["intensity"], run_vectorization=False)
    assert ort_res["predictions"].shape == (scan["positions"].shape[0],)
    assert "onnxruntime" in ort_res["runtime_used"]

    bench = benchmark_checkpoint(ckpt, onnx_path=onnx_path, num_runs=4)
    assert bench["onnx_ms"] > 0 and bench["pytorch_ms"] > 0

    # PointNet++ ONNX export + ONNX Runtime smoke test
    pn_ckpt = tmp_path / "pn2.pt"
    pn_cfg = TrainingConfig(
        architecture="pointnet2",
        epochs=1,
        batch_size=2,
        num_points=512,
        train_samples_per_epoch=4,
        val_samples_per_epoch=2,
    )
    PointCloudTrainer(pn_cfg, pn_ckpt).fit([sample])
    pn_onnx = tmp_path / "pn2.onnx"
    export_checkpoint_to_onnx(pn_ckpt, pn_onnx)
    pn_ort = InferenceEngine(onnx_path=pn_onnx, runtime="onnx")
    pn_res = pn_ort.predict(scan["positions"], scan["rgb"], scan["intensity"], run_vectorization=False)
    assert pn_res["predictions"].shape == (scan["positions"].shape[0],)
    assert "onnxruntime" in pn_res["runtime_used"]


def test_api_endpoints_consensus_and_exports(tmp_path: Path):
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert "onnxruntime_version" in h.json()

        projs = client.get("/api/projects").json()
        assert len(projs) >= 1
        proj_id = projs[0]["id"]

        pcs = client.get(f"/api/projects/{proj_id}/pointclouds").json()
        assert len(pcs) >= 1
        pc = next((c for c in pcs if "Oakridge" in c["name"]), pcs[-1])
        pc_id = pc["id"]
        n_pts = pc["point_count"]

        # Binary endpoint
        bin_resp = client.get(f"/api/pointclouds/{pc_id}/binary?annotator_id=lead-surveyor&include_consensus=true")
        assert bin_resp.status_code == 200
        expected_len = 24 + n_pts * (12 + 3 + 4 + 1 + 4 + 1)
        assert len(bin_resp.content) == expected_len

        # Consensus endpoint
        cons = client.get(f"/api/pointclouds/{pc_id}/consensus").json()
        assert cons["annotator_count"] >= 2
        assert 0.0 <= cons["cohens_kappa"] <= 1.0

        # Create geometry & run HITL edit / revert / sync-labels / exports
        g_resp = client.post(
            f"/api/pointclouds/{pc_id}/geometries",
            json={
                "annotator_id": "ai",
                "annotation_type": "polyline",
                "class_id": 3,
                "label": "Test Curb Flowline",
                "source": "ai",
                "geometry": {"vertices": [[0, 5.2, 0.16], [10, 5.2, 0.16]], "feature_type": "curb_flowline"},
            },
        )
        assert g_resp.status_code == 200
        g_data = g_resp.json()
        assert g_data["review_status"] == "unreviewed"
        gid = g_data["id"]

        # Human edits vertex -> tracks original_geometry, edit_count, shift & fit metrics
        patch_resp = client.patch(
            f"/api/geometries/{gid}",
            json={
                "annotator_id": "lead-surveyor",
                "geometry": {"vertices": [[0, 5.35, 0.16], [10, 5.35, 0.16]], "feature_type": "curb_flowline"},
            },
        )
        assert patch_resp.status_code == 200
        patched = patch_resp.json()
        assert patched["review_status"] == "corrected"
        assert patched["edit_count"] == 1
        assert patched["original_geometry"]["vertices"][0][1] == 5.2
        assert patched["attributes"]["hitl"]["mean_vertex_shift_m"] > 0.1
        assert "fit" in patched["attributes"]
        assert "rmse_3d_m" in patched["attributes"]["fit"]

        # Re-evaluate fits endpoint
        eval_resp = client.post(f"/api/pointclouds/{pc_id}/geometries/evaluate-fits")
        assert eval_resp.status_code == 200
        assert any(item["id"] == gid and "fit" in item["attributes"] for item in eval_resp.json())

        # HITL summary & CAD-to-label sync
        sum_resp = client.get(f"/api/pointclouds/{pc_id}/hitl/summary")
        assert sum_resp.status_code == 200
        assert sum_resp.json()["corrected"] >= 1

        sync_resp = client.post(
            f"/api/pointclouds/{pc_id}/hitl/sync-labels",
            json={"annotator_id": "lead-surveyor", "geometry_ids": [gid], "tolerance_m": 0.5},
        )
        assert sync_resp.status_code == 200
        assert sync_resp.json()["geometries_synced"] == 1

        # Revert restores original AI geometry
        rev_resp = client.post(f"/api/geometries/{gid}/revert")
        assert rev_resp.status_code == 200
        assert rev_resp.json()["geometry"]["vertices"][0][1] == 5.2

        # HITL Corrections JSON Export
        hitl_resp = client.post(f"/api/pointclouds/{pc_id}/export/hitl-corrections")
        assert hitl_resp.status_code == 200
        assert "records" in hitl_resp.json()

        # DXF Export verification
        dxf_resp = client.post(f"/api/pointclouds/{pc_id}/export/dxf")
        assert dxf_resp.status_code == 200
        dxf_file = tmp_path / "out.dxf"
        dxf_file.write_bytes(dxf_resp.content)
        doc = ezdxf.readfile(str(dxf_file))
        assert "V-ROAD-EOP" in doc.layers
        assert "V-ROAD-CURB-FL" in doc.layers
        assert "V-ROAD-CURB-BC" in doc.layers
        assert len(list(doc.modelspace())) >= 1

        # GeoJSON Export
        geo_resp = client.post(f"/api/pointclouds/{pc_id}/export/geojson")
        assert geo_resp.status_code == 200
        assert geo_resp.json()["type"] == "FeatureCollection"

        # Classified LAS Export
        las_resp = client.post(f"/api/pointclouds/{pc_id}/export/las?annotator_id=lead-surveyor")
        assert las_resp.status_code == 200
        las_file = tmp_path / "out.las"
        las_file.write_bytes(las_resp.content)
        las = laspy.read(str(las_file))
        assert len(las.points) == n_pts

        # Clean up temporary test geometry so workspace DB stays clean
        del_resp = client.delete(f"/api/geometries/{gid}")
        assert del_resp.status_code == 200


def test_surveying_units_and_dxf_insunits(tmp_path: Path):
    from app.core.units import INTL_FOOT_TO_M, US_SURVEY_FOOT_TO_M, meters_to_unit_factor
    from app.services.dxf_exporter import export_geometries_to_dxf
    from app.services.geojson_exporter import export_geometries_to_geojson

    # Verify exact 2 ppm distinction between US Survey Foot and International Foot
    assert abs(US_SURVEY_FOOT_TO_M - (1200.0 / 3937.0)) < 1e-12
    assert abs(INTL_FOOT_TO_M - 0.3048) < 1e-12
    assert US_SURVEY_FOOT_TO_M > INTL_FOOT_TO_M

    class DummyGeom:
        id = "g1"
        label = "Test Span"
        class_id = 8
        annotation_type = "polyline"
        source = "ai"
        confidence = 0.95
        geometry = {"vertices": [[0.0, 0.0, 0.0], [100.0, 0.0, 10.0]], "feature_type": "wire"}
        attributes = {"fit": {"rmse_3d_m": 0.02, "quality_grade": "tight"}}

    for unit_key, expected_ins in [("m", 6), ("us_ft", 21), ("intl_ft", 2)]:
        dxf_path = tmp_path / f"test_{unit_key}.dxf"
        export_geometries_to_dxf(dxf_path, [DummyGeom()], offset=(0.0, 0.0, 0.0), unit=unit_key)
        doc = ezdxf.readfile(str(dxf_path))
        assert doc.header["$INSUNITS"] == expected_ins
        plines = [e for e in doc.modelspace() if e.dxftype() == "POLYLINE"]
        assert len(plines) == 1
        pts = list(plines[0].points())
        expected_x1 = 100.0 * meters_to_unit_factor(unit_key)
        assert abs(pts[1][0] - expected_x1) < 1e-5

        geo_path = tmp_path / f"test_{unit_key}.geojson"
        export_geometries_to_geojson(geo_path, [DummyGeom()], offset=(0.0, 0.0, 0.0), unit=unit_key)
        import json
        fc = json.loads(geo_path.read_text(encoding="utf-8"))
        assert fc["unit"] == unit_key
        assert abs(fc["features"][0]["geometry"]["coordinates"][1][0] - expected_x1) < 1e-5


def test_building_footprint_vs_roofline_and_overhang(tmp_path: Path):
    from app.ml.vectorization.building_extractor import extract_building_polygons
    from app.services.dxf_exporter import export_geometries_to_dxf

    rng = np.random.default_rng(7)
    chunks_xyz = []
    chunks_lbl = []

    # Ground points around building at Z = 1.0 m
    gx = rng.uniform(-10, 10, 400)
    gy = rng.uniform(-10, 10, 400)
    chunks_xyz.append(np.stack([gx, gy, np.full(400, 1.0)], axis=1))
    chunks_lbl.append(np.ones(400, dtype=np.uint8))

    # Vertical walls at |x| = 4.0, |y| = 3.0 from Z = 1.0 to 7.0 m (no eave overhang on walls)
    for wx_const in (-4.0, 4.0):
        wy = rng.uniform(-3.0, 3.0, 180)
        wz = rng.uniform(1.0, 6.8, 180)
        chunks_xyz.append(np.stack([np.full(180, wx_const), wy, wz], axis=1))
        chunks_lbl.append(np.full(180, 5, dtype=np.uint8))
    for wy_const in (-3.0, 3.0):
        wx = rng.uniform(-4.0, 4.0, 180)
        wz = rng.uniform(1.0, 6.8, 180)
        chunks_xyz.append(np.stack([wx, np.full(180, wy_const), wz], axis=1))
        chunks_lbl.append(np.full(180, 5, dtype=np.uint8))

    # Overhanging roof at Z = 7.2 m extending 0.8 m beyond walls (|x| <= 4.8, |y| <= 3.8)
    rx = rng.uniform(-4.8, 4.8, 300)
    ry = rng.uniform(-3.8, 3.8, 300)
    rz = np.full(300, 7.2) + rng.normal(0.0, 0.015, 300)
    chunks_xyz.append(np.stack([rx, ry, rz], axis=1))
    chunks_lbl.append(np.full(300, 5, dtype=np.uint8))

    pos = np.vstack(chunks_xyz).astype(np.float32)
    lbl = np.concatenate(chunks_lbl).astype(np.uint8)
    feats = extract_building_polygons(pos, lbl)

    footprints = [f for f in feats if f["geometry"]["feature_type"] == "building_footprint"]
    rooflines = [f for f in feats if f["geometry"]["feature_type"] == "building_roofline"]
    assert len(footprints) == 1
    assert len(rooflines) == 1

    fp_z = np.mean([v[2] for v in footprints[0]["geometry"]["vertices"]])
    rf_z = np.mean([v[2] for v in rooflines[0]["geometry"]["vertices"]])
    assert abs(fp_z - 1.0) < 0.2
    assert abs(rf_z - 7.2) < 0.25
    assert footprints[0]["attributes"]["fit"]["rmse_xy_m"] < 0.15
    assert rooflines[0]["attributes"]["overhang_max_m"] >= 0.5

    class Wrap:
        def __init__(self, d, idx):
            self.id = f"b-{idx}"
            self.class_id = d["class_id"]
            self.annotation_type = d["annotation_type"]
            self.label = d["label"]
            self.geometry = d["geometry"]
            self.attributes = d["attributes"]
            self.confidence = d["confidence"]
            self.source = "ai"

    dxf_path = tmp_path / "bldg_layers.dxf"
    export_geometries_to_dxf(dxf_path, [Wrap(f, i) for i, f in enumerate(feats)], unit="m")
    doc = ezdxf.readfile(str(dxf_path))
    layers = {e.dxf.layer for e in doc.modelspace()}
    assert "V-BLDG-OTLN" in layers
    assert "V-BLDG-ROOF" in layers


def test_laz_streaming_local_import_and_aoi_crop(tmp_path: Path, monkeypatch):
    from app.core.config import settings
    from app.services.pointcloud_io import inspect_las_header

    monkeypatch.setattr(settings, "ALLOW_LOCAL_FILE_IMPORT", True)

    laz_file = tmp_path / "gx1_test.laz"
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.offsets = np.array([1000.0, 2000.0, 100.0], dtype=np.float64)
    header.scales = np.array([0.001, 0.001, 0.001], dtype=np.float64)

    n = 12000
    rng = np.random.default_rng(13)
    las = laspy.LasData(header)
    las.x = rng.uniform(950.0, 1050.0, n)
    las.y = rng.uniform(1950.0, 2050.0, n)
    las.z = rng.uniform(100.0, 112.0, n)
    las.intensity = np.full(n, 32000, dtype=np.uint16)
    las.red = np.full(n, 40000, dtype=np.uint16)
    las.green = np.full(n, 42000, dtype=np.uint16)
    las.blue = np.full(n, 44000, dtype=np.uint16)
    las.classification = np.full(n, 2, dtype=np.uint8)
    las.write(str(laz_file), laz_backend=laspy.LazBackend.Lazrs)

    info = inspect_las_header(laz_file)
    assert info["raw_point_count"] == n
    assert info["has_rgb"] is True

    with TestClient(app) as client:
        projs = client.get("/api/projects").json()
        proj_id = projs[0]["id"]

        ins = client.post("/api/pointclouds/inspect-local", json={"file_path": f'"{laz_file}"'})
        assert ins.status_code == 200
        assert ins.json()["raw_point_count"] == n

        imp = client.post(
            f"/api/projects/{proj_id}/pointclouds/import-local",
            json={
                "file_path": str(laz_file),
                "name": "Test GX1 LAZ",
                "source_unit": "m",
                "max_points": 50000,
            },
        )
        assert imp.status_code == 200
        pc = imp.json()
        assert pc["raw_point_count"] == n
        assert pc["point_count"] == n
        pc_id = pc["id"]

        # Verify AOI crop creates a smaller high-res tile in local [-15..15] XY
        crop = client.post(
            f"/api/pointclouds/{pc_id}/crop-aoi",
            json={"min_x": -15.0, "max_x": 15.0, "min_y": -15.0, "max_y": 15.0, "name": "AOI Slice"},
        )
        assert crop.status_code == 200
        cropped = crop.json()
        assert 200 < cropped["point_count"] < n

        # Clean up temporary PointCloud rows from workspace DB
        from app.core.database import SessionLocal
        from app.models.entities import PointCloud

        with SessionLocal() as db:
            for pid in (cropped["id"], pc_id):
                row = db.query(PointCloud).filter(PointCloud.id == pid).first()
                if row:
                    db.delete(row)
            db.commit()


def test_dtm_voxel_pca_treats_trees_as_vegetation():
    from app.ml.inference.engine import InferenceEngine

    rng = np.random.default_rng(7)
    # Arbitrary real-world UTM-like coordinate offset (tests coordinate-agnostic DTM)
    ox, oy, oz = 540200.0, 4180500.0, 125.0

    # Flat ground plane at z = oz (40x40 m)
    gx = rng.uniform(-20.0, 20.0, size=2500)
    gy = rng.uniform(-20.0, 20.0, size=2500)
    gz = rng.normal(0.0, 0.03, size=2500)
    ground_pos = np.column_stack([ox + gx, oy + gy, oz + gz]).astype(np.float32)
    ground_col = np.tile(np.array([[130, 120, 100]], dtype=np.uint8), (2500, 1))

    # Non-green volumetric tree crown (brown/orange autumn/branch points) 4-10 m above ground
    theta = rng.uniform(0, 2 * np.pi, size=1800)
    phi = rng.uniform(0, np.pi, size=1800)
    rad = rng.uniform(0.5, 4.5, size=1800)
    tx = rad * np.sin(phi) * np.cos(theta)
    ty = rad * np.sin(phi) * np.sin(theta)
    tz = 6.5 + rad * np.cos(phi) * 0.8
    tree_pos = np.column_stack([ox + tx, oy + ty, oz + tz]).astype(np.float32)
    tree_col = np.tile(np.array([[140, 110, 90]], dtype=np.uint8), (1800, 1))

    positions = np.vstack([ground_pos, tree_pos])
    colors = np.vstack([ground_col, tree_col])
    intensity = np.full(positions.shape[0], 0.4, dtype=np.float32)

    engine = InferenceEngine(runtime="baseline-geometric")
    res = engine.predict(positions, rgb=colors, intensity=intensity, run_vectorization=False)
    tree_labels = res["predictions"][2500:]
    veg_ratio = float(np.mean(tree_labels == 6))
    bldg_ratio = float(np.mean(tree_labels == 5))

    assert veg_ratio > 0.70, f"Expected scattered non-green tree points to be Vegetation (6), got {veg_ratio:.2%}"
    assert bldg_ratio < 0.15, f"Expected scattered tree crown NOT to become Building (5), got {bldg_ratio:.2%}"


def test_hf_url_parsing_and_class_mapping():
    from app.ml.inference.hf_loader import build_class_mapping, parse_hf_model_ref

    assert parse_hf_model_ref("https://huggingface.co/torch-pointcloud/kpfcnn.toronto3d.open3d?utm_source=chatgpt.com") == (
        "torch-pointcloud/kpfcnn.toronto3d.open3d",
        "kpfcnn.toronto3d.open3d",
    )
    assert parse_hf_model_ref("hf://torch-pointcloud/randlanet.toronto3d.open3d/tree/main") == (
        "torch-pointcloud/randlanet.toronto3d.open3d",
        "randlanet.toronto3d.open3d",
    )
    assert parse_hf_model_ref("kpfcnn.toronto3d.open3d") == (
        "torch-pointcloud/kpfcnn.toronto3d.open3d",
        "kpfcnn.toronto3d.open3d",
    )

    mapping = build_class_mapping(["Ground", "Road_markings", "Natural", "Building", "Utility_line", "Pole", "Car", "Fence"])
    assert mapping == {
        "Ground": 1,
        "Road_markings": 2,
        "Natural": 6,
        "Building": 5,
        "Utility_line": 8,
        "Pole": 7,
        "Car": 10,
        "Fence": 0,
    }


def test_hf_model_import_endpoint_and_catalog():
    with TestClient(app) as client:
        cat = client.get("/api/models/hf-catalog")
        assert cat.status_code == 200
        cat_json = cat.json()
        assert cat_json["installed"] is True
        assert any(m["model_name"] == "kpfcnn.toronto3d.open3d" for m in cat_json["models"])

        # Reject non-segmentation classification model
        bad = client.post(
            "/api/models/import-hf",
            json={"url_or_id": "torch-pointcloud/dgcnn.modelnet40-1024.an-tao", "activate": False},
        )
        assert bad.status_code == 400

        # Valid full Hugging Face URL with tracking query string
        r1 = client.post(
            "/api/models/import-hf",
            json={
                "url_or_id": "https://huggingface.co/torch-pointcloud/kpfcnn.toronto3d.open3d?utm_source=chatgpt.com",
                "activate": False,
            },
        )
        assert r1.status_code == 200
        m1 = r1.json()
        assert m1["config"]["source"] == "huggingface"
        assert m1["config"]["hf_repo_id"] == "torch-pointcloud/kpfcnn.toronto3d.open3d"

        # Idempotent re-import updates same DB row instead of duplicating
        r2 = client.post(
            "/api/models/import-hf",
            json={"url_or_id": "torch-pointcloud/kpfcnn.toronto3d.open3d", "activate": False},
        )
        assert r2.status_code == 200
        assert r2.json()["id"] == m1["id"]

        client.delete(f"/api/models/{m1['id']}")


def test_hf_kpfcnn_toronto3d_smoke_inference():
    from app.ml.inference.engine import InferenceEngine
    from app.ml.inference.hf_loader import inspect_hf_model

    cfg = inspect_hf_model("torch-pointcloud/kpfcnn.toronto3d.open3d")
    cfg["num_votes"] = 1.0
    cfg["refine_ground_surfaces"] = False

    rng = np.random.default_rng(11)
    # 2,000 ground points (12x12 m) + 1,000 building wall points (4x4 m vertical)
    gx = rng.uniform(-6.0, 6.0, size=2000)
    gy = rng.uniform(-6.0, 6.0, size=2000)
    gz = rng.normal(0.0, 0.02, size=2000)
    ground_pts = np.column_stack([gx, gy, gz])

    wx = rng.uniform(-2.0, 2.0, size=1000)
    wy = rng.normal(3.5, 0.03, size=1000)
    wz = rng.uniform(0.2, 4.5, size=1000)
    wall_pts = np.column_stack([wx, wy, wz])

    positions = np.vstack([ground_pts, wall_pts]).astype(np.float32)
    rgb = np.full((positions.shape[0], 3), 128, dtype=np.uint8)
    intensity = np.full(positions.shape[0], 0.4, dtype=np.float32)

    engine = InferenceEngine(hf_model_config=cfg)
    res = engine.predict(positions, rgb=rgb, intensity=intensity, run_vectorization=False)
    preds = res["predictions"]
    assert preds.shape == (positions.shape[0],)
    assert int(preds.min()) >= 0 and int(preds.max()) <= 10
    assert len(res["class_counts"]) >= 1


def test_curb_extractor_handles_90_degree_intersection_return():
    from app.ml.vectorization.curb_extractor import extract_curb_polylines

    rng = np.random.default_rng(21)
    # Realistic 3D roadway cross-section along a 90-degree curb return rotated by 32 deg:
    # 15m straight + 3m radius arc + 15m straight
    theta = np.deg2rad(32.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

    # Spine samples (u, v) and outward unit normals (nu, nv) pointing road -> sidewalk
    u1 = np.linspace(0.0, 15.0, 60)
    p1 = np.column_stack([u1, np.zeros_like(u1)])
    n1 = np.tile([0.0, -1.0], (u1.size, 1))

    ang = np.linspace(-np.pi * 0.5, 0.0, 22)
    pa = np.column_stack([15.0 + 3.0 * np.cos(ang), 3.0 + 3.0 * np.sin(ang)])
    na = np.column_stack([np.cos(ang), np.sin(ang)])

    v2 = np.linspace(3.0, 18.0, 60)
    p2 = np.column_stack([np.full_like(v2, 18.0), v2])
    n2 = np.tile([1.0, 0.0], (v2.size, 1))

    spine_uv = np.vstack([p1, pa, p2])
    normals_uv = np.vstack([n1, na, n2])

    # Build lateral cross-section profiles at each spine station
    t_road = np.linspace(-2.2, -0.45, 14)   # asphalt (dark intensity 0.03)
    t_gutter = np.linspace(-0.44, 0.0, 7)    # concrete gutter pan (bright intensity 0.08)
    t_curb = np.array([0.04, 0.12, 0.16])    # curb face + top (z=0.16)
    t_walk = np.linspace(0.22, 1.15, 7)      # concrete sidewalk/berm

    pts_list = []
    lbl_list = []
    int_list = []
    for base_uv, nrm_uv in zip(spine_uv, normals_uv):
        for t in t_road:
            pts_list.append(base_uv + t * nrm_uv + rng.normal(0.0, 0.015, size=2))
            z_val = 0.04 + 0.02 * abs(t + 0.45) + rng.normal(0.0, 0.006)
            pts_list[-1] = np.append(pts_list[-1], z_val)
            lbl_list.append(2)
            int_list.append(0.03)
        for t in t_gutter:
            pts_list.append(base_uv + t * nrm_uv + rng.normal(0.0, 0.01, size=2))
            z_val = 0.04 * (abs(t) / 0.45) + rng.normal(0.0, 0.005)
            pts_list[-1] = np.append(pts_list[-1], z_val)
            lbl_list.append(2)
            int_list.append(0.08)
        for t in t_curb:
            pts_list.append(base_uv + t * nrm_uv + rng.normal(0.0, 0.01, size=2))
            pts_list[-1] = np.append(pts_list[-1], 0.16 + rng.normal(0.0, 0.006))
            lbl_list.append(3)
            int_list.append(0.07)
        for t in t_walk:
            pts_list.append(base_uv + t * nrm_uv + rng.normal(0.0, 0.015, size=2))
            pts_list[-1] = np.append(pts_list[-1], 0.165 + rng.normal(0.0, 0.008))
            lbl_list.append(4)
            int_list.append(0.07)

    raw_pts = np.array(pts_list, dtype=np.float64)
    raw_pts[:, :2] = raw_pts[:, :2] @ rot.T
    pos = raw_pts.astype(np.float32)
    lbl = np.array(lbl_list, dtype=np.uint8)
    inten = np.array(int_list, dtype=np.float32)

    feats = extract_curb_polylines(pos, lbl, intensity=inten)
    assert not any(f["geometry"]["feature_type"] == "curb_top" for f in feats)

    eps = [f for f in feats if f["geometry"]["feature_type"] == "edge_of_pavement"]
    fls = [f for f in feats if f["geometry"]["feature_type"] == "curb_flowline"]
    bcs = [f for f in feats if f["geometry"]["feature_type"] == "back_of_curb"]
    assert len(eps) == 1 and len(fls) == 1 and len(bcs) == 1

    ep_v = np.array(eps[0]["geometry"]["vertices"])
    fl_v = np.array(fls[0]["geometry"]["vertices"])
    bc_v = np.array(bcs[0]["geometry"]["vertices"])

    assert 25.0 <= fls[0]["attributes"]["length_m"] <= 38.0
    assert fls[0]["attributes"]["fit"]["rmse_xy_m"] < 0.20
    # Verify proper elevation hierarchy: BC > EP >= FL - 0.02
    assert float(bc_v[:, 2].mean()) > float(ep_v[:, 2].mean()) >= float(fl_v[:, 2].mean()) - 0.02
    # Verify lateral separation (EP, FL, BC are distinct polylines, not stacked on identical XY)
    assert np.linalg.norm(ep_v[0, :2] - fl_v[0, :2]) >= 0.20
    assert np.linalg.norm(bc_v[0, :2] - fl_v[0, :2]) >= 0.10


def test_building_extractor_partial_l_facade_no_triangle():
    from app.ml.vectorization.building_extractor import extract_building_polygons

    rng = np.random.default_rng(42)
    theta = np.deg2rad(28.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

    # Only 2 street-facing walls of a corner building (no back walls -> mobile LiDAR L-shape)
    u1 = rng.uniform(0.0, 18.0, 350)
    v1 = rng.normal(0.0, 0.04, 350)
    u2 = rng.normal(0.0, 0.04, 300)
    v2 = rng.uniform(0.0, 14.0, 300)
    uv = np.vstack([np.column_stack([u1, v1]), np.column_stack([u2, v2])])
    xy = uv @ rot.T
    z = rng.uniform(0.5, 6.5, size=xy.shape[0])

    # Adjacent ground around z = 0.2
    gx = rng.uniform(-10.0, 25.0, 300)
    gy = rng.uniform(-10.0, 25.0, 300)
    gz = np.full(300, 0.2)

    pos = np.vstack([np.column_stack([xy, z]), np.column_stack([gx, gy, gz])]).astype(np.float32)
    lbl = np.concatenate([np.full(xy.shape[0], 5, dtype=np.uint8), np.ones(300, dtype=np.uint8)])

    feats = extract_building_polygons(pos, lbl)
    assert len(feats) == 1
    feat = feats[0]
    assert feat["annotation_type"] == "polyline"
    assert feat["geometry"]["feature_type"] == "building_facade"
    verts = np.array(feat["geometry"]["vertices"])
    assert len(verts) == 3

    # Verify the corner angle is ~90 degrees
    v_a = verts[0, :2] - verts[1, :2]
    v_b = verts[2, :2] - verts[1, :2]
    cos_ang = abs(float(np.dot(v_a, v_b) / (np.linalg.norm(v_a) * np.linalg.norm(v_b))))
    assert cos_ang < 0.08
    assert feat["attributes"]["fit"]["rmse_xy_m"] < 0.15


def test_survey_tin_and_open3d_mesh_endpoints():
    import struct

    with TestClient(app) as client:
        projs = client.get("/api/projects").json()
        assert len(projs) >= 1
        pcs = client.get(f"/api/projects/{projs[0]['id']}/pointclouds").json()
        pc = next((c for c in pcs if "Oakridge" in c["name"]), pcs[-1])
        pc_id = pc["id"]

        # 1. Fast 2.5D Survey TIN Mesh
        r_tin = client.post(
            f"/api/pointclouds/{pc_id}/mesh",
            json={"mode": "tin_25d", "resolution_m": 0.35, "surface_only": True, "annotator_id": "ai"},
        )
        assert r_tin.status_code == 200
        magic, ver, v_cnt, i_cnt, flags, _ = struct.unpack("<6I", r_tin.content[:24])
        assert magic == 0x534D4553 and ver == 1
        assert v_cnt > 100 and i_cnt >= 300 and i_cnt % 3 == 0
        assert (flags & 4) == 0
        expected_len = 24 + v_cnt * (12 + 12 + 3) + i_cnt * 4
        assert len(r_tin.content) == expected_len

        # 2. Crop Region Open3D Screened Poisson 3D Mesh
        bmin = pc["bounds_min"]
        bmax = pc["bounds_max"]
        cx = (bmin[0] + bmax[0]) * 0.5
        cy = (bmin[1] + bmax[1]) * 0.5
        r_3d = client.post(
            f"/api/pointclouds/{pc_id}/mesh",
            json={
                "mode": "open3d_3d",
                "exclude_vegetation": True,
                "poisson_depth": 7,
                "max_triangles": 50000,
                "annotator_id": "ai",
                "bounds_min": [cx - 12.0, cy - 10.0, bmin[2] - 1.0],
                "bounds_max": [cx + 12.0, cy + 10.0, bmax[2] + 1.0],
            },
        )
        assert r_3d.status_code == 200
        magic3, ver3, v3, i3, flags3, _ = struct.unpack("<6I", r_3d.content[:24])
        assert magic3 == 0x534D4553 and ver3 == 1
        assert v3 > 50 and i3 >= 150 and i3 % 3 == 0
        assert (flags3 & 4) == 4
        assert len(r_3d.content) == 24 + v3 * (12 + 12 + 3) + i3 * 4

        # Repeat TIN call verifies in-memory LRU mesh cache hit
        r_tin_cached = client.post(
            f"/api/pointclouds/{pc_id}/mesh",
            json={"mode": "tin_25d", "resolution_m": 0.35, "surface_only": True, "annotator_id": "ai"},
        )
        assert r_tin_cached.status_code == 200
        assert r_tin_cached.headers.get("X-Mesh-Cached") == "1"


def test_revectorize_endpoint_fast():
    with TestClient(app) as client:
        projs = client.get("/api/projects").json()
        assert len(projs) >= 1
        pcs = client.get(f"/api/projects/{projs[0]['id']}/pointclouds").json()
        pc = next((c for c in pcs if "Oakridge" in c["name"]), pcs[0])
        pc_id = pc["id"]

        res = client.post(f"/api/inference/pointcloud/{pc_id}/vectorize")
        assert res.status_code == 200
        data = res.json()
        assert data["point_cloud_id"] == pc_id
        assert data["elapsed_ms"] < 5000.0
        assert data["feature_count"] == len(data["annotations"])
        assert data["feature_count"] > 0
        assert isinstance(data["counts"], dict)
        assert sum(data["counts"].values()) == data["feature_count"]


def test_dataset_creation_with_label_source():
    with TestClient(app) as client:
        projs = client.get("/api/projects").json()
        pcs = client.get(f"/api/projects/{projs[0]['id']}/pointclouds").json()
        pc = next((c for c in pcs if "Oakridge" in c["name"]), pcs[0])

        sums = client.get("/api/datasets/pointcloud-label-summary")
        assert sums.status_code == 200
        items = sums.json()
        assert any(row["point_cloud_id"] == pc["id"] for row in items)

        res = client.post(
            "/api/datasets",
            json={
                "name": "Test Custom Surveyor Split",
                "description": "Unit test label_source resolution",
                "point_cloud_ids": [pc["id"]],
                "train_ratio": 0.7,
                "val_ratio": 0.15,
                "test_ratio": 0.15,
                "label_source": "lead-surveyor",
            },
        )
        assert res.status_code == 200
        ds = res.json()
        assert ds["total_points"] == pc["point_count"]
        assert ds["source_type"] == "custom:lead-surveyor"
        assert sum(ds["class_distribution"].values()) == pc["point_count"]
        client.delete(f"/api/datasets/{ds['id']}")


def test_transfer_learning_and_custom_augmentation(tmp_path: Path):
    from app.ml.datasets.pointcloud_dataset import LabeledPointCloudDataset, PointCloudSample
    from app.ml.training.trainer import PointCloudTrainer, TrainingConfig
    from app.services.synthetic_lidar import generate_civil_corridor

    scan = generate_civil_corridor(num_points=6000, seed=19)
    sample = PointCloudSample(
        positions=scan["positions"],
        rgb=scan["rgb"],
        intensity=scan["intensity"],
        labels=scan["labels"],
    )

    aug_cfg = {
        "enabled": True,
        "rotate_z": True,
        "rot_deg": 90.0,
        "scale_range": 0.15,
        "flip_xy": True,
        "jitter_sigma": 0.025,
        "point_dropout": 0.25,
        "color_jitter": 0.20,
        "intensity_jitter": 0.15,
        "z_shift_sigma": 0.08,
    }
    ds = LabeledPointCloudDataset(
        [sample], num_points=512, samples_per_epoch=4, augment=True, aug_config=aug_cfg, seed=7
    )
    xyz, feats, lbl = ds[0]
    assert xyz.shape == (512, 3)
    assert feats.shape == (512, 7)
    assert lbl.shape == (512,)

    base_ckpt = tmp_path / "base_voxel.pt"
    base_trainer = PointCloudTrainer(
        TrainingConfig(
            architecture="voxel_unet",
            epochs=1,
            batch_size=2,
            num_points=512,
            train_samples_per_epoch=4,
            val_samples_per_epoch=2,
            augmentation=True,
            aug_config=aug_cfg,
        ),
        base_ckpt,
    )
    base_trainer.fit([sample])
    assert base_ckpt.exists()

    tl_logs: list[str] = []
    tl_ckpt = tmp_path / "finetuned_voxel.pt"
    tl_trainer = PointCloudTrainer(
        TrainingConfig(
            architecture="voxel_unet",
            epochs=2,
            batch_size=2,
            num_points=512,
            train_samples_per_epoch=4,
            val_samples_per_epoch=2,
            augmentation=True,
            aug_config=aug_cfg,
            base_checkpoint_path=str(base_ckpt),
            freeze_backbone=False,
            freeze_epochs=1,
            backbone_lr_mult=0.2,
        ),
        tl_ckpt,
        on_log=tl_logs.append,
    )
    metrics = tl_trainer.fit([sample])
    assert tl_ckpt.exists()
    assert len(metrics["epoch_history"]) == 2
    assert any("Transfer learning: loaded" in msg for msg in tl_logs)
    assert any("Unfroze backbone layers at epoch 2" in msg for msg in tl_logs)


def test_unsupervised_clustering_sensitivity_endpoint():
    import json
    import struct

    with TestClient(app) as client:
        projs = client.get("/api/projects").json()
        pcs = client.get(f"/api/projects/{projs[0]['id']}/pointclouds").json()
        pc = next((c for c in pcs if "Oakridge" in c["name"]), pcs[0])
        pc_id = pc["id"]

        r_coarse = client.post(
            f"/api/pointclouds/{pc_id}/cluster",
            json={"algorithm": "dbscan", "sensitivity": 0.2, "exclude_ground": True, "min_cluster_size": 15},
        )
        assert r_coarse.status_code == 200
        magic, ver, n_pts, jlen = struct.unpack("<4I", r_coarse.content[:16])
        assert magic == 0x53434C55 and ver == 1 and n_pts == pc["point_count"]
        meta_coarse = json.loads(r_coarse.content[16 : 16 + jlen].decode("utf-8"))
        c_arr = np.frombuffer(r_coarse.content[16 + jlen :], dtype="<u2")
        assert c_arr.shape == (pc["point_count"],)
        assert meta_coarse["cluster_count"] > 0

        r_fine = client.post(
            f"/api/pointclouds/{pc_id}/cluster",
            json={"algorithm": "dbscan", "sensitivity": 0.85, "exclude_ground": True, "min_cluster_size": 15},
        )
        assert r_fine.status_code == 200
        jlen_f = struct.unpack("<4I", r_fine.content[:16])[3]
        meta_fine = json.loads(r_fine.content[16 : 16 + jlen_f].decode("utf-8"))
        assert meta_fine["eps_m"] < meta_coarse["eps_m"]

        r_km = client.post(
            f"/api/pointclouds/{pc_id}/cluster",
            json={"algorithm": "kmeans", "sensitivity": 0.4, "exclude_ground": False},
        )
        assert r_km.status_code == 200
        jlen_k = struct.unpack("<4I", r_km.content[:16])[3]
        meta_km = json.loads(r_km.content[16 : 16 + jlen_k].decode("utf-8"))
        assert meta_km["algorithm"] == "kmeans"
        assert meta_km["cluster_count"] == meta_km["k_clusters"]


def test_system_info_and_wandb_settings_endpoints():
    with TestClient(app) as client:
        info_res = client.get("/api/info")
        assert info_res.status_code == 200
        info = info_res.json()
        assert info["app_version"] == "1.3.0"
        assert "git" in info and "commit" in info["git"]
        assert "hardware" in info and "python_version" in info["hardware"]
        assert "packages" in info and info["packages"]["wandb"] is not None
        assert info["wandb"]["installed"] is True

        health_res = client.get("/api/health")
        assert health_res.status_code == 200
        assert health_res.json()["app_version"] == "1.3.0"

        orig = client.get("/api/settings/wandb").json()
        try:
            upd = client.put(
                "/api/settings/wandb",
                json={"project": "survai-test-proj", "entity": "test-team", "mode": "offline", "api_key": "wandb_v1_secret9876"},
            )
            assert upd.status_code == 200
            st = upd.json()
            assert st["project"] == "survai-test-proj"
            assert st["entity"] == "test-team"
            assert st["mode"] == "offline"
            assert st["has_api_key"] is True
            assert st["api_key_masked"].endswith("9876")
            assert "secret" not in st["api_key_masked"]
        finally:
            client.put(
                "/api/settings/wandb",
                json={
                    "clear_api_key": True,
                    "project": orig.get("project") or "survai-lidar",
                    "entity": orig.get("entity") or "",
                    "mode": orig.get("mode") or "online",
                },
            )


def test_wandb_offline_experiment_tracking():
    from pathlib import Path
    from app.services.wandb_tracker import WandbRunLogger

    logs: list[str] = []
    logger = WandbRunLogger(
        project="survai-unit-test",
        run_name="offline-smoke",
        tags=["pytest", "offline"],
        mode="offline",
        config={"architecture": "voxel_unet", "epochs": 1},
        on_log=logs.append,
    )
    assert logger.effective_mode == "offline"
    assert logger.run_id is not None
    logger.log_epoch(
        {
            "epoch": 1,
            "train_loss": 0.42,
            "val_loss": 0.38,
            "val_acc": 0.89,
            "val_miou": 0.71,
            "lr": 0.002,
            "duration_sec": 0.5,
            "per_class_iou": {"Road Surface": 0.91, "Curb": 0.64},
        }
    )
    logger.log_summary({"best/miou": 0.71})
    run_dir = logger.run_dir
    logger.finish()
    assert run_dir is not None and Path(run_dir).exists()


def test_fullres_binary_roi_endpoint(tmp_path: Path, monkeypatch):
    import struct
    from app.core.config import settings

    monkeypatch.setattr(settings, "ALLOW_LOCAL_FILE_IMPORT", True)

    laz_file = tmp_path / "dense_crack_scan.laz"
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.offsets = np.array([1000.0, 2000.0, 100.0], dtype=np.float64)
    header.scales = np.array([0.001, 0.001, 0.001], dtype=np.float64)

    n = 12000
    rng = np.random.default_rng(77)
    las = laspy.LasData(header)
    # Sorted along X to exercise binary-search chunk seeking
    xs = np.sort(rng.uniform(980.0, 1020.0, n))
    las.x = xs
    las.y = rng.uniform(1980.0, 2020.0, n)
    las.z = rng.uniform(100.0, 106.0, n)
    las.intensity = np.full(n, 30000, dtype=np.uint16)
    las.red = np.full(n, 45000, dtype=np.uint16)
    las.green = np.full(n, 45000, dtype=np.uint16)
    las.blue = np.full(n, 45000, dtype=np.uint16)
    las.classification = np.full(n, 2, dtype=np.uint8)
    las.write(str(laz_file), laz_backend=laspy.LazBackend.Lazrs)

    with TestClient(app) as client:
        projs = client.get("/api/projects").json()
        proj_id = projs[0]["id"]
        imp = client.post(
            f"/api/projects/{proj_id}/pointclouds/import-local",
            json={
                "file_path": str(laz_file),
                "name": "Test ROI Decimated",
                "source_unit": "m",
                "max_points": 50000,
            },
        )
        assert imp.status_code == 200
        pc = imp.json()
        pc_id = pc["id"]

        # Query a [-5..5, -5..5, -2..8] local Limit Box at full native density
        r_roi = client.post(
            f"/api/pointclouds/{pc_id}/binary-roi",
            json={"bounds_min": [-5.0, -5.0, -2.0], "bounds_max": [5.0, 5.0, 8.0], "max_points": 200000},
        )
        assert r_roi.status_code == 200
        assert r_roi.headers.get("X-Detail-Full-Density") == "1"
        magic, ver, cnt, _, _, _ = struct.unpack("<IIIIff", r_roi.content[:24])
        assert magic == 0x53555256 and ver == 1
        assert 200 < cnt < n
        pos = np.frombuffer(r_roi.content[24 : 24 + cnt * 12], dtype="<f4").reshape(cnt, 3)
        assert pos[:, 0].min() >= -5.01 and pos[:, 0].max() <= 5.01
        assert pos[:, 1].min() >= -5.01 and pos[:, 1].max() <= 5.01

        from app.core.database import SessionLocal
        from app.models.entities import PointCloud

        with SessionLocal() as db:
            row = db.query(PointCloud).filter(PointCloud.id == pc_id).first()
            if row:
                db.delete(row)
            db.commit()


def test_interpolate_roi_superres_and_methods(tmp_path: Path, monkeypatch):
    import struct
    from app.core.config import settings

    monkeypatch.setattr(settings, "ALLOW_LOCAL_FILE_IMPORT", True)

    laz_file = tmp_path / "crack_patch_superres.laz"
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.offsets = np.array([500.0, 500.0, 20.0], dtype=np.float64)
    header.scales = np.array([0.001, 0.001, 0.001], dtype=np.float64)

    # Create a 4m x 4m pavement grid (~0.08m spacing) with a crisp 3cm crack trough at x in [500.0, 500.08]
    gx, gy = np.meshgrid(np.linspace(498.0, 502.0, 50), np.linspace(498.0, 502.0, 50))
    xs = gx.ravel()
    ys = gy.ravel()
    zs = np.full_like(xs, 20.0) + 0.015 * (xs - 500.0)
    crack_mask = (xs >= 500.0) & (xs <= 500.09)
    zs[crack_mask] -= 0.03

    n = int(xs.shape[0])
    las = laspy.LasData(header)
    las.x = xs
    las.y = ys
    las.z = zs
    las.intensity = np.where(crack_mask, 12000, 42000).astype(np.uint16)
    las.red = np.where(crack_mask, 15000, 46000).astype(np.uint16)
    las.green = np.where(crack_mask, 15000, 46000).astype(np.uint16)
    las.blue = np.where(crack_mask, 16000, 48000).astype(np.uint16)
    las.classification = np.full(n, 2, dtype=np.uint8)
    las.write(str(laz_file), laz_backend=laspy.LazBackend.Lazrs)

    with TestClient(app) as client:
        projs = client.get("/api/projects").json()
        proj_id = projs[0]["id"]
        imp = client.post(
            f"/api/projects/{proj_id}/pointclouds/import-local",
            json={
                "file_path": str(laz_file),
                "name": "Crack SuperRes Patch",
                "source_unit": "m",
                "max_points": 50000,
            },
        )
        assert imp.status_code == 200
        pc_id = imp.json()["id"]

        # Extract binary offsets: pos (N*12), rgb (N*3), intensity (N*4), cls (N*1), conf (N*4)
        def _parse_conf(content: bytes):
            magic, ver, cnt, _, _, _ = struct.unpack("<IIIIff", content[:24])
            assert magic == 0x53555256 and ver == 1
            off_conf = 24 + cnt * 12 + cnt * 3 + cnt * 4 + cnt
            conf = np.frombuffer(content[off_conf : off_conf + cnt * 4], dtype="<f4")
            return cnt, conf

        r_sr = client.post(
            f"/api/pointclouds/{pc_id}/interpolate-roi",
            json={
                "bounds_min": [-2.5, -2.5, -2.0],
                "bounds_max": [2.5, 2.5, 2.0],
                "method": "superres",
                "factor": 4,
                "max_gap_m": 0.5,
                "edge_preserve": 0.8,
            },
        )
        assert r_sr.status_code == 200
        assert r_sr.headers.get("X-Interp-Method") == "superres"
        orig_cnt = int(r_sr.headers["X-Interp-Original-Count"])
        synth_cnt = int(r_sr.headers["X-Interp-Synthesized-Count"])
        total_cnt = int(r_sr.headers["X-Interp-Total-Count"])
        sp_before = float(r_sr.headers["X-Interp-Spacing-Before-Mm"])
        sp_after = float(r_sr.headers["X-Interp-Spacing-After-Mm"])
        assert orig_cnt > 100 and synth_cnt > 0
        assert total_cnt == orig_cnt + synth_cnt
        assert sp_after <= sp_before

        cnt, conf = _parse_conf(r_sr.content)
        assert cnt == total_cnt
        assert np.allclose(conf[:orig_cnt], 1.0)
        assert float(conf[orig_cnt:].min()) > 0.20
        assert float(conf[orig_cnt:].max()) < 0.99

        for meth in ("mls", "barycentric", "idw"):
            r_m = client.post(
                f"/api/pointclouds/{pc_id}/interpolate-roi",
                json={
                    "bounds_min": [-2.5, -2.5, -2.0],
                    "bounds_max": [2.5, 2.5, 2.0],
                    "method": meth,
                    "factor": 4,
                    "max_gap_m": 0.5,
                },
            )
            assert r_m.status_code == 200
            assert r_m.headers.get("X-Interp-Method") == meth
            assert int(r_m.headers["X-Interp-Synthesized-Count"]) > 0
            mc, _ = _parse_conf(r_m.content)
            assert mc > orig_cnt

        r_bad = client.post(
            f"/api/pointclouds/{pc_id}/interpolate-roi",
            json={
                "bounds_min": [-2.5, -2.5, -2.0],
                "bounds_max": [2.5, 2.5, 2.0],
                "method": "invalid_method",
            },
        )
        assert r_bad.status_code == 400

        from app.core.database import SessionLocal
        from app.models.entities import PointCloud

        with SessionLocal() as db:
            row = db.query(PointCloud).filter(PointCloud.id == pc_id).first()
            if row:
                db.delete(row)
            db.commit()


def test_magic_apply_erase_and_ground_infill():
    import struct

    with TestClient(app) as client:
        projs = client.get("/api/projects").json()
        proj_id = projs[0]["id"]
        gen = client.post(
            f"/api/projects/{proj_id}/pointclouds/generate-sample",
            json={"name": "Magic Erase Test Tile", "num_points": 10000, "seed": 99},
        )
        assert gen.status_code == 200
        pc = gen.json()
        pc_id = pc["id"]
        orig_cnt = int(pc["point_count"])

        # Paint a few points first so a PointLabelLayer exists and gets synchronized
        lbl_res = client.put(
            f"/api/pointclouds/{pc_id}/labels/delta",
            json={"annotator_id": "lead-surveyor", "indices": [0, 1, 100, 101], "labels": [3, 3, 2, 2]},
        )
        assert lbl_res.status_code == 200

        erase_indices = list(range(10, 60))  # 50 points erased
        infill_pos = [[float(i) * 0.1, float(i) * 0.1, 0.5] for i in range(20)]
        infill_rgb = [[110, 115, 120] for _ in range(20)]
        infill_int = [0.42 for _ in range(20)]
        infill_lbl = [2 for _ in range(20)]

        res = client.post(
            f"/api/pointclouds/{pc_id}/magic-apply",
            json={
                "erase_indices": erase_indices,
                "infill_positions": infill_pos,
                "infill_rgb": infill_rgb,
                "infill_intensity": infill_int,
                "infill_labels": infill_lbl,
            },
        )
        assert res.status_code == 200
        updated = res.json()
        expected_cnt = orig_cnt - 50 + 20
        assert updated["point_count"] == expected_cnt

        bin_res = client.get(f"/api/pointclouds/{pc_id}/binary?annotator_id=lead-surveyor")
        assert bin_res.status_code == 200
        magic, ver, cnt, _, _, _ = struct.unpack("<IIIIff", bin_res.content[:24])
        assert magic == 0x53555256 and ver == 1
        assert cnt == expected_cnt

        from app.core.database import SessionLocal
        from app.models.entities import PointCloud, PointLabelLayer
        from app.services.pointcloud_io import load_label_array

        with SessionLocal() as db:
            layers = db.query(PointLabelLayer).filter(PointLabelLayer.point_cloud_id == pc_id).all()
            assert len(layers) >= 1
            for lyr in layers:
                arr = load_label_array(Path(lyr.labels_path), expected_cnt)
                assert int(arr.shape[0]) == expected_cnt
                assert np.all(arr[-20:] == 2)
            row = db.query(PointCloud).filter(PointCloud.id == pc_id).first()
            if row:
                db.delete(row)
            db.commit()


def test_custom_classes_crud_and_labeling():
    import struct

    with TestClient(app) as client:
        r_list = client.get("/api/classes")
        assert r_list.status_code == 200
        builtin = r_list.json()
        assert len(builtin) >= 11

        r_create = client.post(
            "/api/classes",
            json={"name": "Crosswalk Stripe", "hex_color": "#38bdf8"},
        )
        assert r_create.status_code == 200
        created = r_create.json()
        custom_id = created["id"]
        assert 11 <= custom_id < 32
        assert created["is_custom"] is True
        assert created["cad_layer"].startswith("V-CUST-")

        projs = client.get("/api/projects").json()
        proj_id = projs[0]["id"]
        gen = client.post(
            f"/api/projects/{proj_id}/pointclouds/generate-sample",
            json={"name": "Custom Class Tile", "num_points": 10000, "seed": 123},
        )
        assert gen.status_code == 200
        pc_id = gen.json()["id"]

        r_lbl = client.put(
            f"/api/pointclouds/{pc_id}/labels/delta",
            json={
                "annotator_id": "lead-surveyor",
                "indices": [0, 1, 2, 3, 4],
                "labels": [custom_id] * 5,
            },
        )
        assert r_lbl.status_code == 200

        bin_res = client.get(f"/api/pointclouds/{pc_id}/binary?annotator_id=lead-surveyor")
        assert bin_res.status_code == 200
        _, _, cnt, _, _, _ = struct.unpack("<IIIIff", bin_res.content[:24])
        off_cls = 24 + cnt * 12 + cnt * 3 + cnt * 4
        cls_arr = np.frombuffer(bin_res.content[off_cls : off_cls + cnt], dtype=np.uint8)
        assert np.all(cls_arr[:5] == custom_id)

        # Cannot delete built-in ASPRS class
        r_del_bad = client.delete("/api/classes/3")
        assert r_del_bad.status_code == 400

        # Delete custom class
        r_del = client.delete(f"/api/classes/{custom_id}")
        assert r_del.status_code == 200

        from app.core.database import SessionLocal
        from app.models.entities import PointCloud

        with SessionLocal() as db:
            row = db.query(PointCloud).filter(PointCloud.id == pc_id).first()
            if row:
                db.delete(row)
            db.commit()


def test_paint_markings_extraction():
    from app.ml.vectorization.paint_extractor import extract_paint_markings

    rng = np.random.default_rng(7)
    # Dense 26m x 14m flat asphalt sheet
    xs = np.linspace(-13.0, 13.0, 260)
    ys = np.linspace(-7.0, 7.0, 140)
    gx, gy = np.meshgrid(xs, ys)
    x = gx.ravel()
    y = gy.ravel()
    z = rng.normal(0.0, 0.004, size=x.shape)
    xyz = np.column_stack([x, y, z]).astype(np.float32)
    rgb = np.full((len(xyz), 3), 65.0, dtype=np.float32)
    inten = np.full(len(xyz), 10.0, dtype=np.float32)

    # 1) Continuous yellow centerline along y = 0.0 (x in [-11, -1])
    y_m = (np.abs(y) <= 0.09) & (x >= -11.0) & (x <= -1.0)
    rgb[y_m] = [235.0, 200.0, 40.0]
    inten[y_m] = 65.0

    # 2) Dashed white lane stripe along y = +3.2 (two 3m dashes)
    w_m = (np.abs(y - 3.2) <= 0.09) & (((x >= -11.0) & (x <= -8.0)) | ((x >= -5.5) & (x <= -2.5)))
    rgb[w_m] = [238.0, 240.0, 244.0]
    inten[w_m] = 85.0

    # 3) Stop bar across right lane (x = 0.0, y in [-4.5, -0.5], 0.45m wide)
    sb_m = (np.abs(x - 0.0) <= 0.22) & (y >= -4.5) & (y <= -0.5)
    rgb[sb_m] = [238.0, 240.0, 244.0]
    inten[sb_m] = 85.0

    # 4) Four crosswalk zebra bars (x in [2.2..4.4], y centered at -4.5, -2.9, -1.3, +0.3, 0.48m wide)
    for cy in (-4.5, -2.9, -1.3, 0.3):
        cw_m = (x >= 2.2) & (x <= 4.4) & (np.abs(y - cy) <= 0.24)
        rgb[cw_m] = [242.0, 244.0, 248.0]
        inten[cw_m] = 90.0

    feats = extract_paint_markings(xyz, rgb=rgb, intensity=inten)
    ftypes = [f["geometry"]["feature_type"] for f in feats]
    assert "paint_yellow_line" in ftypes
    assert "paint_white_line" in ftypes
    assert "crosswalk" in ftypes
    assert ftypes.count("crosswalk") >= 3
    assert "stop_bar" in ftypes


def test_corridor_asset_extraction_and_dxf(tmp_path: Path):
    from types import SimpleNamespace
    from app.ml.vectorization.asset_extractor import extract_corridor_assets
    from app.services.dxf_exporter import export_geometries_to_dxf

    rng = np.random.default_rng(19)
    # 24m x 24m flat asphalt road ground
    gx, gy = np.meshgrid(np.linspace(-12.0, 12.0, 120), np.linspace(-12.0, 12.0, 120))
    pts = [np.column_stack([gx.ravel(), gy.ravel(), rng.normal(0.0, 0.005, size=gx.size)])]
    rgbs = [np.full((gx.size, 3), 75.0)]
    ints = [np.full(gx.size, 10.0)]

    def add_cylinder(cx, cy, z0, z1, rad, rgb_val, int_val, n=260):
        zz = np.linspace(z0, z1, n)
        ang = rng.uniform(0, 2 * np.pi, size=n)
        rr = rng.uniform(0, rad, size=n)
        pts.append(np.column_stack([cx + rr * np.cos(ang), cy + rr * np.sin(ang), zz]))
        rgbs.append(np.tile(rgb_val, (n, 1)))
        ints.append(np.full(n, int_val))

    # 1) Cobra-head Streetlight at (-6, 5), 6.2m tall + 1.8m cantilever arm along +X
    add_cylinder(-6.0, 5.0, 0.0, 6.2, 0.14, [150.0, 150.0, 155.0], 25.0)
    arm_s = np.linspace(0.2, 1.8, 80)
    pts.append(np.column_stack([-6.0 + arm_s, np.full_like(arm_s, 5.0), np.full_like(arm_s, 6.1)]))
    rgbs.append(np.tile([180.0, 180.0, 180.0], (len(arm_s), 1)))
    ints.append(np.full(len(arm_s), 30.0))

    # 2) Traffic Signal at (6, 5), 6.8m tall + 4.0m mast arm along -X
    add_cylinder(6.0, 5.0, 0.0, 6.8, 0.20, [140.0, 140.0, 145.0], 25.0, n=320)
    sig_s = np.linspace(0.2, 4.0, 160)
    pts.append(np.column_stack([6.0 - sig_s, np.full_like(sig_s, 5.0), np.full_like(sig_s, 6.0)]))
    rgbs.append(np.tile([160.0, 160.0, 160.0], (len(sig_s), 1)))
    ints.append(np.full(len(sig_s), 28.0))

    # 3) Pedestrian Lamppost at (-6, -5), 3.4m tall slim shaft
    add_cylinder(-6.0, -5.0, 0.0, 3.4, 0.11, [120.0, 120.0, 125.0], 22.0)

    # 4) Retroreflective Traffic Sign at (6, -5), 2.5m tall with bright top reflector
    add_cylinder(6.0, -5.0, 0.0, 2.5, 0.07, [160.0, 160.0, 160.0], 20.0)
    pts.append(np.column_stack([np.full(60, 6.0), np.linspace(-5.3, -4.7, 60), rng.uniform(1.8, 2.45, 60)]))
    rgbs.append(np.tile([240.0, 240.0, 240.0], (60, 1)))
    ints.append(np.full(60, 230.0))

    # 5) Red Fire Hydrant at (0, 6), 0.85m tall
    add_cylinder(0.0, 6.0, 0.0, 0.85, 0.17, [220.0, 40.0, 35.0], 30.0, n=120)

    # 6) Bright Circular Manhole at (0, -2), radius 0.38m on flat asphalt
    xyz_all = np.vstack(pts).astype(np.float32)
    rgb_all = np.vstack(rgbs).astype(np.float32)
    int_all = np.concatenate(ints).astype(np.float32)
    mh = np.hypot(xyz_all[:, 0], xyz_all[:, 1] + 2.0) <= 0.38
    int_all[mh & (xyz_all[:, 2] < 0.05)] = 190.0

    # 7) Decoy large flat building wall along x=10.5 (6m long, 4m tall) -> must NOT emit poles!
    wy, wz = np.meshgrid(np.linspace(-6.0, 6.0, 48), np.linspace(0.2, 4.0, 30))
    wall_pts = np.column_stack([np.full(wy.size, 10.5), wy.ravel(), wz.ravel()]).astype(np.float32)
    xyz_all = np.vstack([xyz_all, wall_pts])
    rgb_all = np.vstack([rgb_all, np.tile([140.0, 130.0, 120.0], (wall_pts.shape[0], 1))])
    int_all = np.concatenate([int_all, np.full(wall_pts.shape[0], 18.0)])

    assets = extract_corridor_assets(xyz_all, rgb=rgb_all, intensity=int_all)
    ftypes = {f["geometry"]["feature_type"] for f in assets}
    assert "streetlight" in ftypes
    assert "traffic_signal" in ftypes
    assert "lamppost" in ftypes
    assert "traffic_sign" in ftypes
    assert "fire_hydrant" in ftypes
    assert "manhole" in ftypes
    # Ensure wall at x=10.5 produced zero poles
    for f in assets:
        v0 = (f["geometry"].get("vertices") or [[0, 0, 0]])[0]
        assert abs(v0[0] - 10.5) > 1.0

    # Export all extracted assets to DXF in intl_ft ($INSUNITS=2) and check NCS layers + blocks
    dxf_path = tmp_path / "assets_intl_ft.dxf"
    objs = [
        SimpleNamespace(
            class_id=a["class_id"],
            geometry=a["geometry"],
            annotation_type=a["annotation_type"],
            attributes=a["attributes"],
        )
        for a in assets
    ]
    export_geometries_to_dxf(dxf_path, objs, unit="intl_ft")
    doc = ezdxf.readfile(str(dxf_path))
    assert doc.header["$INSUNITS"] == 2
    assert "V-LITE-POLE" in doc.layers
    assert "V-ROAD-SGNL" in doc.layers
    assert "V-ROAD-SIGN" in doc.layers
    assert "V-UTIL-HYDR" in doc.layers
    assert "V-UTIL-MHOL" in doc.layers
    inserts = [e.dxf.name for e in doc.modelspace() if e.dxftype() == "INSERT"]
    assert "SURVAI_LIGHT" in inserts
    assert "SURVAI_SIGNAL" in inserts
