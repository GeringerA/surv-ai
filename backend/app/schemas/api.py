"""Pydantic v2 API schemas."""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Orm(BaseModel):
    model_config = ConfigDict(from_attributes=True)

class ProjectCreate(BaseModel):
    name: str
    description: str = ""
    crs: str = "EPSG:26917 (NAD83 / UTM 17N)"

class ProjectOut(_Orm, ProjectCreate):
    id: str
    created_at: datetime

class PointCloudOut(_Orm):
    id: str; project_id: str; name: str; filename: str
    point_count: int; raw_point_count: Optional[int] = None
    bounds_min: List[float]; bounds_max: List[float]; offset: List[float]
    has_rgb: bool; has_intensity: bool; has_labels: bool
    source_unit: str = "m"; status: str; created_at: datetime

class InspectLocalLasRequest(BaseModel):
    file_path: str

class ImportLocalLasRequest(BaseModel):
    file_path: str; name: Optional[str] = None; source_unit: str = "auto"
    max_points: int = Field(default=1_500_000, ge=50_000, le=3_000_000)

class CropAoiRequest(BaseModel):
    min_x: float; max_x: float; min_y: float; max_y: float
    name: Optional[str] = None
    max_points: int = Field(default=1_500_000, ge=50_000, le=3_000_000)

class GenerateSampleRequest(BaseModel):
    name: str = "Corridor Scan"; num_points: int = Field(default=100000, ge=10000, le=500000); seed: int = 42

class AnnotatorCreate(BaseModel):
    name: str; role: str = "Surveyor"; color: str = "#06b6d4"

class AnnotatorOut(_Orm, AnnotatorCreate):
    id: str; created_at: datetime

class LabelDeltaUpdate(BaseModel):
    annotator_id: str; indices: List[int]; labels: List[int]

class FullLabelsUpdate(BaseModel):
    annotator_id: str; labels: List[int]

class ConsensusResolveRequest(BaseModel):
    target_annotator_id: str; strategy: str = "majority"
    annotator_a_id: Optional[str] = None; annotator_b_id: Optional[str] = None

class GeometryCreate(BaseModel):
    annotator_id: str = "lead-surveyor"; annotation_type: str; class_id: int
    instance_id: int = 1; label: str = ""; geometry: Dict[str, Any]
    attributes: Dict[str, Any] = Field(default_factory=dict); confidence: float = 1.0; source: str = "manual"

class GeometryUpdate(BaseModel):
    class_id: Optional[int] = None; label: Optional[str] = None
    geometry: Optional[Dict[str, Any]] = None; attributes: Optional[Dict[str, Any]] = None
    review_status: Optional[str] = None; annotator_id: Optional[str] = None

class GeometryOut(_Orm, GeometryCreate):
    id: str; point_cloud_id: str; review_status: str = "unreviewed"
    original_geometry: Optional[Dict[str, Any]] = None; edit_count: int = 0; created_at: datetime

class SyncCadToLabelsRequest(BaseModel):
    annotator_id: str = "lead-surveyor"; geometry_ids: Optional[List[str]] = None
    tolerance_m: float = Field(default=0.55, gt=0.05, le=3.0)

class DatasetCreate(BaseModel):
    name: str; description: str = ""; point_cloud_ids: List[str]
    train_ratio: float = 0.7; val_ratio: float = 0.15; test_ratio: float = 0.15
    source_type: str = "custom"; label_source: str = "auto"

class PublicDatasetImportRequest(BaseModel):
    catalog_id: str; project_id: Optional[str] = None; num_points: int = Field(default=90000, ge=10000, le=300000)

class DatasetOut(_Orm):
    id: str; name: str; description: str; point_cloud_ids: List[str]
    train_ratio: float; val_ratio: float; test_ratio: float
    class_distribution: Dict[str, int]; total_points: int; source_type: str; created_at: datetime

class AugmentationConfig(BaseModel):
    enabled: bool = True; rotate_z: bool = True
    rot_deg: float = Field(default=180.0, ge=0.0, le=180.0)
    scale_range: float = Field(default=0.12, ge=0.0, le=0.5)
    flip_xy: bool = True
    jitter_sigma: float = Field(default=0.018, ge=0.0, le=0.2)
    point_dropout: float = Field(default=0.10, ge=0.0, le=0.5)
    color_jitter: float = Field(default=0.12, ge=0.0, le=0.5)
    intensity_jitter: float = Field(default=0.10, ge=0.0, le=0.5)
    z_shift_sigma: float = Field(default=0.05, ge=0.0, le=0.5)

class TrainingStartRequest(BaseModel):
    name: str; architecture: str = "pointnet2"; dataset_id: str
    epochs: int = Field(default=10, ge=1, le=200); batch_size: int = Field(default=4, ge=1, le=64)
    learning_rate: float = Field(default=0.002, gt=0.0, le=0.1)
    num_points: int = Field(default=2048, ge=512, le=65536); voxel_size: float = Field(default=0.35, gt=0.02, le=2.0)
    augmentation: bool = True; annotator_id: Optional[str] = None; base_model_id: Optional[str] = None
    freeze_backbone: bool = False; freeze_epochs: int = Field(default=0, ge=0, le=100)
    backbone_lr_mult: float = Field(default=0.2, gt=0.0, le=1.0); aug_config: Optional[AugmentationConfig] = None
    wandb_enabled: bool = False; wandb_project: Optional[str] = None; wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None; wandb_tags: List[str] = Field(default_factory=list)
    wandb_mode: Optional[str] = None; wandb_log_checkpoint: bool = False

class WandbSettingsUpdate(BaseModel):
    api_key: Optional[str] = None; clear_api_key: bool = False
    project: Optional[str] = None; entity: Optional[str] = None; mode: Optional[str] = None

class BinaryRoiRequest(BaseModel):
    bounds_min: List[float]; bounds_max: List[float]
    max_points: int = Field(default=2_000_000, ge=50_000, le=3_000_000)

class InterpolateRoiRequest(BaseModel):
    bounds_min: List[float]; bounds_max: List[float]; method: str = "superres"
    factor: int = Field(default=4, ge=2, le=8); max_gap_m: float = Field(default=0.12, ge=0.01, le=2.0)
    edge_preserve: float = Field(default=0.75, ge=0.0, le=1.0); max_output_points: int = Field(default=2_500_000, ge=100_000, le=3_500_000)

class MagicApplyRequest(BaseModel):
    erase_indices: List[int] = Field(default_factory=list)
    infill_positions: List[List[float]] = Field(default_factory=list); infill_rgb: List[List[int]] = Field(default_factory=list)
    infill_intensity: List[float] = Field(default_factory=list); infill_labels: List[int] = Field(default_factory=list)

class TrainedModelOut(_Orm):
    id: str; name: str; architecture: str; dataset_id: Optional[str]
    checkpoint_path: Optional[str]; onnx_path: Optional[str] = None
    config: Dict[str, Any]; metrics: Dict[str, Any]; status: str; is_active: bool
    current_epoch: int; total_epochs: int; logs: List[str]; created_at: datetime; completed_at: Optional[datetime]

    @field_validator("checkpoint_path", "onnx_path", mode="before")
    @classmethod
    def _redact_local_path(cls, value: Optional[str]) -> Optional[str]:
        if not value:
            return value
        return str(value).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]

class InferenceStartRequest(BaseModel):
    point_cloud_id: str; model_id: str = "active"; run_vectorization: bool = True; runtime: str = "auto"

class InferenceJobOut(_Orm):
    id: str; point_cloud_id: str; model_id: str; status: str; progress: float; stage: str
    logs: List[str]; extracted_feature_count: int; metrics: Dict[str, Any]
    created_at: datetime; completed_at: Optional[datetime]

class HFModelImportRequest(BaseModel):
    url_or_id: str; name: Optional[str] = None; class_mapping: Optional[Dict[str, int]] = None
    activate: bool = True; refine_ground_surfaces: Optional[bool] = None
    sphere_radius: Optional[float] = Field(default=None, gt=0.5, le=30.0); num_votes: Optional[float] = Field(default=None, ge=0.5, le=10.0)

class MeshBuildRequest(BaseModel):
    mode: str = "tin_25d"; resolution_m: float = Field(default=0.25, ge=0.05, le=2.0)
    surface_only: bool = True; exclude_vegetation: bool = True
    poisson_depth: int = Field(default=9, ge=6, le=10); max_triangles: int = Field(default=250_000, ge=10_000, le=600_000)
    annotator_id: str = "ai"; bounds_min: Optional[List[float]] = None; bounds_max: Optional[List[float]] = None

class ClusterRequest(BaseModel):
    algorithm: str = "dbscan"; sensitivity: float = Field(default=0.5, ge=0.05, le=1.0)
    z_weight: float = Field(default=1.5, ge=0.1, le=5.0); color_weight: float = Field(default=0.35, ge=0.0, le=3.0)
    intensity_weight: float = Field(default=0.30, ge=0.0, le=3.0); exclude_ground: bool = False
    min_cluster_size: int = Field(default=25, ge=5, le=5000); annotator_id: Optional[str] = None
    bounds_min: Optional[List[float]] = None; bounds_max: Optional[List[float]] = None

class ClassDefOut(_Orm):
    id: int; name: str; shortcut: str = ""; hex_color: str; cad_layer: str; is_custom: bool = False

class CustomClassCreate(BaseModel):
    name: str; hex_color: str = "#f97316"; cad_layer: Optional[str] = None; shortcut: str = ""
