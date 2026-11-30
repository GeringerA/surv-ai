"""Pydantic v2 API schemas."""

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class ProjectCreate(BaseModel):
    name: str
    description: str = ""
    crs: str = "EPSG:26917 (NAD83 / UTM 17N)"


class ProjectOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    name: str
    description: str
    crs: str
    created_at: datetime


class PointCloudOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    project_id: str
    name: str
    filename: str
    point_count: int
    raw_point_count: Optional[int] = None
    bounds_min: List[float]
    bounds_max: List[float]
    offset: List[float]
    has_rgb: bool
    has_intensity: bool
    has_labels: bool
    source_unit: str = "m"
    status: str
    created_at: datetime


class InspectLocalLasRequest(BaseModel):
    file_path: str


class ImportLocalLasRequest(BaseModel):
    file_path: str
    name: Optional[str] = None
    source_unit: str = "auto"
    max_points: int = Field(default=1_500_000, ge=50_000, le=3_000_000)


class CropAoiRequest(BaseModel):
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    name: Optional[str] = None
    max_points: int = Field(default=1_500_000, ge=50_000, le=3_000_000)


class GenerateSampleRequest(BaseModel):
    name: str = "Corridor Scan"
    num_points: int = Field(default=100000, ge=10000, le=500000)
    seed: int = 42


class AnnotatorCreate(BaseModel):
    name: str
    role: str = "Surveyor"
    color: str = "#06b6d4"


class AnnotatorOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    name: str
    role: str
    color: str
    created_at: datetime


class LabelDeltaUpdate(BaseModel):
    annotator_id: str
    indices: List[int]
    labels: List[int]


class FullLabelsUpdate(BaseModel):
    annotator_id: str
    labels: List[int]


class ConsensusResolveRequest(BaseModel):
    target_annotator_id: str
    strategy: str = "majority"  # "majority" | "accept_a" | "accept_b"
    annotator_a_id: Optional[str] = None
    annotator_b_id: Optional[str] = None


class GeometryCreate(BaseModel):
    annotator_id: str = "lead-surveyor"
    annotation_type: str  # obb | polyline | polygon
    class_id: int
    instance_id: int = 1
    label: str = ""
    geometry: Dict[str, Any]
    attributes: Dict[str, Any] = Field(default_factory=dict)
    confidence: float = 1.0
    source: str = "manual"


class GeometryUpdate(BaseModel):
    class_id: Optional[int] = None
    label: Optional[str] = None
    geometry: Optional[Dict[str, Any]] = None
    attributes: Optional[Dict[str, Any]] = None
    review_status: Optional[str] = None
    annotator_id: Optional[str] = None


class GeometryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    point_cloud_id: str
    annotator_id: str
    annotation_type: str
    class_id: int
    instance_id: int
    label: str
    geometry: Dict[str, Any]
    attributes: Dict[str, Any]
    confidence: float
    source: str
    review_status: str = "unreviewed"
    original_geometry: Optional[Dict[str, Any]] = None
    edit_count: int = 0
    created_at: datetime


class SyncCadToLabelsRequest(BaseModel):
    annotator_id: str = "lead-surveyor"
    geometry_ids: Optional[List[str]] = None
    tolerance_m: float = Field(default=0.55, gt=0.05, le=3.0)


class DatasetCreate(BaseModel):
    name: str
    description: str = ""
    point_cloud_ids: List[str]
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    source_type: str = "custom"


class PublicDatasetImportRequest(BaseModel):
    catalog_id: str  # "toronto3d" | "semantic3d" | "semantickitti"
    project_id: Optional[str] = None
    num_points: int = Field(default=90000, ge=10000, le=300000)


class DatasetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    name: str
    description: str
    point_cloud_ids: List[str]
    train_ratio: float
    val_ratio: float
    test_ratio: float
    class_distribution: Dict[str, int]
    total_points: int
    source_type: str
    created_at: datetime


class TrainingStartRequest(BaseModel):
    name: str
    architecture: str = "pointnet2"  # "pointnet2" | "voxel_unet"
    dataset_id: str
    epochs: int = Field(default=10, ge=1, le=200)
    batch_size: int = Field(default=4, ge=1, le=64)
    learning_rate: float = Field(default=0.002, gt=0.0, le=0.1)
    num_points: int = Field(default=2048, ge=512, le=65536)
    voxel_size: float = Field(default=0.35, gt=0.02, le=2.0)
    augmentation: bool = True
    annotator_id: Optional[str] = None


class TrainedModelOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    name: str
    architecture: str
    dataset_id: Optional[str]
    checkpoint_path: Optional[str]
    onnx_path: Optional[str] = None
    config: Dict[str, Any]
    metrics: Dict[str, Any]
    status: str
    is_active: bool
    current_epoch: int
    total_epochs: int
    logs: List[str]
    created_at: datetime
    completed_at: Optional[datetime]


class InferenceStartRequest(BaseModel):
    point_cloud_id: str
    model_id: str = "active"  # model uuid, "active", or "baseline-geometric"
    run_vectorization: bool = True
    runtime: str = "auto"  # "auto" | "onnx" | "pytorch"


class InferenceJobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    point_cloud_id: str
    model_id: str
    status: str
    progress: float
    stage: str
    logs: List[str]
    extracted_feature_count: int
    metrics: Dict[str, Any]
    created_at: datetime
    completed_at: Optional[datetime]


class HFModelImportRequest(BaseModel):
    url_or_id: str
    name: Optional[str] = None
    class_mapping: Optional[Dict[str, int]] = None
    activate: bool = True
    refine_ground_surfaces: Optional[bool] = None
    sphere_radius: Optional[float] = Field(default=None, gt=0.5, le=30.0)
    num_votes: Optional[float] = Field(default=None, ge=0.5, le=10.0)


class MeshBuildRequest(BaseModel):
    mode: str = "tin_25d"  # "tin_25d" | "open3d_3d"
    resolution_m: float = Field(default=0.25, ge=0.05, le=2.0)
    surface_only: bool = True
    exclude_vegetation: bool = True
    poisson_depth: int = Field(default=9, ge=6, le=10)
    max_triangles: int = Field(default=250_000, ge=10_000, le=600_000)
    annotator_id: str = "ai"
    bounds_min: Optional[List[float]] = None
    bounds_max: Optional[List[float]] = None
