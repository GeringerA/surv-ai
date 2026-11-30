"""SQLAlchemy ORM entities for projects, point clouds, annotations, datasets, models, and jobs."""

import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import relationship

from app.core.database import Base


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Project(Base):
    __tablename__ = "projects"

    id = Column(String(36), primary_key=True, default=_uuid)
    name = Column(String(200), nullable=False)
    description = Column(Text, default="")
    crs = Column(String(64), default="EPSG:26917 (NAD83 / UTM 17N)")
    created_at = Column(DateTime(timezone=True), default=_now)

    point_clouds = relationship("PointCloud", back_populates="project", cascade="all, delete-orphan")


class PointCloud(Base):
    __tablename__ = "point_clouds"

    id = Column(String(36), primary_key=True, default=_uuid)
    project_id = Column(String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    name = Column(String(200), nullable=False)
    filename = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    npz_path = Column(String(500), nullable=False)
    point_count = Column(Integer, default=0)
    raw_point_count = Column(Integer, nullable=True)
    bounds_min = Column(JSON, default=list)
    bounds_max = Column(JSON, default=list)
    offset = Column(JSON, default=lambda: [0.0, 0.0, 0.0])
    has_rgb = Column(Boolean, default=True)
    has_intensity = Column(Boolean, default=True)
    has_labels = Column(Boolean, default=True)
    source_unit = Column(String(16), default="m")
    status = Column(String(32), default="ready")
    created_at = Column(DateTime(timezone=True), default=_now)

    project = relationship("Project", back_populates="point_clouds")
    label_layers = relationship("PointLabelLayer", back_populates="point_cloud", cascade="all, delete-orphan")
    geometries = relationship("GeometricAnnotation", back_populates="point_cloud", cascade="all, delete-orphan")
    inference_jobs = relationship("InferenceJob", back_populates="point_cloud", cascade="all, delete-orphan")


class Annotator(Base):
    __tablename__ = "annotators"

    id = Column(String(36), primary_key=True, default=_uuid)
    name = Column(String(120), nullable=False)
    role = Column(String(64), default="Surveyor")
    color = Column(String(16), default="#06b6d4")
    created_at = Column(DateTime(timezone=True), default=_now)


class PointLabelLayer(Base):
    __tablename__ = "point_label_layers"

    id = Column(String(36), primary_key=True, default=_uuid)
    point_cloud_id = Column(String(36), ForeignKey("point_clouds.id", ondelete="CASCADE"), nullable=False)
    annotator_id = Column(String(64), nullable=False)  # annotator id or "ai" or "consensus"
    labels_path = Column(String(500), nullable=False)
    confidence_path = Column(String(500), nullable=True)
    num_labeled = Column(Integer, default=0)
    class_counts = Column(JSON, default=dict)
    updated_at = Column(DateTime(timezone=True), default=_now, onupdate=_now)

    point_cloud = relationship("PointCloud", back_populates="label_layers")


class GeometricAnnotation(Base):
    __tablename__ = "geometric_annotations"

    id = Column(String(36), primary_key=True, default=_uuid)
    point_cloud_id = Column(String(36), ForeignKey("point_clouds.id", ondelete="CASCADE"), nullable=False)
    annotator_id = Column(String(64), nullable=False)
    annotation_type = Column(String(32), nullable=False)  # "obb" | "polyline" | "polygon"
    class_id = Column(Integer, nullable=False)
    instance_id = Column(Integer, default=1)
    label = Column(String(120), default="")
    geometry = Column(JSON, nullable=False)
    attributes = Column(JSON, default=dict)
    confidence = Column(Float, default=1.0)
    source = Column(String(32), default="manual")  # "manual" | "ai"
    review_status = Column(String(32), default="unreviewed")  # "unreviewed" | "approved" | "corrected"
    original_geometry = Column(JSON, nullable=True)
    edit_count = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), default=_now)

    point_cloud = relationship("PointCloud", back_populates="geometries")


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(String(36), primary_key=True, default=_uuid)
    name = Column(String(200), nullable=False)
    description = Column(Text, default="")
    point_cloud_ids = Column(JSON, default=list)
    train_ratio = Column(Float, default=0.7)
    val_ratio = Column(Float, default=0.15)
    test_ratio = Column(Float, default=0.15)
    class_distribution = Column(JSON, default=dict)
    total_points = Column(Integer, default=0)
    source_type = Column(String(32), default="custom")
    created_at = Column(DateTime(timezone=True), default=_now)


class TrainedModel(Base):
    __tablename__ = "trained_models"

    id = Column(String(36), primary_key=True, default=_uuid)
    name = Column(String(200), nullable=False)
    architecture = Column(String(64), nullable=False)  # "pointnet2" | "voxel_unet"
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)
    checkpoint_path = Column(String(500), nullable=True)
    onnx_path = Column(String(500), nullable=True)
    config = Column(JSON, default=dict)
    metrics = Column(JSON, default=dict)
    status = Column(String(32), default="queued")  # queued | training | completed | failed | stopped
    is_active = Column(Boolean, default=False)
    current_epoch = Column(Integer, default=0)
    total_epochs = Column(Integer, default=10)
    logs = Column(JSON, default=list)
    created_at = Column(DateTime(timezone=True), default=_now)
    completed_at = Column(DateTime(timezone=True), nullable=True)


class InferenceJob(Base):
    __tablename__ = "inference_jobs"

    id = Column(String(36), primary_key=True, default=_uuid)
    point_cloud_id = Column(String(36), ForeignKey("point_clouds.id", ondelete="CASCADE"), nullable=False)
    model_id = Column(String(64), nullable=False)  # trained model id or "baseline-geometric"
    status = Column(String(32), default="queued")
    progress = Column(Float, default=0.0)
    stage = Column(String(120), default="Queued")
    logs = Column(JSON, default=list)
    extracted_feature_count = Column(Integer, default=0)
    metrics = Column(JSON, default=dict)
    created_at = Column(DateTime(timezone=True), default=_now)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    point_cloud = relationship("PointCloud", back_populates="inference_jobs")
