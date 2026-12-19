"""SQLAlchemy ORM entities for projects, point clouds, annotations, datasets, models, and jobs."""

import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import relationship

from app.core.database import Base

_uuid = lambda: str(uuid.uuid4())
_now = lambda: datetime.now(timezone.utc)
_pk = lambda: Column(String(36), primary_key=True, default=_uuid)
_ts = lambda **kw: Column(DateTime(timezone=True), default=_now, **kw)
_fk = lambda target, ondelete="CASCADE", nullable=False: Column(
    String(36), ForeignKey(target, ondelete=ondelete), nullable=nullable
)


class Project(Base):
    __tablename__ = "projects"
    id = _pk()
    name = Column(String(200), nullable=False)
    description = Column(Text, default="")
    crs = Column(String(64), default="EPSG:26917 (NAD83 / UTM 17N)")
    created_at = _ts()
    point_clouds = relationship("PointCloud", back_populates="project", cascade="all, delete-orphan")


class PointCloud(Base):
    __tablename__ = "point_clouds"
    id = _pk()
    project_id = _fk("projects.id")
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
    created_at = _ts()
    project = relationship("Project", back_populates="point_clouds")
    label_layers = relationship("PointLabelLayer", back_populates="point_cloud", cascade="all, delete-orphan")
    geometries = relationship("GeometricAnnotation", back_populates="point_cloud", cascade="all, delete-orphan")
    inference_jobs = relationship("InferenceJob", back_populates="point_cloud", cascade="all, delete-orphan")


class Annotator(Base):
    __tablename__ = "annotators"
    id = _pk()
    name = Column(String(120), nullable=False)
    role = Column(String(64), default="Surveyor")
    color = Column(String(16), default="#06b6d4")
    created_at = _ts()


class PointLabelLayer(Base):
    __tablename__ = "point_label_layers"
    id = _pk()
    point_cloud_id = _fk("point_clouds.id")
    annotator_id = Column(String(64), nullable=False)
    labels_path = Column(String(500), nullable=False)
    confidence_path = Column(String(500), nullable=True)
    num_labeled = Column(Integer, default=0)
    class_counts = Column(JSON, default=dict)
    updated_at = _ts(onupdate=_now)
    point_cloud = relationship("PointCloud", back_populates="label_layers")


class GeometricAnnotation(Base):
    __tablename__ = "geometric_annotations"
    id = _pk()
    point_cloud_id = _fk("point_clouds.id")
    annotator_id = Column(String(64), nullable=False)
    annotation_type = Column(String(32), nullable=False)
    class_id = Column(Integer, nullable=False)
    instance_id = Column(Integer, default=1)
    label = Column(String(120), default="")
    geometry = Column(JSON, nullable=False)
    attributes = Column(JSON, default=dict)
    confidence = Column(Float, default=1.0)
    source = Column(String(32), default="manual")
    review_status = Column(String(32), default="unreviewed")
    original_geometry = Column(JSON, nullable=True)
    edit_count = Column(Integer, default=0)
    created_at = _ts()
    point_cloud = relationship("PointCloud", back_populates="geometries")


class Dataset(Base):
    __tablename__ = "datasets"
    id = _pk()
    name = Column(String(200), nullable=False)
    description = Column(Text, default="")
    point_cloud_ids = Column(JSON, default=list)
    train_ratio = Column(Float, default=0.7)
    val_ratio = Column(Float, default=0.15)
    test_ratio = Column(Float, default=0.15)
    class_distribution = Column(JSON, default=dict)
    total_points = Column(Integer, default=0)
    source_type = Column(String(32), default="custom")
    created_at = _ts()


class TrainedModel(Base):
    __tablename__ = "trained_models"
    id = _pk()
    name = Column(String(200), nullable=False)
    architecture = Column(String(64), nullable=False)
    dataset_id = _fk("datasets.id", ondelete="SET NULL", nullable=True)
    checkpoint_path = Column(String(500), nullable=True)
    onnx_path = Column(String(500), nullable=True)
    config = Column(JSON, default=dict)
    metrics = Column(JSON, default=dict)
    status = Column(String(32), default="queued")
    is_active = Column(Boolean, default=False)
    current_epoch = Column(Integer, default=0)
    total_epochs = Column(Integer, default=10)
    logs = Column(JSON, default=list)
    created_at = _ts()
    completed_at = Column(DateTime(timezone=True), nullable=True)


class InferenceJob(Base):
    __tablename__ = "inference_jobs"
    id = _pk()
    point_cloud_id = _fk("point_clouds.id")
    model_id = Column(String(64), nullable=False)
    status = Column(String(32), default="queued")
    progress = Column(Float, default=0.0)
    stage = Column(String(120), default="Queued")
    logs = Column(JSON, default=list)
    extracted_feature_count = Column(Integer, default=0)
    metrics = Column(JSON, default=dict)
    created_at = _ts()
    completed_at = Column(DateTime(timezone=True), nullable=True)
    point_cloud = relationship("PointCloud", back_populates="inference_jobs")


class CustomClass(Base):
    __tablename__ = "custom_classes"
    id = Column(Integer, primary_key=True)
    name = Column(String(80), nullable=False)
    hex_color = Column(String(16), nullable=False, default="#f97316")
    cad_layer = Column(String(64), nullable=False, default="V-CUST-CLSS")
    shortcut = Column(String(8), nullable=False, default="")
    created_at = _ts()


class UserAccount(Base):
    __tablename__ = "user_accounts"
    id = _pk()
    email = Column(String(255), unique=True, index=True, nullable=False)
    display_name = Column(String(120), nullable=False)
    password_hash = Column(String(255), nullable=False)
    global_role = Column(String(32), nullable=False, default="drafter")
    avatar_color = Column(String(16), nullable=False, default="#38bdf8")
    google_sub = Column(String(128), unique=True, index=True, nullable=True)
    avatar_url = Column(String(500), nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)
    is_agent = Column(Boolean, nullable=False, default=False)
    created_at = _ts()
    last_seen_at = Column(DateTime(timezone=True), nullable=True)


class ProjectMembership(Base):
    __tablename__ = "project_memberships"
    id = _pk()
    project_id = _fk("projects.id")
    user_id = _fk("user_accounts.id")
    role = Column(String(32), nullable=False, default="drafter")
    created_at = _ts()


class AgentProposal(Base):
    __tablename__ = "agent_proposals"
    id = _pk()
    point_cloud_id = _fk("point_clouds.id")
    agent_user_id = Column(String(64), nullable=False, default="gen9-paint-agent")
    target_geometry_id = Column(String(64), nullable=True)
    proposal_type = Column(String(48), nullable=False, default="cnn_adjustment")
    feature_type = Column(String(64), nullable=False)
    label = Column(String(120), nullable=False)
    proposed_geometry = Column(JSON, nullable=False)
    confidence = Column(Float, nullable=False, default=0.85)
    rationale = Column(Text, default="")
    status = Column(String(24), nullable=False, default="pending")
    reviewed_by_user_id = Column(String(64), nullable=True)
    created_at = _ts()
    reviewed_at = Column(DateTime(timezone=True), nullable=True)


class AuditEvent(Base):
    __tablename__ = "audit_events"
    id = _pk()
    project_id = Column(String(36), nullable=True, index=True)
    actor_user_id = Column(String(64), nullable=False)
    actor_role = Column(String(32), nullable=False)
    action = Column(String(80), nullable=False)
    resource_type = Column(String(48), nullable=False)
    resource_id = Column(String(64), nullable=True)
    details = Column(JSON, default=dict)
    created_at = _ts()
