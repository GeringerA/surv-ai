"""SQLAlchemy database engine, session factory, and initialization."""

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from app.core.config import settings

connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(
    settings.DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """FastAPI dependency yielding a scoped DB session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create all ORM tables and run idempotent column migrations."""
    from sqlalchemy import text
    from app.models import entities  # noqa: F401

    settings.ensure_dirs()
    Base.metadata.create_all(bind=engine)

    if settings.DATABASE_URL.startswith("sqlite"):
        with engine.begin() as conn:
            tm_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(trained_models)")).fetchall()}
            if "onnx_path" not in tm_cols:
                conn.execute(text("ALTER TABLE trained_models ADD COLUMN onnx_path VARCHAR(500)"))

            ga_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(geometric_annotations)")).fetchall()}
            if "review_status" not in ga_cols:
                conn.execute(text("ALTER TABLE geometric_annotations ADD COLUMN review_status VARCHAR(32) DEFAULT 'unreviewed'"))
            if "original_geometry" not in ga_cols:
                conn.execute(text("ALTER TABLE geometric_annotations ADD COLUMN original_geometry JSON"))
            if "edit_count" not in ga_cols:
                conn.execute(text("ALTER TABLE geometric_annotations ADD COLUMN edit_count INTEGER DEFAULT 0"))

            pc_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(point_clouds)")).fetchall()}
            if "source_unit" not in pc_cols:
                conn.execute(text("ALTER TABLE point_clouds ADD COLUMN source_unit VARCHAR(16) DEFAULT 'm'"))
            if "raw_point_count" not in pc_cols:
                conn.execute(text("ALTER TABLE point_clouds ADD COLUMN raw_point_count INTEGER"))
