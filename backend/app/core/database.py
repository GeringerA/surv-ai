"""SQLAlchemy database engine, session factory, and initialization."""

from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker

from app.core.config import settings

connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(settings.DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

_SQLITE_MIGRATIONS = {
    "trained_models": [("onnx_path", "VARCHAR(500)")],
    "geometric_annotations": [
        ("review_status", "VARCHAR(32) DEFAULT 'unreviewed'"),
        ("original_geometry", "JSON"),
        ("edit_count", "INTEGER DEFAULT 0"),
    ],
    "point_clouds": [("source_unit", "VARCHAR(16) DEFAULT 'm'"), ("raw_point_count", "INTEGER")],
    "user_accounts": [("google_sub", "VARCHAR(128)"), ("avatar_url", "VARCHAR(500)")],
}


def get_db():
    """FastAPI dependency yielding a scoped DB session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create all ORM tables and run idempotent column migrations."""
    from app.models import entities  # noqa: F401

    settings.ensure_dirs()
    Base.metadata.create_all(bind=engine)
    if settings.DATABASE_URL.startswith("sqlite"):
        with engine.begin() as conn:
            for table, cols in _SQLITE_MIGRATIONS.items():
                existing = {row[1] for row in conn.execute(text(f"PRAGMA table_info({table})")).fetchall()}
                for col_name, col_def in cols:
                    if col_name not in existing:
                        conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}"))
