"""SQLAlchemy database models for persistence."""

from datetime import datetime
from typing import Optional
from uuid import uuid4

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    JSON,
    Float,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, relationship, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


def _uuid() -> str:
    return str(uuid4())


class Session(Base):
    """User chat session (thread)."""

    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(String, index=True, default="anonymous")
    title: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    datasets = relationship("Dataset", back_populates="session", cascade="all, delete-orphan")
    jobs = relationship("Job", back_populates="session", cascade="all, delete-orphan")
    memories = relationship("ProjectMemory", back_populates="session", cascade="all, delete-orphan")


class Dataset(Base):
    """Uploaded or generated dataset reference."""

    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("sessions.id"), index=True
    )
    name: Mapped[str] = mapped_column(String)
    original_filename: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    storage_path: Mapped[str] = mapped_column(String)  # S3 / local path
    file_format: Mapped[str] = mapped_column(String, default="csv")
    row_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    column_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    metadata_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    profile_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    session = relationship("Session", back_populates="datasets")
    generations = relationship("GenerationJob", back_populates="dataset")


class Job(Base):
    """Generic job record."""

    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("sessions.id"), index=True
    )
    job_type: Mapped[str] = mapped_column(String)  # generation, evaluation, profiling
    status: Mapped[str] = mapped_column(String, default="pending")  # pending, running, completed, failed
    progress: Mapped[int] = mapped_column(Integer, default=0)
    result_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    session = relationship("Session", back_populates="jobs")


class GenerationJob(Base):
    """Synthetic data generation job."""

    __tablename__ = "generation_jobs"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    dataset_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("datasets.id"), index=True
    )
    session_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("sessions.id"), index=True
    )
    generation_id: Mapped[str] = mapped_column(String, unique=True, index=True)
    synthesizer: Mapped[str] = mapped_column(String, default="HMASynthesizer")
    config_json: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String, default="pending")
    output_path: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    evaluation_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    dataset = relationship("Dataset", back_populates="generations")


class ProjectMemory(Base):
    """Cross-session long-term memory."""

    __tablename__ = "project_memories"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("sessions.id"), index=True
    )
    namespace: Mapped[str] = mapped_column(String, default="default")
    key: Mapped[str] = mapped_column(String)
    value_json: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    session = relationship("Session", back_populates="memories")

    __table_args__ = (
        # Ensure unique key per namespace per session
        # (handled via application logic; adding a unique constraint here would need user_id)
    )


class EvaluationHistory(Base):
    """Persistent evaluation history per dataset."""

    __tablename__ = "evaluation_history"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    dataset_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("datasets.id"), index=True
    )
    generation_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    metrics_json: Mapped[dict] = mapped_column(JSON)
    quality_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    decision: Mapped[str] = mapped_column(String, default="pending")  # pass, refine, fail
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
