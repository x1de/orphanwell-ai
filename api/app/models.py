"""Database tables. Static facts (candidates) are kept apart from model outputs
(model_runs, candidate_scores, candidate_features), so re-running the pipeline or a
refit never deletes feedback or history. All geometry is EPSG:4326; measure metres
with geom::geography in SQL."""

import uuid
from datetime import datetime
from typing import Any

from geoalchemy2 import Geometry
from sqlalchemy import (
    REAL,
    BigInteger,
    DateTime,
    Float,
    ForeignKey,
    Identity,
    Index,
    Integer,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

SRID = 4326


class Base(DeclarativeBase):
    pass


class Candidate(Base):
    __tablename__ = "candidates"

    # DEP permit number for known orphan wells; a UUID for detections, carried over
    # between runs by matching within 15 m (see docs/decisions/0003).
    cand_id: Mapped[str] = mapped_column(String, primary_key=True)
    kind: Mapped[str] = mapped_column(String, nullable=False)  # map | lidar | known_orphan
    geom: Mapped[Any] = mapped_column(
        Geometry("POINT", srid=SRID, spatial_index=False), nullable=False
    )
    dist_water_well_m: Mapped[float | None] = mapped_column(Float)
    dist_building_m: Mapped[float | None] = mapped_column(Float)
    dist_stream_m: Mapped[float | None] = mapped_column(Float)
    # 0-1: how much a leak here would reach (water wells, buildings, streams); ADR 0008
    danger: Mapped[float | None] = mapped_column(Float)
    in_mined_area: Mapped[bool] = mapped_column(default=False, server_default=text("false"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        Index("ix_candidates_geog", text("(geom::geography)"), postgresql_using="gist"),
    )


class ModelRun(Base):
    __tablename__ = "model_runs"

    run_id: Mapped[uuid.UUID] = mapped_column(UUID, primary_key=True, default=uuid.uuid4)
    kind: Mapped[str] = mapped_column(String, nullable=False)  # pipeline | refit | finetune
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    model_versions: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    notes: Mapped[str | None] = mapped_column(Text)


class CandidateScore(Base):
    __tablename__ = "candidate_scores"

    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("model_runs.run_id"), primary_key=True)
    cand_id: Mapped[str] = mapped_column(ForeignKey("candidates.cand_id"), primary_key=True)
    probability: Mapped[float] = mapped_column(Float, nullable=False)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    reasons: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    action: Mapped[str | None] = mapped_column(String)  # app.actions.Action


class CandidateFeature(Base):
    __tablename__ = "candidate_features"

    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("model_runs.run_id"), primary_key=True)
    cand_id: Mapped[str] = mapped_column(ForeignKey("candidates.cand_id"), primary_key=True)
    vector: Mapped[list[float]] = mapped_column(ARRAY(REAL), nullable=False)


class Feedback(Base):
    """Field labels. Never deleted by a pipeline reload."""

    __tablename__ = "feedback"

    feedback_id: Mapped[uuid.UUID] = mapped_column(UUID, primary_key=True, default=uuid.uuid4)
    cand_id: Mapped[str] = mapped_column(ForeignKey("candidates.cand_id"), nullable=False)
    outcome: Mapped[str] = mapped_column(
        String, nullable=False
    )  # confirmed | leaking | no_well | inaccessible
    role: Mapped[str] = mapped_column(String, nullable=False)
    user_geom: Mapped[Any | None] = mapped_column(Geometry("POINT", srid=SRID, spatial_index=False))
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AuditLog(Base):
    __tablename__ = "audit_log"

    event_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    role: Mapped[str] = mapped_column(String, nullable=False)
    action: Mapped[str] = mapped_column(String, nullable=False)  # view | export | feedback
    cand_id: Mapped[str | None] = mapped_column(String)
    detail: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)


class TriageVerdict(Base):
    """The triage agent's check of a site (ADR 0010). Append-only; the latest per site
    counts. It can only demote, and a field report overrides it."""

    __tablename__ = "triage_verdicts"

    verdict_id: Mapped[uuid.UUID] = mapped_column(UUID, primary_key=True, default=uuid.uuid4)
    cand_id: Mapped[str] = mapped_column(ForeignKey("candidates.cand_id"), nullable=False)
    verdict: Mapped[str] = mapped_column(String, nullable=False)  # keep | demote
    lookalike: Mapped[str] = mapped_column(String, nullable=False)
    confidence: Mapped[str] = mapped_column(String, nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    work_order: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    model: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
