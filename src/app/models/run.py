"""Persistence only: research runs, study runs and per-answer study scores."""

from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base


class ResearchRunRow(Base):
    __tablename__ = "research_runs"

    run_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    question: Mapped[str] = mapped_column(Text)
    mode: Mapped[str] = mapped_column(String(10))
    fake: Mapped[bool] = mapped_column(Boolean)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    latency_s: Mapped[float] = mapped_column(Float)
    total_tokens: Mapped[int] = mapped_column(Integer)
    study_run_id: Mapped[str | None] = mapped_column(String(40), index=True)
    result: Mapped[str] = mapped_column(Text)  # ResearchResult JSON
    events: Mapped[str] = mapped_column(Text, default="[]")  # list[ResearchEvent] JSON


class StudyRunRow(Base):
    __tablename__ = "study_runs"

    run_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    name: Mapped[str] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    status: Mapped[str] = mapped_column(String(10))
    fake: Mapped[bool] = mapped_column(Boolean)
    model: Mapped[str] = mapped_column(String(200))
    questions: Mapped[int] = mapped_column(Integer)
    config: Mapped[str] = mapped_column(Text)  # StudyRunConfig JSON
    report: Mapped[str | None] = mapped_column(Text)  # StudyReport JSON
    error: Mapped[str | None] = mapped_column(Text)


class StudyScoreRow(Base):
    __tablename__ = "study_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    study_run_id: Mapped[str] = mapped_column(ForeignKey("study_runs.run_id"), index=True)
    question_id: Mapped[str] = mapped_column(String(8))
    mode: Mapped[str] = mapped_column(String(10))
    dependency: Mapped[str] = mapped_column(String(12))
    score: Mapped[dict[str, object]] = mapped_column(JSON)  # QuestionScore JSON
