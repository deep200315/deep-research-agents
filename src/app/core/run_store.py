"""Saves and loads research runs, study runs and study scores."""

import json
from collections.abc import Sequence
from datetime import UTC, datetime

from pydantic import TypeAdapter
from sqlalchemy import select

from app.db.session import Database
from app.models.run import ResearchRunRow, StudyRunRow, StudyScoreRow
from app.schemas.research import ResearchEvent, ResearchResult, ResearchRunSummary
from app.schemas.study import QuestionScore, StudyReport, StudyRunConfig, StudyRunSummary

_events = TypeAdapter(list[ResearchEvent])


class RunStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    def save_research(
        self,
        result: ResearchResult,
        events: Sequence[ResearchEvent] = (),
        study_run_id: str | None = None,
    ) -> None:
        with self.db.session() as s:
            s.merge(
                ResearchRunRow(
                    run_id=result.run_id,
                    question=result.question,
                    mode=result.mode.value,
                    fake=result.fake,
                    created_at=result.started_at,
                    latency_s=result.latency_s,
                    total_tokens=result.usage.total_tokens,
                    study_run_id=study_run_id,
                    result=result.model_dump_json(),
                    events=_events.dump_json(list(events)).decode(),
                )
            )

    def list_research(self, limit: int = 50) -> list[ResearchRunSummary]:
        with self.db.session() as s:
            rows = s.scalars(
                select(ResearchRunRow)
                .where(ResearchRunRow.study_run_id.is_(None))
                .order_by(ResearchRunRow.created_at.desc())
                .limit(limit)
            ).all()
            results = [ResearchResult.model_validate_json(r.result) for r in rows]
        return [
            ResearchRunSummary(
                run_id=r.run_id,
                question=r.question,
                mode=r.mode,
                fake=r.fake,
                created_at=r.started_at,
                latency_s=r.latency_s,
                total_tokens=r.usage.total_tokens,
                claims=len(r.claims),
                supported_rate=r.supported_rate,
                error=r.error,
            )
            for r in results
        ]

    def get_research(self, run_id: str) -> tuple[ResearchResult, list[ResearchEvent]] | None:
        with self.db.session() as s:
            row = s.get(ResearchRunRow, run_id)
            if row is None:
                return None
            return ResearchResult.model_validate_json(row.result), _events.validate_json(row.events)

    def start_study(self, run_id: str, config: StudyRunConfig, *, fake: bool, model: str) -> None:
        with self.db.session() as s:
            s.add(
                StudyRunRow(
                    run_id=run_id,
                    name=config.name,
                    created_at=datetime.now(UTC),
                    status="running",
                    fake=fake,
                    model=model,
                    questions=0,
                    config=config.model_dump_json(),
                    report=None,
                    error=None,
                )
            )

    def save_score(self, study_run_id: str, score: QuestionScore) -> None:
        with self.db.session() as s:
            s.add(
                StudyScoreRow(
                    study_run_id=study_run_id,
                    question_id=score.question_id,
                    mode=score.mode.value,
                    dependency=score.dependency.value,
                    score=json.loads(score.model_dump_json()),
                )
            )

    def finish_study(
        self, run_id: str, report: StudyReport | None, error: str | None = None
    ) -> None:
        with self.db.session() as s:
            row = s.get(StudyRunRow, run_id)
            if row is None:
                raise KeyError(run_id)
            row.status = "failed" if error else "done"
            row.error = error
            if report is not None:
                row.report = report.model_dump_json()
                row.questions = report.questions

    def list_studies(self) -> list[StudyRunSummary]:
        with self.db.session() as s:
            rows = s.scalars(select(StudyRunRow).order_by(StudyRunRow.created_at.desc())).all()
            return [
                StudyRunSummary(
                    run_id=r.run_id,
                    name=r.name,
                    created_at=r.created_at,
                    status=r.status,  # type: ignore[arg-type]
                    fake=r.fake,
                    model=r.model,
                    questions=r.questions,
                    error=r.error,
                )
                for r in rows
            ]

    def get_report(self, run_id: str) -> StudyReport | None:
        with self.db.session() as s:
            row = s.get(StudyRunRow, run_id)
            if row is None or row.report is None:
                return None
            return StudyReport.model_validate_json(row.report)

    def get_scores(self, run_id: str) -> list[QuestionScore]:
        with self.db.session() as s:
            rows = s.scalars(
                select(StudyScoreRow).where(StudyScoreRow.study_run_id == run_id)
            ).all()
            return [QuestionScore.model_validate(r.score) for r in rows]
