"""Runs the single- vs multi-agent study: every selected question through every arm, then scores,
the report and its files.

Files written to `results_dir/study/<run_id>/` (complete on their own, so a run made elsewhere can
be imported from them): `config.json`, `answers.jsonl` (one ResearchResult per line),
`scores.jsonl` (one QuestionScore per line), `report.json` and `report.md`.

An exception from one answer becomes a score with `error` and an "incorrect" verdict. Running out
of real calls (BudgetExceededError) or a provider stop (ProviderStoppedError) ends the whole
study: it is marked failed, the scores so far are kept, and the error is raised again.
"""

import asyncio
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from pydantic import BaseModel

from app.config import Settings
from app.core.llm.budget import BudgetExceededError, ProviderStoppedError
from app.core.retrieval.base import CorpusReader
from app.core.run_store import RunStore
from app.core.study.judge import Judge
from app.core.study.metrics import citation_scores, fact_hits, fact_recall
from app.core.study.questions import load_questions, select_questions
from app.core.study.render import render_markdown
from app.core.study.report import build_report
from app.schemas.corpus import Frozen
from app.schemas.research import Budget, Mode, ResearchResult, Usage
from app.schemas.study import (
    JudgeVerdict,
    QuestionScore,
    StudyQuestion,
    StudyReport,
    StudyRunConfig,
)


class Researcher(Protocol):
    async def run(
        self, question: str, mode: Mode, *, budget: Budget | None = None
    ) -> ResearchResult: ...


class StudyRunFile(Frozen):
    """`config.json`: what a study run was asked to do and with which models."""

    run_id: str
    created_at: datetime
    fake: bool
    model: str
    judge_model: str
    config: StudyRunConfig


def stops_study(exc: BaseException) -> bool:
    """True for budget and provider stops, also when another error wraps one."""
    seen: BaseException | None = exc
    while seen is not None:
        if isinstance(seen, BudgetExceededError | ProviderStoppedError):
            return True
        seen = seen.__cause__ or seen.__context__
    return False


def _write_jsonl[T: BaseModel](path: Path, items: Sequence[T]) -> None:
    path.write_text("".join(item.model_dump_json() + "\n" for item in items), encoding="utf-8")


class StudyService:
    def __init__(
        self,
        settings: Settings,
        researcher: Researcher,
        judge: Judge,
        corpus: CorpusReader,
        store: RunStore,
    ) -> None:
        self.settings = settings
        self.researcher = researcher
        self.judge = judge
        self.corpus = corpus
        self.store = store

    def run_dir(self, run_id: str) -> Path:
        return self.settings.results_dir / "study" / run_id

    async def run(
        self, config: StudyRunConfig, *, fake: bool, model: str, judge_model: str
    ) -> StudyReport:
        run_id = uuid4().hex
        created_at = datetime.now(UTC)
        out = self.run_dir(run_id)
        out.mkdir(parents=True, exist_ok=True)
        run_file = StudyRunFile(
            run_id=run_id,
            created_at=created_at,
            fake=fake,
            model=model,
            judge_model=judge_model,
            config=config,
        )
        (out / "config.json").write_text(run_file.model_dump_json(indent=2), encoding="utf-8")
        self.store.start_study(run_id, config, fake=fake, model=model)
        answers: list[ResearchResult] = []
        scores: list[QuestionScore] = []
        try:
            questions = select_questions(
                load_questions(self.settings.questions_dir),
                question_ids=config.question_ids,
                limit=config.limit,
            )
            if not questions:
                raise ValueError(f"no study questions in {self.settings.questions_dir}")
            semaphore = asyncio.Semaphore(config.concurrency)

            async def one(question: StudyQuestion, mode: Mode) -> None:
                async with semaphore:
                    score = await self._answer(run_id, question, mode, config.budget, answers)
                self.store.save_score(run_id, score)
                scores.append(score)

            async with asyncio.TaskGroup() as group:
                for question in questions:
                    for mode in config.modes:
                        group.create_task(one(question, mode))
        except BaseException as exc:
            error = exc.exceptions[0] if isinstance(exc, BaseExceptionGroup) else exc
            self.store.finish_study(run_id, None, error=f"{type(error).__name__}: {error}")
            self._write_answers(out, answers, scores)
            if error is exc:
                raise
            raise error from None
        report = build_report(
            scores,
            questions,
            run_id=run_id,
            name=config.name,
            created_at=created_at,
            fake=fake,
            model=model,
            judge_model=judge_model,
        )
        self.store.finish_study(run_id, report)
        self._write_answers(out, answers, scores)
        (out / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
        (out / "report.md").write_text(render_markdown(report), encoding="utf-8")
        return report

    async def _answer(
        self,
        run_id: str,
        question: StudyQuestion,
        mode: Mode,
        budget: Budget,
        answers: list[ResearchResult],
    ) -> QuestionScore:
        started = time.perf_counter()
        result: ResearchResult | None = None
        try:
            result = await self.researcher.run(question.question, mode, budget=budget)
            self.store.save_research(result, study_run_id=run_id)
            answers.append(result)
            verdict = await self.judge.judge(question, result.answer)
        except Exception as exc:
            if stops_study(exc):
                raise
            return self._failed(question, mode, exc, result, time.perf_counter() - started)
        precision, recall = citation_scores(result.cited_chunk_ids, question.sources, self.corpus)
        return QuestionScore(
            question_id=question.id,
            mode=mode,
            dependency=question.dependency,
            fact_recall=fact_recall(result.answer, question.facts),
            facts_hit=fact_hits(result.answer, question.facts),
            judge=verdict,
            citation_precision=precision,
            citation_recall=recall,
            cited=len(result.cited_chunk_ids),
            supported_rate=result.supported_rate,
            usage=result.usage,
            latency_s=result.latency_s,
            run_id=result.run_id,
            error=result.error,
        )

    @staticmethod
    def _failed(
        question: StudyQuestion,
        mode: Mode,
        exc: Exception,
        result: ResearchResult | None,
        elapsed_s: float,
    ) -> QuestionScore:
        error = f"{type(exc).__name__}: {exc}"
        return QuestionScore(
            question_id=question.id,
            mode=mode,
            dependency=question.dependency,
            fact_recall=0.0,
            facts_hit=[],
            judge=JudgeVerdict(label="incorrect", reason=f"Not graded: {error}", fake=False),
            citation_precision=None,
            citation_recall=0.0,
            cited=0,
            supported_rate=None,
            usage=result.usage if result else Usage(),
            latency_s=result.latency_s if result else elapsed_s,
            run_id=result.run_id if result else "",
            error=error,
        )

    @staticmethod
    def _write_answers(
        out: Path, answers: list[ResearchResult], scores: list[QuestionScore]
    ) -> None:
        _write_jsonl(out / "answers.jsonl", sorted(answers, key=lambda r: (r.question, r.mode)))
        _write_jsonl(out / "scores.jsonl", sorted(scores, key=lambda s: (s.question_id, s.mode)))
