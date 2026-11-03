"""Runs the single- vs multi-agent study: every selected question through every arm, then scores,
the report and its files.

Files written to `results_dir/study/<run_id>/` (complete on their own, so a run made elsewhere can
be imported from them): `config.json`, `answers.jsonl` (one ResearchResult per line),
`scores.jsonl` (one QuestionScore per line), `report.json` and `report.md`.

Every run is also an experiment log in `runs_dir/single-vs-multi/<run_id>/` (runlog,
ENGINEERING.md §11): each model call, real or fake, as a call record tagged with its question and
arm, and each answer as an item record with its metrics and judge verdict.

An exception from one answer becomes a score with `error` and an "incorrect" verdict. Running out
of real calls (BudgetExceededError) or a provider stop (ProviderStoppedError) ends the whole
study: it is marked failed, the scores so far are kept, and the error is raised again.
"""

import asyncio
import hashlib
import time
from collections.abc import Sequence
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from pydantic import BaseModel
from runlog import SCHEMA_VERSION, DatasetInfo, ItemRecord, ModelRef, Run, Tokens, start_run
from runlog import Budget as LedgerBudget
from runlog import JudgeVerdict as LoggedVerdict

from app.config import ROOT, Settings
from app.core.llm.budget import BudgetExceededError, ProviderStoppedError
from app.core.llm.calllog import CallScope, call_scope
from app.core.llm.models import Role
from app.core.retrieval.base import CorpusReader
from app.core.run_store import RunStore
from app.core.secret_scan import env_secrets
from app.core.study.judge import Judge
from app.core.study.metrics import citation_scores, fact_hits, fact_recall
from app.core.study.questions import load_questions, resolve_sources, select_questions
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

EXPERIMENT = "single-vs-multi"
JUDGE_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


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
        run_id = str(uuid4())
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
            questions, problems = resolve_sources(questions, self.corpus)
            if problems:  # citation recall needs every gold passage's words
                raise ValueError(f"{len(problems)} gold source(s) unresolved: {problems[0]}")
            semaphore = asyncio.Semaphore(config.concurrency)
            with self._start_log(run_id, run_file, questions) as log:

                async def one(question: StudyQuestion, mode: Mode) -> None:
                    async with semaphore:
                        with call_scope(log, item_id=question.id, arm=mode.value) as scope:
                            score, result, judge_call = await self._answer(
                                run_id, question, mode, config.budget, answers, scope
                            )
                    self.store.save_score(run_id, score)
                    scores.append(score)
                    log.log(
                        "info",
                        "item_scored",
                        item_id=question.id,
                        arm=mode.value,
                        judge=score.judge.label,
                        calls=len(scope.call_ids),
                        error=score.error,
                    )
                    log.add_item(
                        study_item(
                            question,
                            mode,
                            score,
                            result,
                            len(scope.call_ids),
                            scope.tokens,
                            judge_call,
                        )
                    )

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

    def _start_log(
        self, run_id: str, run_file: "StudyRunFile", questions: Sequence[StudyQuestion]
    ) -> "AbstractContextManager[Run]":
        models = self.judge.models
        files = sorted(self.settings.questions_dir.glob("*.jsonl"))
        digest = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()
        ledger = models.budget
        return start_run(
            root=self.settings.runs_dir,
            project="06-deep-research-agents",
            experiment=EXPERIMENT,
            run_id=run_id,
            config={
                "study": run_file.model_dump(mode="json"),
                "settings": self.settings.model_dump(mode="json"),
            },
            seed=0,
            dataset=DatasetInfo(
                name="dra-questions",
                version="+".join(f.stem for f in files),
                sha256=digest,
                item_count=len(questions),
            ),
            models={
                role.value: ModelRef(
                    provider=self.settings.llm_provider,
                    deployment=models.deployment(role),
                    model=models.model_name(role),
                )
                for role in Role
            },
            budget=LedgerBudget(
                hard_limit=self.settings.hard_limit,
                ledger_path=_relative(ledger.path),
                ledger_before=ledger.status().calls_used,
                note="fake LLM: no paid calls" if models.fake else None,
            ),
            ledger_after=lambda: ledger.status().calls_used,
            secrets=[s.decode() for s in env_secrets(self.settings.azure_env_file)],
            log_payloads=self.settings.log_payloads,
            deltas=[(Mode.MULTI.value, Mode.SINGLE.value)],
        )

    async def _answer(
        self,
        run_id: str,
        question: StudyQuestion,
        mode: Mode,
        budget: Budget,
        answers: list[ResearchResult],
        scope: CallScope,
    ) -> tuple[QuestionScore, ResearchResult | None, str | None]:
        """The score, the answer (None if it failed) and the judge's call id."""
        started = time.perf_counter()
        result: ResearchResult | None = None
        judge_call: str | None = None
        try:
            result = await self.researcher.run(question.question, mode, budget=budget)
            self.store.save_research(result, study_run_id=run_id)
            answers.append(result)
            before = len(scope.call_ids)
            verdict = await self.judge.judge(question, result.answer)
            judge_call = next(iter(scope.call_ids[before:]), None)
        except Exception as exc:
            if stops_study(exc):
                raise
            failed = self._failed(question, mode, exc, result, time.perf_counter() - started)
            return failed, result, judge_call
        precision, recall = citation_scores(result.cited_chunk_ids, question.sources, self.corpus)
        score = QuestionScore(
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
        return score, result, judge_call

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


def _relative(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def study_item(
    question: StudyQuestion,
    mode: Mode,
    score: QuestionScore,
    result: ResearchResult | None,
    n_calls: int,
    tokens: Tokens,
    judge_call: str | None,
) -> ItemRecord:
    return ItemRecord(
        schema_version=SCHEMA_VERSION,
        item_id=question.id,
        arm=mode.value,
        input=question.question,
        reference=question.gold_answer,
        output=result.answer if result else None,
        citations=result.cited_chunk_ids if result else [],
        metrics={
            "correct": score.correct,
            "judge_score": JUDGE_SCORE[score.judge.label],
            "fact_recall": score.fact_recall,
            "citation_precision": score.citation_precision,
            "citation_recall": score.citation_recall,
            "supported_rate": score.supported_rate,
            "claims": len(result.claims) if result else 0,
            "budget_exhausted": result.budget_exhausted if result else False,
        },
        judge=LoggedVerdict(
            verdict=score.judge.label,
            score=JUDGE_SCORE[score.judge.label],
            rationale=score.judge.reason,
            call_id=judge_call,
        ),
        n_calls=n_calls,
        tokens=tokens,
        latency_ms=score.latency_s * 1000,
        error=score.error,
    )
