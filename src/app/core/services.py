"""Wires the services together once, for the API and the CLI."""

from dataclasses import dataclass

import pydantic_ai

from app.config import Settings
from app.core.ask_service import AskService
from app.core.corpus.store import CorpusStore
from app.core.llm.budget import CallBudget
from app.core.llm.models import ModelFactory, Role
from app.core.research_service import ResearchService
from app.core.retrieval.index import load_toolbox
from app.core.run_store import RunStore
from app.core.study.judge import Judge
from app.core.study_service import StudyService
from app.core.tracing import Tracing
from app.db.session import Database
from app.schemas.api import BudgetStatus


@dataclass(frozen=True)
class Services:
    settings: Settings
    corpus: CorpusStore
    budget: CallBudget
    models: ModelFactory
    tracing: Tracing
    research: ResearchService
    ask: AskService
    study: StudyService
    runs: RunStore

    def budget_status(self) -> BudgetStatus:
        status = self.budget.status()
        return BudgetStatus(
            provider=self.settings.llm_provider,
            model=self.models.model_name(Role.LEAD),
            fake=self.models.fake,
            hard_limit=status.hard_limit,
            calls_used=status.calls_used,
            stopped_reason=status.stopped_reason,
        )


def build_services(settings: Settings) -> Services:
    # Our agents are already instrumented (core/tracing.py); keep the library's first-run banner
    # out of the CLI's output.
    pydantic_ai.BANNER_ENABLED = False
    runs = RunStore(Database(settings.database_url))
    corpus = CorpusStore(settings.corpus_dir)
    budget = CallBudget(settings.hard_limit, settings.ledger_path)
    models = ModelFactory(settings, budget)
    tracing = Tracing(settings)
    research = ResearchService(settings, load_toolbox(settings, corpus), models, tracing)
    return Services(
        settings=settings,
        corpus=corpus,
        budget=budget,
        models=models,
        tracing=tracing,
        research=research,
        ask=AskService(research, runs),
        study=StudyService(settings, research, Judge(models), corpus, runs),
        runs=runs,
    )
