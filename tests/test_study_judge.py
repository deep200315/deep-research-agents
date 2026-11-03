import asyncio
from pathlib import Path

import pytest

from app.config import Settings
from app.core.llm.budget import BudgetExceededError, CallBudget
from app.core.llm.models import ModelFactory
from app.core.study.judge import Judge
from app.schemas.study import Dependency, GoldFact, GoldSource, StudyQuestion

pytestmark = pytest.mark.unit

QUESTION = StudyQuestion(
    id="q001",
    question="What is the limit and the period for small accounts?",
    dependency=Dependency.INDEPENDENT,
    topic="kyc",
    subquestions=["What is the limit?", "What is the period?"],
    gold_answer="Rs. 50,000 in a year, for twelve months.",
    facts=[
        GoldFact(statement="Rs. 50,000", any_of=["Rs. 50,000", "50000"]),
        GoldFact(statement="twelve months", any_of=["twelve months", "12 months"]),
        GoldFact(statement="in a year", any_of=["in a year", "per year"]),
    ],
    sources=[GoldSource(doc_id="rbi-kyc", passage="a gold passage of twenty chars")],
)


def judge_for(tmp_path: Path, **settings: object) -> Judge:
    config = Settings.model_validate({"data_dir": tmp_path, "hard_limit": 0, **settings})
    return Judge(ModelFactory(config, CallBudget(config.hard_limit, config.ledger_path)))


@pytest.mark.parametrize(
    ("answer", "label"),
    [
        ("Up to ₹50,000 per year, for 12 months.", "correct"),
        ("Up to INR 50,000 per year.", "partial"),
        ("Up to Rs 50,000.", "incorrect"),
        ("   ", "incorrect"),
    ],
)
def test_fake_judge_grades_on_fact_recall(tmp_path: Path, answer: str, label: str) -> None:
    verdict = asyncio.run(judge_for(tmp_path, llm_provider="fake").judge(QUESTION, answer))
    assert verdict.label == label
    assert verdict.fake


def test_fake_judge_runs_through_the_model(tmp_path: Path) -> None:
    judge = judge_for(tmp_path, llm_provider="fake")
    verdict = asyncio.run(judge.judge(QUESTION, "₹50,000 per year"))
    assert verdict.reason == "Rule-based: 2 of 3 gold facts found."
    assert judge.model_name == "fake-judge"


def test_real_judge_spends_hard_limit(tmp_path: Path) -> None:
    judge = judge_for(
        tmp_path, llm_provider="openai", llm_base_url="http://127.0.0.1:9/v1", llm_model="m"
    )
    with pytest.raises(BudgetExceededError):
        asyncio.run(judge.judge(QUESTION, "Rs. 50,000 per year for 12 months."))
    assert not judge.models.fake
