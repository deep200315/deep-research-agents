"""The calculator and its prompt rules are offered only to questions that ask for arithmetic."""

import pytest

from app.core.agents import prompts
from app.core.agents.text import asks_calculation

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "question",
    [
        "Calculate the remaining headroom for an AIF in USD million.",
        "What is the total of the two penalties and the difference between them?",
        "Convert Rs 150 crore to USD.",
    ],
)
def test_calculation_questions_are_detected(question: str) -> None:
    assert asks_calculation(question)


@pytest.mark.parametrize(
    "question",
    [
        "Which MPC meeting first raised the repo rate?",
        "Net worth is to be computed as per an earlier circular; which one?",
        "What thresholds identify the beneficial owner of a company?",
    ],
)
def test_other_questions_are_not(question: str) -> None:
    assert not asks_calculation(question)


def test_calculator_rules_follow_the_flag() -> None:
    assert "calculate(" not in prompts.single_instructions(3, 5, 8)
    assert "lakh" not in prompts.subagent_instructions()
    assert "calculate(" in prompts.single_instructions(3, 5, 8, calculate=True)
    assert "lakh" in prompts.subagent_instructions(calculate=True)
    assert "item by item" in prompts.single_instructions(3, 5, 8)
