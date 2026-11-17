"""The agents' calculator: exact arithmetic, and nothing else can run."""

import asyncio
from decimal import Decimal
from pathlib import Path

import pytest

from app.core.agents.calculator import MAX_CHARS, CalcError, evaluate, render
from app.schemas.research import Calculation, Mode

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1500 - 18 - 10", "1,472"),
        ("150 / 84", "1.785714"),
        ("800 * 25%", "200"),
        ("1,500 * 84", "126,000"),
        ("(800 - 150) * 0.25", "162.5"),
        ("2 ** 10", "1,024"),
        ("7 % 3", "1"),
        ("-(5 - 8)", "3"),
        ("0.1 + 0.2", "0.3"),
    ],
)
def test_arithmetic_is_exact(expression: str, expected: str) -> None:
    assert render(evaluate(expression)) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('x')",
        "open('f')",
        "a + 1",
        "(1).real",
        "'5' * 3",
        "2 ** 100",
        "2 ** 0.5",
        "1 / 0",
        "",
        "1 +",
        "x" * (MAX_CHARS + 1),
    ],
)
def test_anything_but_arithmetic_is_refused(expression: str) -> None:
    with pytest.raises(CalcError):
        evaluate(expression)


def test_the_answer_lists_its_calculations(tmp_path: Path) -> None:
    from tests.test_agents_fixtures import make_service
    from tests.test_agents_single import QUESTION

    service, _, _, _ = make_service(tmp_path)
    result = asyncio.run(service.run(QUESTION, Mode.SINGLE))
    calc = Calculation(label="headroom", expression="1500 - 28", result="1,472")
    shown = result.model_copy(update={"calculations": [calc]}).answer
    assert shown.endswith("Worked out with the calculator: headroom: 1500 - 28 = 1,472.")
    assert result.answer in shown  # the claims come first, unchanged
    assert Decimal("1472") == evaluate("1500 - 28")


def test_only_sourced_numbers_may_be_used() -> None:
    from app.core.agents.calculator import numbers_in, unsourced

    question = "The AIF has a corpus of Rs 800 crore and invested $18 million; Rs 84/USD."
    passage = "subject to overall limit of USD 1500 million (combined limit for AIFs and VCFs)"
    allowed = numbers_in(question) | numbers_in(passage)
    assert unsourced("800 * 10000000 / 84", allowed) == []  # question numbers and a unit constant
    assert unsourced("1,500 - 18", allowed) == []
    assert unsourced("800 * 0.25", allowed) == ["0.25"]  # an invented 25% limit is refused
    assert unsourced("95.24 - 18", numbers_in(question)) == ["95.24"]
