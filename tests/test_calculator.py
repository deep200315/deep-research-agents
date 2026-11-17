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
