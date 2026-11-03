"""Real Azure calls. Opt-in only (`uv run pytest --live -m live`); each run spends exactly one
call against the project's ledger, on top of what it already shows. Never part of `make test`."""

import asyncio

import pytest

from app.config import Settings
from app.core.llm.budget import CallBudget
from app.core.llm.models import ModelFactory, Role
from app.core.llm.smoke import smoke

pytestmark = pytest.mark.live


def test_lead_deployment_answers() -> None:
    base = Settings(llm_provider="azure")
    used = CallBudget(0, base.ledger_path).status().calls_used
    settings = Settings(llm_provider="azure", hard_limit=used + 1)
    models = ModelFactory(settings, CallBudget(settings.hard_limit, settings.ledger_path))
    result = asyncio.run(smoke(models, Role.LEAD))
    assert result.reply.strip().lower().startswith("ready")
    assert result.calls_used == used + 1
