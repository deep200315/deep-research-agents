import asyncio
import json
from pathlib import Path

import httpx2
import pytest
from runlog.core.validate import validate_run

from app.config import Settings
from app.core.llm.azure import AzureConfigError, AzureEndpoints
from app.core.llm.budget import BudgetExceededError, CallBudget
from app.core.llm.models import ModelFactory, Role
from app.core.llm.smoke import logged_smoke, smoke

pytestmark = pytest.mark.unit

# Made-up values in a temp file: tests never read the owner's real endpoints file.
ENV = """\
AZURE_DEEPSEEK_BASE_URL=https://deepseek.test/openai/v1
AZURE_DEEPSEEK_API_KEY=test-key-ds
AZURE_DEEPSEEK_DEPLOYMENT=deepseek-dep
AZURE_GPT4O_BASE_URL=https://gpt4o.test/openai/v1
AZURE_GPT4O_API_KEY=test-key-gpt4o
AZURE_GPT4O_DEPLOYMENT=gpt4o-dep
AZURE_GPT6_BASE_URL=https://gpt6.test/openai/v1
AZURE_GPT6_API_KEY=test-key-gpt6
AZURE_LUNA_DEPLOYMENT=luna-dep
AZURE_SOL_DEPLOYMENT=sol-dep
UNRELATED_PROJECT_VAR=ignored
"""


def _settings(tmp_path: Path, hard_limit: int, env: str = ENV) -> Settings:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / ".env.azure"
    path.write_text(env)
    return Settings(
        data_dir=tmp_path,
        llm_provider="azure",
        azure_env_file=path,
        azure_judge="gpt-6.1-sol",
        hard_limit=hard_limit,
    )


def test_endpoints_map_models_to_variables(tmp_path: Path) -> None:
    (tmp_path / "e").write_text(ENV)
    endpoints = AzureEndpoints.load(tmp_path / "e")
    sol = endpoints.endpoint("gpt-6.1-sol")
    assert (sol.base_url, sol.deployment) == ("https://gpt6.test/openai/v1", "sol-dep")
    assert endpoints.endpoint("gpt-6-luna").deployment == "luna-dep"
    assert endpoints.endpoint("deepseek-v4-pro").api_key.get_secret_value() == "test-key-ds"
    assert "test-key" not in repr(endpoints)


def test_missing_variables_are_named_not_shown(tmp_path: Path) -> None:
    (tmp_path / "e").write_text("AZURE_GPT4O_API_KEY=secret-value\n")
    with pytest.raises(AzureConfigError, match="AZURE_GPT4O_BASE_URL") as error:
        AzureEndpoints.load(tmp_path / "e").endpoint("gpt-4o")
    assert "secret-value" not in str(error.value)


def test_roles_use_their_deployments(tmp_path: Path) -> None:
    settings = _settings(tmp_path, 0)
    models = ModelFactory(settings, CallBudget(0, settings.ledger_path))
    assert models.model_name(Role.LEAD) == "gpt-4o"
    assert models.model_name(Role.JUDGE) == "gpt-6.1-sol"
    assert models.endpoint(Role.JUDGE).deployment == "sol-dep"


def _chat_reply(request: httpx2.Request) -> httpx2.Response:
    assert request.url.path == "/openai/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer test-key-gpt4o"
    assert json.loads(request.content)["model"] == "gpt4o-dep"
    return httpx2.Response(
        200,
        json={
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt4o-dep",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ready"},
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13},
        },
    )


def test_smoke_spends_exactly_one_call(tmp_path: Path) -> None:
    sent: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return _chat_reply(request)

    settings = _settings(tmp_path, 1)
    budget = CallBudget(settings.hard_limit, settings.ledger_path)
    models = ModelFactory(settings, budget, transport=httpx2.MockTransport(handler))
    result = asyncio.run(smoke(models, Role.LEAD))
    assert (result.reply, result.calls_used, result.hard_limit) == ("ready", 1, 1)
    assert len(sent) == 1
    # The ledger keeps the count: a second smoke test is refused before anything is sent.
    with pytest.raises(BudgetExceededError):
        asyncio.run(
            smoke(
                ModelFactory(settings, budget, transport=httpx2.MockTransport(handler)), Role.LEAD
            )
        )
    assert len(sent) == 1


def test_zero_limit_sends_nothing(tmp_path: Path) -> None:
    sent: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return _chat_reply(request)

    settings = _settings(tmp_path, 0)
    models = ModelFactory(
        settings, CallBudget(0, settings.ledger_path), transport=httpx2.MockTransport(handler)
    )
    with pytest.raises(BudgetExceededError):
        asyncio.run(smoke(models, Role.LEAD))
    assert sent == []


def test_logged_smoke_writes_a_valid_run(tmp_path: Path) -> None:
    settings = _settings(tmp_path / "data", 1)
    models = ModelFactory(
        settings,
        CallBudget(settings.hard_limit, settings.ledger_path),
        transport=httpx2.MockTransport(_chat_reply),
    )
    result = asyncio.run(logged_smoke(models, Role.LEAD))
    assert result.run_dir is not None
    run_dir = Path(result.run_dir)
    assert validate_run(run_dir, secrets=["test-key-gpt4o"]).errors == []
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert (manifest["budget"]["ledger_before"], manifest["budget"]["ledger_after"]) == (0, 1)
    [call] = [json.loads(line) for line in (run_dir / "calls.jsonl").read_text().splitlines()]
    assert (call["real"], call["ledger_seq"], call["http_status"]) == (True, 1, 200)
    assert call["tokens"]["input"] == 12
