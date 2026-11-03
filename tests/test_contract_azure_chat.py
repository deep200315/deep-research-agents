"""Contract tests for the Azure AI Foundry chat-completions interface (`/openai/v1`).

What we send (request shapes) and what we accept back (response, rate-limit and content-filter
shapes), through the same budgeted client the real runs use. No network: a mock transport answers.
"""

import asyncio
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo

from app.config import Settings
from app.core.llm.budget import CallBudget, ProviderStoppedError
from app.core.llm.models import ModelFactory, Role
from app.core.llm.smoke import smoke
from app.core.study.judge import Judge
from app.core.study_service import stops_study
from app.schemas.study import Dependency, GoldFact, GoldSource, StudyQuestion

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).parent / "fixtures" / "azure"
ENV = """\
AZURE_GPT4O_BASE_URL=https://gpt4o.test/openai/v1
AZURE_GPT4O_API_KEY=test-key-gpt4o
AZURE_GPT4O_DEPLOYMENT=gpt4o-dep
AZURE_DEEPSEEK_BASE_URL=https://deepseek.test/openai/v1
AZURE_DEEPSEEK_API_KEY=test-key-ds
AZURE_DEEPSEEK_DEPLOYMENT=deepseek-dep
"""
QUESTION = StudyQuestion(
    id="q001",
    question="How often must KYC be updated for high-risk customers?",
    dependency=Dependency.INDEPENDENT,
    topic="rbi-kyc",
    subquestions=["high-risk periodicity"],
    gold_answer="At least once every two years.",
    facts=[GoldFact(statement="two years", any_of=["two years", "2 years"])],
    sources=[GoldSource(doc_id="rbi-md-kyc-2016", passage="at least once in every two years")],
)

Handler = Callable[[httpx2.Request], httpx2.Response]


def _factory(tmp_path: Path, handler: Handler, limit: int = 10) -> ModelFactory:
    (tmp_path / ".env.azure").write_text(ENV)
    settings = Settings(
        data_dir=tmp_path,
        llm_provider="azure",
        azure_env_file=tmp_path / ".env.azure",
        hard_limit=limit,
    )
    budget = CallBudget(limit, settings.ledger_path)
    return ModelFactory(settings, budget, transport=httpx2.MockTransport(handler))


def _completion(message: Mapping[str, object], finish: str = "stop") -> dict[str, Any]:
    body: dict[str, Any] = json.loads((FIXTURES / "chat_smoke_gpt4o.json").read_text())
    body["choices"] = [{"index": 0, "finish_reason": finish, "message": message}]
    return body


def _never_called(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    raise AssertionError("the real path must not run the fake")


def test_smoke_reply_from_the_recorded_shape(tmp_path: Path) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "POST"
        assert request.url.host == "gpt4o.test"
        assert request.url.path == "/openai/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key-gpt4o"
        assert "api-version" not in request.url.params
        body = json.loads(request.content)
        assert body == {
            "model": "gpt4o-dep",
            "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
        }
        return httpx2.Response(
            200, json=json.loads((FIXTURES / "chat_smoke_gpt4o.json").read_text())
        )

    models = _factory(tmp_path, handler)
    result = asyncio.run(smoke(models, Role.LEAD))
    assert (result.reply, result.input_tokens, result.output_tokens) == ("ready", 14, 1)
    assert models.budget.status().calls_used == 1


def _recorded(name: str) -> dict[str, Any]:
    body: dict[str, Any] = json.loads((FIXTURES / name).read_text())
    return body


def test_tool_turn_shapes_and_one_call_per_request(tmp_path: Path) -> None:
    bodies: list[dict[str, Any]] = []
    queries: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:  # the recorded gpt-4o reply: one web_search tool call
            return httpx2.Response(200, json=_recorded("chat_tool_call_gpt4o.json"))
        return httpx2.Response(200, json=_completion({"role": "assistant", "content": "done"}))

    models = _factory(tmp_path, handler)
    agent = Agent(models.model(Role.SUBAGENT, _never_called), instructions="Research.")

    @agent.tool_plain
    def web_search(query: str) -> str:
        """Search the corpus."""
        queries.append(query)
        return f"passages for {query}"

    assert asyncio.run(agent.run("How often is KYC updated?")).output == "done"
    first, second = bodies
    assert first["model"] == "gpt4o-dep"
    assert [m["role"] for m in first["messages"]] == ["system", "user"]
    [tool] = first["tools"]
    assert tool["type"] == "function"
    assert tool["function"]["name"] == "web_search"
    assert tool["function"]["parameters"]["required"] == ["query"]
    roles = [m["role"] for m in second["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    recorded_call = _recorded("chat_tool_call_gpt4o.json")["choices"][0]["message"]["tool_calls"][0]
    assert second["messages"][3]["tool_call_id"] == recorded_call["id"]
    assert queries == [json.loads(recorded_call["function"]["arguments"])["query"]]
    assert models.budget.status().calls_used == 2


def _judge_reply(content: str) -> Handler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        assert request.url.host == "deepseek.test"
        assert body["model"] == "deepseek-dep"
        assert "tools" not in body  # prompted JSON works on any chat model
        assert json.loads(body["messages"][-1]["content"])["question"] == QUESTION.question
        return httpx2.Response(200, json=_completion({"role": "assistant", "content": content}))

    return handler


@pytest.mark.parametrize(
    "content",
    [
        '{"label": "correct", "reason": "States two years."}',
        '```json\n{"label": "correct", "reason": "States two years."}\n```',
        json.loads((FIXTURES / "chat_judge_deepseek.json").read_text())["choices"][0]["message"][
            "content"
        ],
    ],
)
def test_judge_is_one_plain_chat_request(tmp_path: Path, content: str) -> None:
    """Includes the recorded DeepSeek reply's exact content (pretty-printed JSON)."""
    models = _factory(tmp_path, _judge_reply(content))
    verdict = asyncio.run(Judge(models).judge(QUESTION, "Every two years."))
    assert (verdict.label, verdict.fake) == ("correct", False)
    assert models.budget.status().calls_used == 1


def test_unparseable_judge_output_is_recorded_not_retried(tmp_path: Path) -> None:
    models = _factory(tmp_path, _judge_reply("I think it is right."))
    verdict = asyncio.run(Judge(models).judge(QUESTION, "Every two years."))
    assert verdict.label == "incorrect"
    assert verdict.reason.startswith("Judge output could not be parsed")
    assert models.budget.status().calls_used == 1


def test_rate_limit_stops_the_provider_for_good(tmp_path: Path) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        error = {"code": "429", "message": "Requests have exceeded the rate limit."}
        return httpx2.Response(429, json={"error": error}, headers={"retry-after": "10"})

    models = _factory(tmp_path, handler)
    with pytest.raises(Exception) as caught:
        asyncio.run(Judge(models).judge(QUESTION, "Every two years."))
    assert stops_study(caught.value)
    assert models.budget.status().stopped_reason == "HTTP 429"
    with pytest.raises(ProviderStoppedError):
        asyncio.run(smoke(models, Role.LEAD))
    assert models.budget.status().calls_used == 1


def test_content_filter_fails_one_answer_without_stopping(tmp_path: Path) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        error = {
            "code": "content_filter",
            "message": "The response was filtered.",
            "innererror": {"code": "ResponsibleAIPolicyViolation"},
        }
        return httpx2.Response(400, json={"error": error})

    models = _factory(tmp_path, handler)
    with pytest.raises(Exception) as caught:
        asyncio.run(Judge(models).judge(QUESTION, "Every two years."))
    assert not stops_study(caught.value)
    assert models.budget.status().stopped_reason is None


def test_the_ledger_caps_real_requests(tmp_path: Path) -> None:
    models = _factory(tmp_path, _judge_reply('{"label": "correct", "reason": "ok"}'), limit=1)
    asyncio.run(Judge(models).judge(QUESTION, "Every two years."))
    with pytest.raises(Exception) as caught:
        asyncio.run(Judge(models).judge(QUESTION, "Every two years."))
    assert stops_study(caught.value)
    assert models.budget.status().calls_used == 1


def test_real_requests_in_flight_are_capped_per_deployment(tmp_path: Path) -> None:
    in_flight = peak = 0

    async def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        for _ in range(5):  # yield to the other requests, so overlap would show
            await asyncio.sleep(0)
        in_flight -= 1
        return _judge_reply('{"label": "correct", "reason": "ok"}')(request)

    (tmp_path / ".env.azure").write_text(ENV)
    settings = Settings(
        data_dir=tmp_path,
        llm_provider="azure",
        azure_env_file=tmp_path / ".env.azure",
        hard_limit=10,
        max_inflight=2,
    )
    models = ModelFactory(
        settings, CallBudget(10, settings.ledger_path), transport=httpx2.MockTransport(handler)
    )
    judge = Judge(models)

    async def six() -> None:
        await asyncio.gather(*(judge.judge(QUESTION, "Every two years.") for _ in range(6)))

    asyncio.run(six())
    assert peak == 2
    assert models.budget.status().calls_used == 6
