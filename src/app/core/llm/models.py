"""The one place that hands out models. Fake by default; real calls go through a budgeted client.

Each agent module passes its own fake behaviour (a PydanticAI `FunctionDef`). With
`DRA_LLM_PROVIDER=fake` the agent gets a `FunctionModel` running that behaviour; with `openai` it
gets an OpenAI-compatible chat model whose HTTP transport spends one HARD_LIMIT call per request.
"""

from enum import StrEnum

import httpx2
from openai import AsyncOpenAI
from pydantic_ai.models import Model
from pydantic_ai.models.function import FunctionDef, FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from app.config import Settings
from app.core.llm.budget import CallBudget
from app.schemas.research import Usage


class Role(StrEnum):
    LEAD = "lead"
    SUBAGENT = "subagent"
    CITATION = "citation"
    SINGLE = "single"
    JUDGE = "judge"


class BudgetedTransport(httpx2.AsyncBaseTransport):
    """Counts every HTTP request against HARD_LIMIT before sending it; stops on 401/403/429."""

    def __init__(
        self,
        budget: CallBudget,
        purpose: str,
        model: str,
        inner: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self.budget = budget
        self.purpose = purpose
        self.model = model
        self.inner = inner or httpx2.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        index = self.budget.reserve(self.purpose, self.model)
        response = await self.inner.handle_async_request(request)
        self.budget.record_status(index, response.status_code)
        return response

    async def aclose(self) -> None:
        await self.inner.aclose()


class ModelFactory:
    def __init__(self, settings: Settings, budget: CallBudget) -> None:
        self.settings = settings
        self.budget = budget

    @property
    def fake(self) -> bool:
        return self.settings.fake

    def model_name(self, role: Role) -> str:
        if self.fake:
            return f"fake-{role.value}"
        if role == Role.JUDGE and self.settings.judge_model:
            return self.settings.judge_model
        return self.settings.llm_model

    def model(self, role: Role, fake: FunctionDef) -> Model:
        name = self.model_name(role)
        if self.fake:
            return FunctionModel(fake, model_name=name)
        api_key = self.settings.llm_api_key
        client = AsyncOpenAI(
            base_url=self.settings.llm_base_url,
            api_key=api_key.get_secret_value() if api_key else "unused",
            max_retries=0,  # a retry would be another paid call; the budget decides, not the SDK
            timeout=self.settings.llm_timeout_s,
            http_client=httpx2.AsyncClient(
                transport=BudgetedTransport(self.budget, role.value, name)
            ),
        )
        return OpenAIChatModel(name, provider=OpenAIProvider(openai_client=client))

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        s = self.settings
        return (input_tokens * s.usd_per_m_input + output_tokens * s.usd_per_m_output) / 1e6

    def usage(
        self, *, requests: int, tool_calls: int, input_tokens: int, output_tokens: int
    ) -> Usage:
        return Usage(
            requests=requests,
            tool_calls=tool_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=self.cost(input_tokens, output_tokens),
        )
