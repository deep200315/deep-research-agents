"""The one place that hands out models. Fake by default; real calls go through a budgeted client.

Each agent module passes its own fake behaviour (a PydanticAI `FunctionDef`). With
`DRA_LLM_PROVIDER=fake` the agent gets a `FunctionModel` running that behaviour; with `openai` or
`azure` it gets an OpenAI-compatible chat model whose HTTP transport spends one HARD_LIMIT call per
request.
"""

from enum import StrEnum

import httpx2
from openai import AsyncOpenAI
from pydantic import SecretStr
from pydantic_ai.models import Model
from pydantic_ai.models.function import FunctionDef, FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from app.config import Settings
from app.core.llm.azure import AzureEndpoints, Endpoint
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
    def __init__(
        self,
        settings: Settings,
        budget: CallBudget,
        *,
        transport: httpx2.AsyncBaseTransport | None = None,  # tests only
    ) -> None:
        self.settings = settings
        self.budget = budget
        self._transport = transport
        self._azure: AzureEndpoints | None = None

    @property
    def fake(self) -> bool:
        return self.settings.fake

    def model_name(self, role: Role) -> str:
        s = self.settings
        if s.llm_provider == "fake":
            return f"fake-{role.value}"
        if s.llm_provider == "azure":
            name: str = getattr(s, f"azure_{role.value}")
            return name
        if role == Role.JUDGE and s.judge_model:
            return s.judge_model
        return s.llm_model

    def endpoint(self, role: Role) -> Endpoint:
        s = self.settings
        if s.llm_provider == "azure":
            if self._azure is None:
                self._azure = AzureEndpoints.load(s.azure_env_file)
            return self._azure.endpoint(getattr(s, f"azure_{role.value}"))
        if s.llm_provider == "openai" and s.llm_base_url:
            return Endpoint(
                base_url=s.llm_base_url,
                api_key=s.llm_api_key or SecretStr("unused"),
                deployment=self.model_name(role),
            )
        raise RuntimeError("the fake provider has no endpoint")

    def client(self, role: Role) -> AsyncOpenAI:
        """A budgeted OpenAI-compatible client for this role's endpoint."""
        endpoint = self.endpoint(role)
        return AsyncOpenAI(
            base_url=endpoint.base_url,
            api_key=endpoint.api_key.get_secret_value(),
            max_retries=0,  # a retry would be another paid call; the budget decides, not the SDK
            timeout=self.settings.llm_timeout_s,
            http_client=httpx2.AsyncClient(
                transport=BudgetedTransport(
                    self.budget, role.value, self.model_name(role), inner=self._transport
                )
            ),
        )

    def model(self, role: Role, fake: FunctionDef) -> Model:
        if self.fake:
            return FunctionModel(fake, model_name=self.model_name(role))
        deployment = self.endpoint(role).deployment
        return OpenAIChatModel(deployment, provider=OpenAIProvider(openai_client=self.client(role)))

    def cost(self, input_tokens: int, output_tokens: int, role: Role | None = None) -> float:
        s = self.settings
        price_in, price_out = s.usd_per_m_input, s.usd_per_m_output
        if role is not None and self.model_name(role) in s.model_prices:
            price_in, price_out = s.model_prices[self.model_name(role)]
        return (input_tokens * price_in + output_tokens * price_out) / 1e6

    def usage(
        self,
        *,
        requests: int,
        tool_calls: int,
        input_tokens: int,
        output_tokens: int,
        role: Role | None = None,
    ) -> Usage:
        return Usage(
            requests=requests,
            tool_calls=tool_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=self.cost(input_tokens, output_tokens, role),
        )
