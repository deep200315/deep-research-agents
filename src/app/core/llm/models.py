"""The one place that hands out models. Fake by default; real calls go through a budgeted client.

Each agent module passes its own fake behaviour (a PydanticAI `FunctionDef`). With
`DRA_LLM_PROVIDER=fake` the agent gets a `FunctionModel` running that behaviour; with `openai` or
`azure` it gets an OpenAI-compatible chat model whose HTTP transport spends one HARD_LIMIT call per
request.
"""

import asyncio
import json
from enum import StrEnum
from typing import Any

import httpx2
from openai import AsyncOpenAI
from pydantic import SecretStr
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.function import FunctionDef, FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings
from pydantic_core import to_jsonable_python
from runlog import Tokens
from runlog.core.usage import request_id, tokens_from_chat

from app.config import Settings
from app.core.llm.azure import AzureEndpoints, Endpoint
from app.core.llm.budget import CallBudget
from app.core.llm.calllog import http_facts, recorded_call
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
        facts = http_facts.get()
        if facts is not None and facts.ledger_index is not None and not facts.sent:
            index = facts.ledger_index  # reserved by the call record that is open
        else:
            index = self.budget.reserve(self.purpose, self.model)
        if facts is not None:
            facts.sent = True
            facts.request_body = _json_or_text(request.content)
        response = await self.inner.handle_async_request(request)
        if facts is not None:
            await response.aread()
            facts.status = response.status_code
            facts.request_id = request_id(response.headers)
            facts.rate_limit = {
                name.removeprefix("x-ratelimit-").replace("-", "_"): value
                for name, value in response.headers.items()
                if name.lower().startswith("x-ratelimit-remaining")
            }
            facts.response_body = _json_or_text(response.content)
            if isinstance(facts.response_body, dict):
                facts.fingerprint = facts.response_body.get("system_fingerprint")
            if response.status_code == 200:
                try:
                    facts.tokens = tokens_from_chat(facts.response_body)
                except ValueError as error:
                    facts.usage_error = str(error)
        self.budget.record_status(index, response.status_code)
        return response

    async def aclose(self) -> None:
        await self.inner.aclose()


def _json_or_text(content: bytes) -> Any:
    try:
        return json.loads(content)
    except ValueError:
        return content.decode("utf-8", errors="replace")


class LoggedModel(WrapperModel):
    """Records each request as one runlog call whenever a call scope is open."""

    def __init__(
        self,
        wrapped: Model,
        *,
        role: Role,
        provider: str,
        deployment: str,
        real: bool,
        budget: CallBudget,
        gate: asyncio.Semaphore | None = None,
    ) -> None:
        super().__init__(wrapped)
        self.role = role
        self.provider_name = provider
        self.deployment = deployment
        self.real = real
        self.budget = budget
        self.gate = gate

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        if self.gate is None:
            return await self._request(messages, model_settings, model_request_parameters)
        async with self.gate:  # wait for a slot before the ledger is touched
            return await self._request(messages, model_settings, model_request_parameters)

    async def _request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        async with recorded_call(
            role=self.role.value,
            provider=self.provider_name,
            deployment=self.deployment,
            real=self.real,
            budget=self.budget,
        ) as handle:
            response = await super().request(messages, model_settings, model_request_parameters)
            if handle is not None:
                usage = response.usage
                handle.fallback_tokens = Tokens(
                    input=usage.input_tokens, output=usage.output_tokens
                )
                handle.fallback_request = to_jsonable_python(messages, fallback=str)
                handle.fallback_response = to_jsonable_python(response, fallback=str)
            return response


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
        self._gates: dict[str, asyncio.Semaphore] = {}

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
        secret = endpoint.api_key.get_secret_value()
        return AsyncOpenAI(
            base_url=endpoint.base_url,
            api_key=secret,
            max_retries=0,  # a retry would be another paid call; the budget decides, not the SDK
            timeout=self.settings.llm_timeout_s,
            http_client=httpx2.AsyncClient(
                transport=BudgetedTransport(
                    self.budget, role.value, self.model_name(role), inner=self._transport
                )
            ),
        )

    def deployment(self, role: Role) -> str:
        """The name requests go to: the Azure deployment, the served model, or the fake's name."""
        return self.model_name(role) if self.fake else self.endpoint(role).deployment

    def model(self, role: Role, fake: FunctionDef) -> Model:
        inner: Model
        if self.fake:
            inner = FunctionModel(fake, model_name=self.model_name(role))
        else:
            inner = OpenAIChatModel(
                self.deployment(role),
                provider=OpenAIProvider(openai_client=self.client(role)),
                settings=ModelSettings(
                    temperature=self.settings.llm_temperature,
                    **(
                        {"seed": self.settings.llm_seed}
                        if self.settings.llm_seed is not None
                        else {}
                    ),
                ),
            )
        deployment = self.deployment(role)
        gate = None
        if not self.fake:
            gate = self._gates.setdefault(deployment, asyncio.Semaphore(self.settings.max_inflight))
        return LoggedModel(
            inner,
            role=role,
            provider=self.settings.llm_provider,
            deployment=deployment,
            real=not self.fake,
            budget=self.budget,
            gate=gate,
        )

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
