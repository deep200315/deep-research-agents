"""A connectivity check that spends exactly one real call (one HTTP request, no retries)."""

from pydantic import BaseModel, ConfigDict

from app.core.llm.models import ModelFactory, Role


class SmokeResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Role
    model: str
    reply: str
    input_tokens: int | None
    output_tokens: int | None
    calls_used: int
    hard_limit: int


async def smoke(models: ModelFactory, role: Role) -> SmokeResult:
    if models.fake:
        raise RuntimeError("the smoke test needs a real provider (DRA_LLM_PROVIDER=azure|openai)")
    client = models.client(role)
    async with client:
        response = await client.chat.completions.create(
            model=models.endpoint(role).deployment,
            messages=[{"role": "user", "content": "Reply with the single word: ready"}],
        )
    status = models.budget.status()
    return SmokeResult(
        role=role,
        model=models.model_name(role),
        reply=(response.choices[0].message.content or "")[:80],
        input_tokens=response.usage.prompt_tokens if response.usage else None,
        output_tokens=response.usage.completion_tokens if response.usage else None,
        calls_used=status.calls_used,
        hard_limit=status.hard_limit,
    )
