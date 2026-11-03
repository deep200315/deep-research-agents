"""A connectivity check that spends exactly one real call (one HTTP request, no retries), logged
as a runlog run of its own (experiment `smoke`)."""

from pydantic import BaseModel, ConfigDict
from runlog import SCHEMA_VERSION, ItemRecord, ModelRef, start_run
from runlog import Budget as LedgerBudget

from app.config import ROOT
from app.core.llm.calllog import call_scope, recorded_call
from app.core.llm.models import ModelFactory, Role
from app.core.secret_scan import env_secrets

PROMPT = "Reply with the single word: ready"


class SmokeResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Role
    model: str
    reply: str
    input_tokens: int | None
    output_tokens: int | None
    calls_used: int
    hard_limit: int
    run_dir: str | None = None


async def smoke(models: ModelFactory, role: Role) -> SmokeResult:
    if models.fake:
        raise RuntimeError("the smoke test needs a real provider (DRA_LLM_PROVIDER=azure|openai)")
    client = models.client(role)
    deployment = models.endpoint(role).deployment
    async with (
        client,
        recorded_call(
            role=role.value,
            provider=models.settings.llm_provider,
            deployment=deployment,
            real=True,
            budget=models.budget,
        ),
    ):
        response = await client.chat.completions.create(
            model=deployment, messages=[{"role": "user", "content": PROMPT}]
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


async def logged_smoke(models: ModelFactory, role: Role) -> SmokeResult:
    """`smoke`, recorded in `runs/smoke/<run_id>/` with its call and its reply."""
    settings = models.settings
    ledger = models.budget
    deployment = models.endpoint(role).deployment
    with start_run(
        root=settings.runs_dir,
        project="06-deep-research-agents",
        experiment="smoke",
        config={"role": role.value, "prompt": PROMPT},
        models={
            role.value: ModelRef(
                provider=settings.llm_provider, deployment=deployment, model=models.model_name(role)
            )
        },
        budget=LedgerBudget(
            hard_limit=settings.hard_limit,
            ledger_path=str(ledger.path.relative_to(ROOT))
            if ledger.path.is_relative_to(ROOT)
            else str(ledger.path),
            ledger_before=ledger.status().calls_used,
        ),
        ledger_after=lambda: ledger.status().calls_used,
        secrets=[s.decode() for s in env_secrets(settings.azure_env_file)],
        log_payloads=settings.log_payloads,
    ) as run:
        with call_scope(run, item_id=f"smoke-{role.value}", arm=role.value) as scope:
            result = await smoke(models, role)
        run.add_item(
            ItemRecord(
                schema_version=SCHEMA_VERSION,
                item_id=f"smoke-{role.value}",
                arm=role.value,
                input=PROMPT,
                output=result.reply,
                metrics={"replied": result.reply.strip().lower().startswith("ready")},
                n_calls=len(scope.call_ids),
                tokens=scope.tokens,
            )
        )
        return result.model_copy(update={"run_dir": str(run.dir)})
