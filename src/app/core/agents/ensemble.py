"""The ensemble single agent: several independent attempts, merged into one answer.

Measured offline on saved runs: one attempt holds 68% of the gold facts and has every fact in 38% of
the questions; the union of the answers of 2 attempts holds 82% (52%), of 3 attempts 87% (61%), of 4
attempts 90% (67%). Each attempt misses different facts, because the model's choices vary between
runs. Here K attempts run in parallel with different seeds and their claims are merged: a claim that
repeats an earlier one is dropped, and so is one that disagrees with it on a number (the earlier
attempt wins). The merged claims then go through the one citation check, so a wrong claim needs
a passage that states it.
"""

import asyncio
from dataclasses import replace

from pydantic_ai.settings import ModelSettings

from app.core.agents.context import Allowance, Outcome, RunState, to_claims
from app.core.agents.outputs import DraftClaim
from app.core.agents.rescue import figures
from app.core.agents.single import run_single
from app.core.agents.text import overlap
from app.schemas.research import Budget, Claim, Usage

ENSEMBLE_MAX_CLAIMS = 12
SAME_AT = 0.8  # of one claim's words in the other, both ways: the same statement
TOPIC_AT = 0.6  # that much shared, but different numbers: the same topic, a conflict


def scaled(budget: Budget, k: int) -> Budget:
    """Every attempt gets the one-shot budget."""
    return Budget(
        max_requests=budget.max_requests * k,
        max_tool_calls=budget.max_tool_calls * k,
        max_tokens=budget.max_tokens * k,
    )


def merge_attempts(attempts: list[list[Claim]]) -> list[Claim]:
    """Claims of all attempts, in order, without repeats or numeric conflicts, at most 12."""
    kept: list[Claim] = []
    for claims in attempts:
        for claim in claims:
            if len(kept) >= ENSEMBLE_MAX_CLAIMS:
                return kept
            same = any(
                overlap(claim.text, k.text) >= SAME_AT and overlap(k.text, claim.text) >= SAME_AT
                for k in kept
            )
            conflict = any(
                overlap(claim.text, k.text) >= TOPIC_AT
                and overlap(k.text, claim.text) >= TOPIC_AT
                and figures(claim.text) != figures(k.text)
                for k in kept
            )
            if not same and not conflict:
                kept.append(claim.model_copy(update={"id": f"c{len(kept) + 1}"}))
    return kept


async def run_ensemble(state: RunState, allowance: Allowance) -> Outcome:
    s = state.settings
    k = s.ensemble_k
    share = allowance.split(k)

    async def attempt(j: int) -> tuple[Outcome, bool]:
        sampling = ModelSettings(temperature=s.ensemble_temperature, seed=s.ensemble_seed + j)
        mine = replace(state, sampling=sampling, exhausted=False)
        return await run_single(mine, share), mine.exhausted

    results = await asyncio.gather(*(attempt(j) for j in range(k)))
    state.exhausted = any(exhausted for _, exhausted in results)
    merged = merge_attempts([o.claims for o, _ in results])
    drafts = [DraftClaim(text=c.text, chunk_ids=[x.chunk_id for x in c.citations]) for c in merged]
    claims = to_claims(drafts, state.retrieved, cap=ENSEMBLE_MAX_CLAIMS)
    usage = Usage()
    for o, _ in results:
        usage = usage.plus(o.usage)
    plans = [p for o, _ in results for p in o.plans[:1]]
    return Outcome(plans=plans[:1], reports=[], claims=claims, usage=usage)
