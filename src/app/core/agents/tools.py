"""The three research tools every searching agent gets (subagents and the single agent alike)."""

from decimal import Decimal

from pydantic_ai import RunContext

from app.core.agents.calculator import CalcError, evaluate, numbers_in, render, unsourced
from app.core.agents.context import AgentDeps
from app.core.agents.outputs import Passage
from app.schemas.research import Calculation

SEARCH_K = 5


async def web_search(ctx: RunContext[AgentDeps], query: str) -> list[Passage]:
    """Keyword search over the RBI and SEBI documents. Returns up to 5 passages with chunk_id.

    Args:
        query: A short query in the documents' own vocabulary.
    """
    hits = await ctx.deps.run.tools.web_search(query, k=SEARCH_K)
    return await ctx.deps.record("web_search", query, hits)


async def graph_rag(ctx: RunContext[AgentDeps], query: str) -> list[Passage]:
    """Semantic search expanded through linked entities and circulars. Returns up to 5 passages.

    Args:
        query: What to look for, in plain words.
    """
    hits = await ctx.deps.run.tools.graph_rag(query, k=SEARCH_K)
    return await ctx.deps.record("graph_rag", query, hits)


async def read_chunk(ctx: RunContext[AgentDeps], chunk_id: str) -> Passage | None:
    """The full text of one passage, or null if there is no such chunk_id.

    Args:
        chunk_id: A chunk_id returned by an earlier search, such as `rbi-kyc-md-2016#0012`.
    """
    hit = await ctx.deps.run.tools.read_chunk(chunk_id)
    passages = await ctx.deps.record("read_chunk", chunk_id, [hit] if hit else [])
    return passages[0] if passages else None


RESEARCH_TOOLS = (web_search, graph_rag, read_chunk)
TOOL_NAMES = frozenset(f.__name__ for f in RESEARCH_TOOLS)


async def calculate(
    ctx: RunContext[AgentDeps], label: str, expression: str, sources: list[str]
) -> str:
    """Exact arithmetic. Use it for every sum, difference, ratio, percentage or currency
    conversion instead of working numbers out yourself. Every number in the expression must come
    from a source: the question, a passage you retrieved (name its chunk_id), or an earlier
    calculation's result; unit constants (100, 1000, 100000, 1000000, 10000000) need none. Write
    conversions inside the expression, such as `800 * 10000000 / 84`.

    Args:
        label: What the number is, with its unit, such as `remaining headroom in USD million`.
        expression: Numbers and + - * / % ** ( ) only.
        sources: "question" and/or the chunk_ids whose text states the numbers used.
    """
    run = ctx.deps.run
    allowed: set[Decimal] = set()
    used: list[str] = []
    for source in sources:
        if source == "question":
            allowed |= numbers_in(run.question)
            used.append("question")
        elif source in ctx.deps.seen:
            allowed |= numbers_in(ctx.deps.seen[source].text)
            used.append(source)
    if run.calculations:
        allowed |= {evaluate(c.result) for c in run.calculations}
        used.append("calculation")
    missing = unsourced(expression, allowed)
    if missing:
        return (
            f"error: no source states {', '.join(missing)}. Retrieve the passage that gives "
            "each number and name its chunk_id in sources, or take it from the question."
        )
    try:
        result = render(evaluate(expression))
    except CalcError as exc:
        return f"error: {exc}"
    run.calculations.append(
        Calculation(label=label, expression=expression, result=result, sources=used)
    )
    await ctx.deps.record("calculate", f"{label}: {expression}", [])
    return result


# The research tools plus the calculator: what the single agent and the subagents get.
AGENT_TOOLS = (*RESEARCH_TOOLS, calculate)
