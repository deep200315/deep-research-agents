"""The three research tools every searching agent gets (subagents and the single agent alike)."""

from pydantic_ai import RunContext

from app.core.agents.context import AgentDeps
from app.core.agents.outputs import Passage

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
