"""Ad-hoc questions: run the research service and keep every run with its events."""

from collections.abc import AsyncIterator

from app.core.research_service import ResearchService
from app.core.run_store import RunStore
from app.schemas.research import Mode, ResearchEvent, ResearchResult, RunFinished


class AskService:
    def __init__(self, research: ResearchService, runs: RunStore) -> None:
        self.research = research
        self.runs = runs

    async def ask(self, question: str, mode: Mode) -> ResearchResult:
        events: list[ResearchEvent] = []

        async def keep(event: ResearchEvent) -> None:
            events.append(event)

        result = await self.research.run(question, mode, on_event=keep)
        self.runs.save_research(result, events)
        return result

    async def stream(self, question: str, mode: Mode) -> AsyncIterator[ResearchEvent]:
        events: list[ResearchEvent] = []
        async for event in self.research.stream(question, mode):
            events.append(event)
            if isinstance(event, RunFinished):
                self.runs.save_research(event.result, events)
            yield event
