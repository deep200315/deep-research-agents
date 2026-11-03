"""Shared fakes for the agent tests: a small in-memory corpus behind `ResearchTools`, and a model
factory that records every model call and can swap one role's fake for a scripted one."""

import asyncio
import re
from pathlib import Path
from typing import Any

from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionDef, FunctionModel

from app.config import Settings
from app.core.llm.budget import CallBudget
from app.core.llm.models import ModelFactory, Role
from app.core.research_service import ResearchService
from app.core.tracing import Tracing
from app.schemas.corpus import HitSource, SearchHit

PASSAGES = [
    (
        "rbi-kyc-md-2016#0012",
        "Master Direction - Know Your Customer (KYC) Direction, 2016",
        "https://rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=11566",
        "Regulated Entities shall adopt a risk-based approach for periodic updation of KYC. "
        "Periodic updation shall be carried out at least once in every two years for high risk "
        "customers, once in every eight years for medium risk customers and once in every ten "
        "years for low risk customers. The time limits run from the date of opening of the "
        "account or the last KYC updation.",
    ),
    (
        "rbi-kyc-md-2016#0003",
        "Master Direction - Know Your Customer (KYC) Direction, 2016",
        "https://rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=11566",
        "These Directions are issued under Section 35A of the Banking Regulation Act, 1949 and "
        "Rule 9(14) of the Prevention of Money-Laundering (Maintenance of Records) Rules, 2005. "
        "They apply to every entity regulated by the Reserve Bank.",
    ),
    (
        "rbi-kyc-md-2016#0020",
        "Master Direction - Know Your Customer (KYC) Direction, 2016",
        "https://rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=11566",
        "Video based Customer Identification Process (V-CIP) is an alternate method of customer "
        "identification with facial recognition. It is done by an authorised official of the "
        "Regulated Entity through a live, informed-consent based audio-visual interaction.",
    ),
    (
        "rbi-digital-lending-2022#0006",
        "Guidelines on Digital Lending",
        "https://rbi.org.in/Scripts/NotificationUser.aspx?Id=12382",
        "Borrowers shall be given a cooling-off period of not less than three days for exiting a "
        "digital loan by paying the principal and the proportionate APR without any penalty. "
        "The cooling-off period shall be determined by the Board of the Regulated Entity.",
    ),
    (
        "rbi-digital-lending-2022#0005",
        "Guidelines on Digital Lending",
        "https://rbi.org.in/Scripts/NotificationUser.aspx?Id=12382",
        "All loan disbursals and repayments shall be executed only between the bank accounts of "
        "the borrower and the Regulated Entity. No pass-through or pool account of any Lending "
        "Service Provider shall be used.",
    ),
    (
        "sebi-lodr-2015#0040",
        "SEBI (Listing Obligations and Disclosure Requirements) Regulations, 2015",
        "https://www.sebi.gov.in/legal/regulations/lodr-2015.html",
        "Every listed entity shall submit a quarterly compliance report on corporate governance "
        "to the stock exchanges within twenty-one days from the end of each quarter.",
    ),
    (
        "rbi-annual-report-2023#0101",
        "Reserve Bank of India Annual Report 2022-23",
        "https://rbi.org.in/Scripts/AnnualReportPublications.aspx?year=2023",
        "The size of the Reserve Bank's balance sheet increased by 2.50 per cent to Rs. 63.45 "
        "lakh crore as on March 31, 2023.",
    ),
]


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2}


class FakeTools:
    """Word-overlap search over `PASSAGES`. With `barrier=n`, the first n `web_search` calls wait
    until all n are in flight, so a test fails (times out) unless they really run concurrently."""

    def __init__(self, barrier: int | None = None) -> None:
        self.hits = {
            cid: SearchHit(
                chunk_id=cid,
                doc_id=cid.split("#")[0],
                title=title,
                url=url,  # type: ignore[arg-type]
                text=text,
                score=0.0,
                via=HitSource.SEARCH,
            )
            for cid, title, url, text in PASSAGES
        }
        self.returned: set[str] = set()
        self.queries: list[tuple[str, str]] = []
        self.barrier = barrier
        self.arrived = 0
        self.max_in_flight = 0
        self._in_flight = 0
        self._release = asyncio.Event()

    def _search(self, query: str, k: int, via: HitSource) -> list[SearchHit]:
        q = _words(query)
        scored = sorted(
            ((len(q & _words(h.title + " " + h.text)), cid) for cid, h in self.hits.items()),
            key=lambda x: (-x[0], x[1]),
        )
        out = [
            self.hits[cid].model_copy(update={"score": float(s), "via": via})
            for s, cid in scored[:k]
            if s > 0
        ]
        self.returned |= {h.chunk_id for h in out}
        return out

    async def web_search(self, query: str, k: int = 5) -> list[SearchHit]:
        self.queries.append(("web_search", query))
        if self.barrier is not None and self.arrived < self.barrier:
            self.arrived += 1
            self._in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self._in_flight)
            if self.arrived == self.barrier:
                self._release.set()
            await asyncio.wait_for(self._release.wait(), timeout=5)
            self._in_flight -= 1
        return self._search(query, k, HitSource.SEARCH)

    async def graph_rag(self, query: str, k: int = 5) -> list[SearchHit]:
        self.queries.append(("graph_rag", query))
        return self._search(query, k, HitSource.GRAPH)

    async def read_chunk(self, chunk_id: str) -> SearchHit | None:
        return self.hits.get(chunk_id)


class RecordingModels(ModelFactory):
    """Records (role, fake name, messages) for every model request; `scripted` replaces a fake by
    its function name (for example "lead_review")."""

    def __init__(self, settings: Settings, scripted: dict[str, FunctionDef] | None = None) -> None:
        super().__init__(settings, CallBudget(settings.hard_limit, settings.ledger_path))
        self.scripted = scripted or {}
        self.calls: list[tuple[Role, str, list[ModelMessage]]] = []

    def model(self, role: Role, fake: FunctionDef) -> Model:
        if not self.fake:
            return super().model(role, fake)
        name = getattr(fake, "__name__", "")
        inner = self.scripted.get(name, fake)

        def recorded(messages: list[ModelMessage], info: AgentInfo) -> Any:
            self.calls.append((role, name, list(messages)))
            return inner(messages, info)

        return FunctionModel(recorded, model_name=self.model_name(role))

    def seen(self, name: str) -> list[list[ModelMessage]]:
        return [msgs for _, n, msgs in self.calls if n == name]


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(data_dir=tmp_path, **overrides)


def make_service(
    tmp_path: Path,
    tools: FakeTools | None = None,
    scripted: dict[str, FunctionDef] | None = None,
    **overrides: Any,
) -> tuple[ResearchService, RecordingModels, Tracing, FakeTools]:
    settings = make_settings(tmp_path, **overrides)
    tools = tools or FakeTools()
    models = RecordingModels(settings, scripted)
    tracing = Tracing(settings, in_memory=True)
    return ResearchService(settings, tools, models, tracing), models, tracing, tools
