"""Corpus contract: what we fetch, what we keep about it, and what retrieval returns."""

from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, computed_field, model_validator

DocId = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{2,79}$")]
ChunkId = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{2,79}#\d{4}$")]

# RBI's Disclaimer forbids deep links to its pages without permission, so until the owner decides
# otherwise their URLs are shown as plain text, never as links. SEBI links stay clickable.
NO_LINK_HOSTS = ("rbi.org.in",)


def link_allowed(url: str) -> bool:
    host = urlsplit(url).hostname or ""
    return not any(host == h or host.endswith(f".{h}") for h in NO_LINK_HOSTS)


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="before")
    @classmethod
    def _drop_computed(cls, data: Any) -> Any:
        """Accept our own JSON back: computed fields are output-only, so ignore them on input."""
        computed = cls.model_computed_fields
        if computed and isinstance(data, dict):
            return {k: v for k, v in data.items() if k not in computed}
        return data


class Publisher(StrEnum):
    RBI = "rbi"
    SEBI = "sebi"
    OTHER = "other"


class DocKind(StrEnum):
    CIRCULAR = "circular"
    MASTER_DIRECTION = "master_direction"
    MASTER_CIRCULAR = "master_circular"
    REGULATION = "regulation"
    ANNUAL_REPORT = "annual_report"
    FILING = "filing"
    OTHER = "other"


class SiteTerms(Frozen):
    """What we checked about a site before fetching from it."""

    host: str
    terms_url: HttpUrl | None = None
    robots: Literal["allowed", "not_served", "disallowed"]
    notes: str


class SourceSpec(Frozen):
    """One document to fetch, as listed in `data/sources.yaml`."""

    doc_id: DocId
    url: HttpUrl
    publisher: Publisher
    kind: DocKind
    title: str
    issued_on: date | None = None
    reference: str | None = None  # circular / notification number as printed on the document


class SourceList(Frozen):
    sites: list[SiteTerms]
    sources: list[SourceSpec]


class DocumentRecord(Frozen):
    """Provenance for one fetched document: one line of `data/corpus/manifest.jsonl`."""

    doc_id: DocId
    url: HttpUrl
    publisher: Publisher
    kind: DocKind
    title: str
    issued_on: date | None = None
    reference: str | None = None
    fetched_at: datetime
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    bytes: Annotated[int, Field(gt=0)]
    content_type: str
    raw_path: str  # relative to the corpus dir
    text_path: str  # relative to the corpus dir
    text_chars: Annotated[int, Field(ge=0)]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def link_allowed(self) -> bool:
        return link_allowed(str(self.url))


class FetchFailure(Frozen):
    doc_id: DocId
    url: HttpUrl
    reason: str
    at: datetime


class Chunk(Frozen):
    """A span of one document's extracted text. `start`/`end` are character offsets into it."""

    chunk_id: ChunkId  # f"{doc_id}#{ord:04d}"
    doc_id: DocId
    ord: Annotated[int, Field(ge=0)]
    text: str
    start: Annotated[int, Field(ge=0)]
    end: Annotated[int, Field(ge=0)]


class HitSource(StrEnum):
    VECTOR = "vector"
    GRAPH = "graph"
    SEARCH = "search"
    READ = "read"


class SearchHit(Frozen):
    """One retrieved passage, with enough provenance to cite it."""

    chunk_id: ChunkId
    doc_id: DocId
    title: str
    url: HttpUrl
    text: str
    score: float
    via: HitSource

    @computed_field  # type: ignore[prop-decorator]
    @property
    def link_allowed(self) -> bool:
        return link_allowed(str(self.url))


class CorpusStats(Frozen):
    documents: int
    chunks: int
    bytes: int
    by_publisher: dict[Publisher, int]
