"""Fetch the sources in `sources.yaml` into the corpus dir: raw bytes, extracted text, a manifest
with provenance, the failures, and the chunks."""

import hashlib
from datetime import UTC, datetime

import httpx
import yaml

from app.config import Settings
from app.core.corpus.chunk import chunk_text
from app.core.corpus.extract import extract_text
from app.core.corpus.fetch import Fetcher, FetchError
from app.core.corpus.store import read_jsonl, read_text, write_jsonl
from app.schemas.corpus import Chunk, DocumentRecord, FetchFailure, Frozen, SourceList, SourceSpec


class IngestReport(Frozen):
    fetched: int
    skipped: int
    failed: int
    total_bytes: int  # raw bytes of every document in the manifest after this run
    chunks: int
    failures: list[FetchFailure]


def load_sources(settings: Settings) -> SourceList:
    sources = SourceList.model_validate(yaml.safe_load(settings.sources_file.read_text()))
    ids = [s.doc_id for s in sources.sources]
    if duplicates := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(f"duplicate doc_id in {settings.sources_file}: {duplicates}")
    return sources


def ingest(
    settings: Settings,
    *,
    refresh: bool = False,
    only: list[str] | None = None,
    transport: httpx.BaseTransport | None = None,
) -> IngestReport:
    """Fetch every source not yet in the manifest (all of them with `refresh`), or just `only`."""
    corpus = settings.corpus_dir
    sources = load_sources(settings)
    specs = sources.sources
    if only:
        unknown = set(only) - {s.doc_id for s in specs}
        if unknown:
            raise ValueError(f"unknown doc_id(s): {sorted(unknown)}")
        specs = [s for s in specs if s.doc_id in only]
    manifest = {r.doc_id: r for r in read_jsonl(corpus / "manifest.jsonl", DocumentRecord)}
    todo = [s for s in specs if refresh or not _present(settings, manifest.get(s.doc_id))]
    kept_bytes = sum(r.bytes for i, r in manifest.items() if i not in {s.doc_id for s in todo})

    failures: list[FetchFailure] = []
    fetcher = Fetcher(
        settings,
        sources.sites,
        budget_bytes=settings.corpus_max_bytes - kept_bytes,
        transport=transport,
    )
    try:
        for spec in todo:
            try:
                manifest[spec.doc_id] = _fetch_one(settings, fetcher, spec)
            except FetchError as e:
                failures.append(
                    FetchFailure(doc_id=spec.doc_id, url=spec.url, reason=str(e), at=_now())
                )
    finally:
        fetcher.close()

    # A record whose text is missing (a fresh clone whose fetch failed) describes nothing: drop it.
    order = {s.doc_id: i for i, s in enumerate(sources.sources)}
    present = [r for r in manifest.values() if _present(settings, r)]
    records = sorted(present, key=lambda r: order.get(r.doc_id, len(order)))
    write_jsonl(corpus / "manifest.jsonl", records)
    attempted = {s.doc_id for s in todo}
    kept = {r.doc_id for r in records}
    earlier = [
        f
        for f in read_jsonl(corpus / "failures.jsonl", FetchFailure)
        if f.doc_id not in attempted and f.doc_id not in kept
    ]
    write_jsonl(corpus / "failures.jsonl", earlier + failures)
    return IngestReport(
        fetched=len(todo) - len(failures),
        skipped=len(specs) - len(todo),
        failed=len(failures),
        total_bytes=sum(r.bytes for r in records),
        chunks=rechunk(settings),
        failures=failures,
    )


def rechunk(settings: Settings) -> int:
    """Split every document's text again and rewrite `chunks.jsonl`. Returns the chunk count."""
    corpus = settings.corpus_dir
    chunks: list[Chunk] = []
    for record in read_jsonl(corpus / "manifest.jsonl", DocumentRecord):
        chunks += chunk_text(record.doc_id, read_text(corpus / record.text_path))
    write_jsonl(corpus / "chunks.jsonl", chunks)
    return len(chunks)


def _fetch_one(settings: Settings, fetcher: Fetcher, spec: SourceSpec) -> DocumentRecord:
    fetched = fetcher.get(str(spec.url))
    try:
        text = extract_text(fetched.body, pdf=fetched.is_pdf)
    except Exception as e:  # pypdf raises many types on broken files
        raise FetchError(f"could not extract text: {type(e).__name__}") from e
    if not text:
        raise FetchError("no text extracted")
    ext = "pdf" if fetched.is_pdf else "html"
    raw_path, text_path = f"raw/{spec.doc_id}.{ext}", f"text/{spec.doc_id}.txt"
    for rel, data in ((raw_path, fetched.body), (text_path, text.encode("utf-8"))):
        path = settings.corpus_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return DocumentRecord(
        **spec.model_dump(),
        fetched_at=_now(),
        sha256=hashlib.sha256(fetched.body).hexdigest(),
        bytes=len(fetched.body),
        content_type=fetched.content_type or ("application/pdf" if fetched.is_pdf else "text/html"),
        raw_path=raw_path,
        text_path=text_path,
        text_chars=len(text),
    )


def _present(settings: Settings, record: DocumentRecord | None) -> bool:
    return record is not None and (settings.corpus_dir / record.text_path).exists()


def _now() -> datetime:
    return datetime.now(UTC)
