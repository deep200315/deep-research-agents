"""Ingest into a temporary corpus dir from a mock web: files, manifest, failures, chunks, store."""

import hashlib
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import yaml

from app.config import Settings
from app.core.corpus import fetch
from app.core.corpus.fetch import BOT_PROTECTION
from app.core.corpus.ingest import ingest, rechunk
from app.core.corpus.store import CorpusStore, read_jsonl
from app.schemas.corpus import DocumentRecord, FetchFailure, Publisher
from tests.test_corpus_extract import RBI_PAGE, make_pdf
from tests.test_corpus_fetch import F5_PAGE, UNAUTHORISED, FakeTime, Route, transport

pytestmark = pytest.mark.integration

PDF = make_pdf(["1. The settlement cycle shall be T+1 for all scrips.", "2. Effective now."])
ROUTES: dict[str, Route] = {
    "https://www.rbi.test/robots.txt": (418, UNAUTHORISED),
    "https://www.rbi.test/md.aspx?id=11566": (
        200,
        RBI_PAGE.encode(),
        {"content-type": "text/html"},
    ),
    "https://docs.rbi.test/robots.txt": (200, F5_PAGE),
    "https://docs.rbi.test/md.pdf": (200, F5_PAGE),
    "https://www.sebi.test/robots.txt": (200, b"User-agent: *\nDisallow: /js\n"),
    "https://www.sebi.test/attachdocs/t1.pdf": (200, PDF, {"content-type": "application/pdf"}),
}
SOURCES = {
    "sites": [
        {"host": "www.rbi.test", "robots": "not_served", "notes": "terms reviewed"},
        {"host": "docs.rbi.test", "robots": "not_served", "notes": "terms reviewed"},
        {"host": "www.sebi.test", "robots": "allowed", "notes": "robots.txt allows"},
    ],
    "sources": [
        {
            "doc_id": "rbi-md-kyc-2016",
            "url": "https://www.rbi.test/md.aspx?id=11566",
            "publisher": "rbi",
            "kind": "master_direction",
            "title": "Master Direction - Know Your Customer (KYC) Direction, 2016",
            "issued_on": "2016-02-25",
            "reference": "RBI/DBR/2015-16/18 DBR.AML.BC.No.81/14.01.001/2015-16",
        },
        {
            "doc_id": "rbi-md-kyc-2016-pdf",
            "url": "https://docs.rbi.test/md.pdf",
            "publisher": "rbi",
            "kind": "master_direction",
            "title": "The same, as a PDF behind bot protection",
        },
        {
            "doc_id": "sebi-t1-settlement-2021",
            "url": "https://www.sebi.test/attachdocs/t1.pdf",
            "publisher": "sebi",
            "kind": "circular",
            "title": "Introduction of T+1 rolling settlement on an optional basis",
            "issued_on": "2021-09-07",
        },
        {
            "doc_id": "sebi-missing",
            "url": "https://www.sebi.test/attachdocs/gone.pdf",
            "publisher": "sebi",
            "kind": "circular",
            "title": "A circular that is not there",
        },
    ],
}


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(fetch, "time", FakeTime())
    yield


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    (tmp_path / "sources.yaml").write_text(yaml.safe_dump(SOURCES))
    return Settings(data_dir=tmp_path / "data", sources_file=tmp_path / "sources.yaml")


def test_ingest_writes_raw_text_manifest_failures_and_chunks(settings: Settings) -> None:
    seen: list[httpx.Request] = []
    report = ingest(settings, transport=transport(ROUTES, seen))
    corpus = settings.corpus_dir

    assert (report.fetched, report.skipped, report.failed) == (2, 0, 2)
    assert {f.doc_id: f.reason for f in report.failures} == {
        "rbi-md-kyc-2016-pdf": BOT_PROTECTION,
        "sebi-missing": "HTTP 404",
    }
    assert read_jsonl(corpus / "failures.jsonl", FetchFailure) == report.failures

    records = read_jsonl(corpus / "manifest.jsonl", DocumentRecord)
    assert [r.doc_id for r in records] == ["rbi-md-kyc-2016", "sebi-t1-settlement-2021"]
    rbi, sebi = records
    assert (rbi.raw_path, rbi.text_path, rbi.content_type) == (
        "raw/rbi-md-kyc-2016.html",
        "text/rbi-md-kyc-2016.txt",
        "text/html",
    )
    assert (sebi.raw_path, sebi.content_type) == (
        "raw/sebi-t1-settlement-2021.pdf",
        "application/pdf",
    )
    for record in records:
        raw = (corpus / record.raw_path).read_bytes()
        assert record.sha256 == hashlib.sha256(raw).hexdigest()
        assert record.bytes == len(raw)
        assert record.text_chars == len((corpus / record.text_path).read_text())
    assert rbi.reference == "RBI/DBR/2015-16/18 DBR.AML.BC.No.81/14.01.001/2015-16"
    assert report.total_bytes == rbi.bytes + sebi.bytes

    store = CorpusStore(corpus)
    assert "once in every two years" in store.text("rbi-md-kyc-2016")
    assert "Home" not in store.text("rbi-md-kyc-2016")
    assert report.chunks == len(store.chunks()) >= 2
    for chunk in store.chunks():
        assert chunk.text == store.text(chunk.doc_id)[chunk.start : chunk.end]
    assert store.stats().by_publisher == {Publisher.RBI: 1, Publisher.SEBI: 1}


def test_second_run_skips_what_is_present_and_retries_failures(settings: Settings) -> None:
    ingest(settings, transport=transport(ROUTES, []))
    seen: list[httpx.Request] = []
    report = ingest(settings, transport=transport(ROUTES, seen))

    assert (report.fetched, report.skipped, report.failed) == (0, 2, 2)
    fetched_urls = {str(r.url) for r in seen if not r.url.path.endswith("robots.txt")}
    assert fetched_urls == {
        "https://docs.rbi.test/md.pdf",
        "https://www.sebi.test/attachdocs/gone.pdf",
    }


def test_refresh_only_one_document_keeps_the_rest(settings: Settings) -> None:
    first = ingest(settings, transport=transport(ROUTES, []))
    report = ingest(
        settings, refresh=True, only=["sebi-t1-settlement-2021"], transport=transport(ROUTES, [])
    )

    assert (report.fetched, report.skipped, report.failed) == (1, 0, 0)
    assert report.total_bytes == first.total_bytes
    # Failures of documents not tried this time stay on record.
    failures = read_jsonl(settings.corpus_dir / "failures.jsonl", FetchFailure)
    assert {f.doc_id for f in failures} == {"rbi-md-kyc-2016-pdf", "sebi-missing"}
    with pytest.raises(ValueError, match="unknown doc_id"):
        ingest(settings, only=["no-such-doc"], transport=transport(ROUTES, []))


def test_the_corpus_size_cap_stops_fetching(tmp_path: Path) -> None:
    (tmp_path / "sources.yaml").write_text(yaml.safe_dump(SOURCES))
    settings = Settings(
        data_dir=tmp_path / "data", sources_file=tmp_path / "sources.yaml", corpus_max_bytes=100
    )
    report = ingest(settings, only=["rbi-md-kyc-2016"], transport=transport(ROUTES, []))
    assert [f.reason for f in report.failures] == ["corpus size cap reached"]
    assert CorpusStore(settings.corpus_dir).documents() == []


def test_rechunk_matches_ingest(settings: Settings) -> None:
    report = ingest(settings, transport=transport(ROUTES, []))
    (settings.corpus_dir / "chunks.jsonl").unlink()
    assert rechunk(settings) == report.chunks


def test_a_missing_corpus_reads_as_empty(tmp_path: Path) -> None:
    store = CorpusStore(tmp_path / "nothing-here")
    assert (store.documents(), store.chunks(), store.text("rbi-md-kyc-2016")) == ([], [], "")
    assert store.document("rbi-md-kyc-2016") is None
    assert store.chunk("rbi-md-kyc-2016#0000") is None
    assert store.stats().model_dump() == {
        "documents": 0,
        "chunks": 0,
        "bytes": 0,
        "by_publisher": {},
    }


def test_duplicate_doc_ids_are_rejected(tmp_path: Path) -> None:
    doubled = {**SOURCES, "sources": SOURCES["sources"] * 2}
    (tmp_path / "sources.yaml").write_text(yaml.safe_dump(doubled))
    settings = Settings(data_dir=tmp_path / "data", sources_file=tmp_path / "sources.yaml")
    with pytest.raises(ValueError, match="duplicate doc_id"):
        ingest(settings, transport=transport(ROUTES, []))
