"""The whole stack through the API: a tiny corpus, the fake LLM, real retrieval and storage."""

import json
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import HttpUrl

from app.config import Settings
from app.core.corpus.chunk import chunk_text
from app.main import create_app
from app.schemas.corpus import DocKind, DocumentRecord, Publisher
from app.schemas.study import Dependency, GoldFact, GoldSource, StudyQuestion

pytestmark = pytest.mark.e2e

# Short synthetic test documents in the shape of the real corpus (not real circulars).
DOCS = {
    "test-kyc-direction": (
        "Test KYC Direction",
        "TEST/2024-25/01",
        "KYC is refreshed at least once every two years for high risk customers, every eight "
        "years for medium risk customers and every ten years for low risk customers.\n"
        "Small accounts may be opened with a self-attested photograph and signature.",
    ),
    "test-kyc-amendment": (
        "Test KYC Amendment",
        "TEST/2025-26/07",
        "In partial modification of circular TEST/2024-25/01, banks shall complete periodic "
        "updation within one year of the due date for accounts flagged before 2025.\n"
        "This amendment comes into force on April 1, 2025.",
    ),
    "test-settlement": (
        "Test Settlement Circular",
        "TEST/HO/MRD/2023/12",
        "The rolling settlement cycle shall be T+1 for all scrips from January 27, 2023.\n"
        "An optional same-day settlement cycle may be offered for a limited set of scrips.",
    ),
}


def _write_corpus(corpus_dir: Path) -> None:
    (corpus_dir / "text").mkdir(parents=True)
    (corpus_dir / "raw").mkdir()
    records, chunks = [], []
    for doc_id, (title, reference, text) in DOCS.items():
        (corpus_dir / "text" / f"{doc_id}.txt").write_text(text)
        (corpus_dir / "raw" / f"{doc_id}.html").write_text(text)
        records.append(
            DocumentRecord(
                doc_id=doc_id,
                url=HttpUrl(f"https://example.test/{doc_id}"),
                publisher=Publisher.OTHER,
                kind=DocKind.CIRCULAR,
                title=title,
                issued_on=date(2025, 1, 1),
                reference=reference,
                fetched_at=datetime.now(UTC),
                sha256="0" * 64,
                bytes=len(text),
                content_type="text/html",
                raw_path=f"raw/{doc_id}.html",
                text_path=f"text/{doc_id}.txt",
                text_chars=len(text),
            )
        )
        chunks += chunk_text(doc_id, text)
    (corpus_dir / "manifest.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in records))
    (corpus_dir / "chunks.jsonl").write_text("".join(c.model_dump_json() + "\n" for c in chunks))


def _write_questions(questions_dir: Path) -> None:
    questions_dir.mkdir(parents=True)
    question = StudyQuestion(
        id="q001",
        question="How often must KYC be updated for high risk customers and for low risk ones?",
        dependency=Dependency.INDEPENDENT,
        topic="kyc",
        subquestions=["high risk periodicity", "low risk periodicity"],
        gold_answer="Every two years for high risk and every ten years for low risk customers.",
        facts=[
            GoldFact(statement="high risk: two years", any_of=["two years"]),
            GoldFact(statement="low risk: ten years", any_of=["ten years"]),
        ],
        sources=[
            GoldSource(
                doc_id="test-kyc-direction",
                passage="at least once every two years for high risk customers",
            )
        ],
    )
    (questions_dir / "part1.jsonl").write_text(question.model_dump_json() + "\n")


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(
        data_dir=tmp_path / "data",
        results_dir=tmp_path / "results",
        database_url=f"sqlite:///{tmp_path}/t.db",
    )
    _write_corpus(settings.corpus_dir)
    _write_questions(settings.questions_dir)
    with TestClient(create_app(settings)) as c:
        yield c


def test_health_and_budget(client: TestClient) -> None:
    assert client.get("/api/v1/health").json() == {"status": "ok", "fake": True}
    budget = client.get("/api/v1/budget").json()
    assert budget["hard_limit"] == 0
    assert budget["calls_used"] == 0
    assert budget["provider"] == "fake"


def test_corpus(client: TestClient) -> None:
    body = client.get("/api/v1/corpus").json()
    assert body["stats"]["documents"] == 3
    assert {d["doc_id"] for d in body["documents"]} == set(DOCS)


@pytest.mark.parametrize("mode", ["multi", "single"])
def test_ask_saves_a_cited_answer_with_spans(client: TestClient, mode: str) -> None:
    question = "How often must KYC be updated for high risk customers and low risk customers?"
    result = client.post("/api/v1/research", json={"question": question, "mode": mode}).json()
    assert result["fake"] is True
    assert result["claims"], result
    cited = {c["doc_id"] for claim in result["claims"] for c in claim["citations"]}
    assert cited <= set(DOCS)
    assert result["usage"]["total_tokens"] > 0
    if mode == "multi":
        assert 3 <= len(result["reports"]) <= 5

    [summary] = client.get("/api/v1/research").json()
    assert summary["run_id"] == result["run_id"]
    detail = client.get(f"/api/v1/research/{result['run_id']}").json()
    kinds = [e["kind"] for e in detail["events"]]
    assert kinds[0] == "run_started"
    assert kinds[-1] == "run_finished"
    spans = client.get(f"/api/v1/research/{result['run_id']}/spans").json()
    names = {s["name"] for s in spans}
    assert "research.run" in names
    assert any(n.startswith("execute_tool") for n in names)


def test_stream_sends_events_then_saves(client: TestClient) -> None:
    question = "Which settlement cycle applies from January 27, 2023?"
    with client.stream("GET", "/api/v1/research/stream", params={"question": question}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        events = [
            json.loads(line.removeprefix("data: "))
            for line in r.iter_lines()
            if line.startswith("data: ")
        ]
    kinds = [e["kind"] for e in events]
    assert kinds[0] == "run_started"
    assert "plan" in kinds
    assert "subagent_started" in kinds
    assert "claim_checked" in kinds
    assert kinds[-1] == "run_finished"
    run_id = events[-1]["result"]["run_id"]
    assert client.get(f"/api/v1/research/{run_id}").status_code == 200


def test_unknown_run_is_404(client: TestClient) -> None:
    assert client.get("/api/v1/research/nope").status_code == 404
    assert client.get("/api/v1/study/runs/nope").status_code == 404


def test_questions(client: TestClient) -> None:
    [q] = client.get("/api/v1/study/questions").json()
    assert q["id"] == "q001"


@pytest.mark.parametrize(
    ("error", "status"),
    [("BudgetExceededError", 429), ("ProviderStoppedError", 503)],
)
def test_a_budget_or_provider_stop_is_a_clear_refusal(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, error: str, status: int
) -> None:
    from app.core.llm import budget

    async def stop(*_: object, **__: object) -> object:
        raise getattr(budget, error)("HARD_LIMIT reached: 105/105 real calls used")

    services = client.app.state.services  # type: ignore[attr-defined]
    monkeypatch.setattr(services.ask, "ask", stop)
    response = client.post("/api/v1/research", json={"question": "What is KYC?", "mode": "single"})
    assert response.status_code == status
    assert "105/105" in response.json()["detail"]
