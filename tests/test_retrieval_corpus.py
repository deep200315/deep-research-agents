"""A small RBI/SEBI corpus and an in-test `CorpusReader`, shared by the retrieval tests."""

from datetime import UTC, datetime

import pytest

from app.core.retrieval.base import CorpusReader
from app.schemas.corpus import Chunk, DocKind, DocumentRecord, Publisher

# The 2023 consumer-credit circular, and a 2025 circular that amends it by number only.
ORIGINAL = "rbi-consumer-credit-2023"
AMENDMENT = "rbi-microfinance-2025"

TEXTS: dict[str, tuple[str, str | None, list[str]]] = {
    ORIGINAL: (
        "Regulatory measures towards consumer credit and bank credit to NBFCs",
        "RBI/2023-24/85 DOR.STR.REC.57/21.06.001/2023-24",
        [
            "RBI/2023-24/85 DOR.STR.REC.57/21.06.001/2023-24 November 16, 2023. It has been "
            "decided to increase the risk weights on consumer credit exposure of commercial "
            "banks, including personal loans, by 25 percentage points to 125 per cent.",
            "The risk weights on credit card receivables of scheduled commercial banks shall be "
            "increased by 25 percentage points to 150 per cent. These directions are issued under "
            "Section 35A of the Banking Regulation Act, 1949.",
        ],
    ),
    AMENDMENT: (
        "Microfinance loans: review of paragraph 5",
        "RBI/2024-25/120 DOR.STR.REC.64/21.06.001/2024-25",
        [
            "Please refer to paragraph 5 of circular DOR.STR.REC.57/21.06.001/2023-24 dated "
            "November 16, 2023. On a review, the said paragraph stands withdrawn for microfinance "
            "with effect from April 1, 2025.",
        ],
    ),
    "rbi-kyc-master-direction": (
        "Master Direction - Know Your Customer (KYC) Direction, 2016",
        "RBI/DBR/2015-16/18 DBR.AML.BC.No.81/14.01.001/2015-16",
        [
            "Regulated Entities shall carry out periodic updation of KYC at least once every two "
            "years for high risk customers and once every ten years for low risk customers.",
            "These directions are issued under Section 35A of the Banking Regulation Act, 1949 "
            "and the Prevention of Money-laundering Act, 2002.",
        ],
    ),
    "rbi-digital-lending-2025": (
        "Digital Lending Directions, 2025",
        "RBI/2025-26/33 DOR.STR.REC.21/04.048.001/2025-26",
        [
            "Regulated entities offering personal loans through digital lending apps shall "
            "disclose the annual percentage rate on personal loans in a key fact statement.",
        ],
    ),
    "rbi-credit-information-2024": (
        "Reporting of consumer credit to credit information companies",
        None,
        [
            "Consumer credit, including personal loans and credit cards, shall be reported by "
            "banks and NBFCs to credit information companies every fortnight; risk weight data "
            "are not part of this return.",
        ],
    ),
    "sebi-lodr-rumours-2023": (
        "Verification of market rumours by listed entities",
        "SEBI/HO/CFD/CFD-PoD-1/P/CIR/2023/123",
        [
            "In terms of Regulation 30 of the SEBI (Listing Obligations and Disclosure "
            "Requirements) Regulations, 2015, listed entities shall verify market rumours "
            "reported in the mainstream media within twenty-four hours.",
        ],
    ),
}


def make_doc(doc_id: str, title: str, reference: str | None = None) -> DocumentRecord:
    return DocumentRecord.model_validate(
        {
            "doc_id": doc_id,
            "url": f"https://example.org/{doc_id}.pdf",
            "publisher": Publisher.SEBI if doc_id.startswith("sebi") else Publisher.RBI,
            "kind": DocKind.CIRCULAR,
            "title": title,
            "reference": reference,
            "fetched_at": datetime(2026, 11, 1, tzinfo=UTC),
            "sha256": "0" * 64,
            "bytes": 1,
            "content_type": "application/pdf",
            "raw_path": f"raw/{doc_id}.pdf",
            "text_path": f"text/{doc_id}.txt",
            "text_chars": 1,
        }
    )


def make_chunks(doc_id: str, texts: list[str]) -> list[Chunk]:
    chunks, start = [], 0
    for i, text in enumerate(texts):
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}#{i:04d}",
                doc_id=doc_id,
                ord=i,
                text=text,
                start=start,
                end=start + len(text),
            )
        )
        start += len(text) + 1
    return chunks


class TinyCorpus:
    def __init__(self, docs: list[DocumentRecord], chunks: list[Chunk]) -> None:
        self._docs = {d.doc_id: d for d in docs}
        self._chunks = {c.chunk_id: c for c in chunks}

    def documents(self) -> list[DocumentRecord]:
        return list(self._docs.values())

    def document(self, doc_id: str) -> DocumentRecord | None:
        return self._docs.get(doc_id)

    def text(self, doc_id: str) -> str:
        return "\n".join(c.text for c in self._chunks.values() if c.doc_id == doc_id)

    def chunks(self) -> list[Chunk]:
        return list(self._chunks.values())

    def chunk(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)


def regulatory_corpus() -> TinyCorpus:
    docs, chunks = [], []
    for doc_id, (title, reference, texts) in TEXTS.items():
        docs.append(make_doc(doc_id, title, reference))
        chunks.extend(make_chunks(doc_id, texts))
    return TinyCorpus(docs, chunks)


@pytest.mark.unit
def test_tiny_corpus_is_a_corpus_reader() -> None:
    corpus: CorpusReader = regulatory_corpus()
    assert len(corpus.documents()) == len(TEXTS)
    assert corpus.chunk(f"{AMENDMENT}#0000") is not None
    assert corpus.document("missing-doc") is None
