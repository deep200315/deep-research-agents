import math

import pytest

from app.core.retrieval.embed import HashingEmbedder, tokenize

pytestmark = pytest.mark.unit


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_tokenize_keeps_reference_numbers_years_and_rupee() -> None:
    tokens = tokenize("As per RBI/2024-25/12, the limit for FY 2024-25 is ₹5,000 for the KYC.")
    assert "rbi/2024-25/12" in tokens
    assert "2024-25" in tokens
    assert "₹" in tokens
    assert "kyc" in tokens
    assert "the" not in tokens and "for" not in tokens


def test_embedding_is_deterministic_and_unit_length() -> None:
    embedder = HashingEmbedder(dim=256)
    a = embedder.embed("Periodic updation of KYC for high risk customers")
    assert a == HashingEmbedder(dim=256).embed("Periodic updation of KYC for high risk customers")
    assert len(a) == 256
    assert math.isclose(math.sqrt(sum(v * v for v in a)), 1.0)


def test_related_text_is_closer_than_unrelated_text() -> None:
    embedder = HashingEmbedder()
    query = embedder.embed("How often must KYC be updated for high risk customers?")
    related = embedder.embed(
        "Periodic updation of KYC once every two years for high risk customers."
    )
    unrelated = embedder.embed("Listed entities shall verify market rumours within 24 hours.")
    assert cosine(query, related) > 0.3 > cosine(query, unrelated)


def test_empty_text_embeds_to_zero_vector() -> None:
    assert not any(HashingEmbedder(dim=64).embed("the of and"))
